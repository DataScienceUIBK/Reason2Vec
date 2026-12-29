"""Reason2Vec training model: a dense retriever that is its own privileged teacher.

The student is a dense retriever: one vector per text (L2-normalised last-token state), score s(q, d) = cosine.
Inference uses only the student, on the original query. Training adds two distillation teachers to ReasonEmbed's
reasoning-intensity-weighted InfoNCE:

1. The privileged reasoning teacher (self-distillation). The SAME encoder reads the LLM reasoning text r of the training
   row (field `reasoning_query`, tokenised at TEACHER_MAXLEN tokens) and scores every in-batch candidate with
   late interaction, t(r, d) = mean over r's tokens of the max over d's tokens of the token cosine (detached states).
   Teacher distribution p_T = softmax((sg[s] + t) / (2 tau)); loss KD = KL(p_T || p_S), p_S = softmax(s / tau).
2. An optional frozen larger retriever (TEACHER8_PATH, the Reason2Vec-8B teacher) reading the same inputs as the student:
   p_8 = softmax(s8 / tau); loss KD8 = KL(p_8 || p_S).

Total loss = QRI-weighted InfoNCE + KD_W * KD + KD8_W * KD8, both KD terms from step KD_START.
The InfoNCE, the QRI weighting (ReasonEmbed's reasoning-intensity weights) and every hyperparameter are ReasonEmbed's.

Environment variables (defaults = the paper's values):
  KD_W (1.0), KD_START (100), TEACHER_MAXLEN (1024), TEACHER8_PATH ("" = no 8B teacher), KD8_W (1.0),
  KD8_SUB (16, sub-batch of the frozen teacher), MAXSIM_CHUNK (32 passages per MaxSim block), DIAG_EVERY (20).
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from modeling import DynQRIBiDecoderOnlyEmbedderModel, EmbedderOutput
from reason2vec_tokens import special_table, query_marker_ids, token_mask, last_position

TEACHER_MAXLEN = int(os.environ.get("TEACHER_MAXLEN", "1024"))
TEACHER8_PATH = os.environ.get("TEACHER8_PATH", "")
KD8_W = float(os.environ.get("KD8_W", "1.0"))
KD8_SUB = int(os.environ.get("KD8_SUB", "16"))


def maxsim(Q, qm, P, pm):
    """Q (a, Lq, H), qm (a, Lq) bool, P (c, Lp, H), pm (c, Lp) bool -> (a, c) fp32: mean over q tokens of max over p tokens."""
    sims = torch.einsum("aih,cjh->aicj", Q, P)
    sims = sims.masked_fill(~pm.view(1, 1, pm.size(0), pm.size(1)), -1e4)
    m = sims.max(dim=3).values.float() * qm.unsqueeze(-1).float()
    return m.sum(1) / qm.sum(1, keepdim=True).clamp(min=1).float()


class Reason2VecModel(DynQRIBiDecoderOnlyEmbedderModel):
    def __init__(self, base_model, tokenizer=None, **kwargs):
        super().__init__(base_model, tokenizer=tokenizer, **kwargs)
        self.kd_w = float(os.environ.get("KD_W", "1.0"))
        self.kd_start = int(os.environ.get("KD_START", "100"))
        self.pchunk = int(os.environ.get("MAXSIM_CHUNK", "32"))
        self.diag_every = int(os.environ.get("DIAG_EVERY", "20"))
        V = int(base_model.get_input_embeddings().weight.shape[0])
        self._spec_cpu = special_table(tokenizer, V)
        self._spec = None
        self.marker = query_marker_ids(tokenizer)
        self._nomark = 0
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        self.use_teacher8 = bool(TEACHER8_PATH)
        if self.use_teacher8:
            assert os.path.isfile(os.path.join(TEACHER8_PATH, "config.json")), \
                f"TEACHER8_PATH is not a model directory: {TEACHER8_PATH!r}"
        self._t8_box = []             # plain list: the frozen teacher is NOT a registered submodule (never saved or optimised)

    # ------------------------------------------------------------------------------------------------------------ encoding
    def _spec_on(self, device):
        if self._spec is None or self._spec.device != device:
            self._spec = self._spec_cpu.to(device)
        return self._spec

    def _enc(self, features, side, need_tokens=True):
        """-> pooled (n, H) fp32 L2-normalised WITH grad; token states (n, L, H) normalised, DETACHED; mask (n, L)."""
        if isinstance(features, list):
            feats = features
        elif self.sub_batch_size is not None and self.sub_batch_size > 0:
            n = features["attention_mask"].size(0)
            feats = [{k: v[i:i + self.sub_batch_size] for k, v in features.items()} for i in range(0, n, self.sub_batch_size)]
        else:
            feats = [features]
        spec = self._spec_on(feats[0]["input_ids"].device)
        pooled, toks, masks = [], [], []
        for f in feats:
            h = self.model(**f, return_dict=True).last_hidden_state
            lp = last_position(f["attention_mask"])
            pooled.append(F.normalize(h[torch.arange(h.size(0), device=h.device), lp].float(), dim=-1))
            if need_tokens:
                with torch.no_grad():
                    m, nomark = token_mask(f["input_ids"], f["attention_mask"], spec, self.marker if side == "q" else None)
                    self._nomark += nomark
                    toks.append(F.normalize(h.detach().float(), dim=-1).to(h.dtype))
                    masks.append(m)
        pooled = torch.cat(pooled, 0)
        if not need_tokens:
            return pooled, None, None
        L = max(o.size(1) for o in toks)
        states = torch.cat([F.pad(o, (0, 0, L - o.size(1), 0)) for o in toks], 0)
        mask = torch.cat([F.pad(m.to(torch.uint8), (L - m.size(1), 0)) for m in masks], 0).bool()
        return pooled, states, mask

    # --------------------------------------------------------------------------------------------------------- distributed
    def _gather_rows(self, x):
        """all_gather along dim 0 keeping this rank's autograd path."""
        if not self.negatives_cross_device:
            return x
        return self._dist_gather_tensor(x.contiguous())

    def _gather_padded(self, x, mask):
        """Per-rank lists of (n, Lmax, H) token states and (n, Lmax) masks (teacher side, no gradient needed)."""
        if not self.negatives_cross_device:
            return [x], [mask]
        L = torch.tensor([x.size(1)], device=x.device, dtype=torch.long)
        Ls = [torch.zeros_like(L) for _ in range(self.world_size)]
        dist.all_gather(Ls, L)
        Lmax = int(max(int(v) for v in Ls))
        if x.size(1) < Lmax:
            x = F.pad(x, (0, 0, Lmax - x.size(1), 0))
            mask = F.pad(mask.to(torch.uint8), (Lmax - mask.size(1), 0)).bool()
        xs = [torch.empty_like(x) for _ in range(self.world_size)]
        ms = [torch.empty_like(mask, dtype=torch.uint8) for _ in range(self.world_size)]
        dist.all_gather(xs, x.detach().contiguous())
        dist.all_gather(ms, mask.to(torch.uint8).contiguous())
        xs[self.process_rank] = x
        ms = [m.bool() for m in ms]
        ms[self.process_rank] = mask
        return xs, ms

    @torch.no_grad()
    def _maxsim_scores(self, qs, qms, ps, pms):
        """(sum_a n_a, sum_k n_k) late-interaction teacher scores, built from per-rank blocks."""
        rows = []
        for Qa, qma in zip(qs, qms):
            cols = []
            for Pk, pmk in zip(ps, pms):
                for c0 in range(0, Pk.size(0), self.pchunk):
                    cols.append(maxsim(Qa, qma, Pk[c0:c0 + self.pchunk], pmk[c0:c0 + self.pchunk]))
            rows.append(torch.cat(cols, 1))
        return torch.cat(rows, 0)

    # ------------------------------------------------------------------------------------------------- frozen 8B teacher
    def _teacher8(self, device):
        if not self._t8_box:
            from transformers import AutoModel
            attn = getattr(getattr(self.model, "config", None), "_attn_implementation", None) or "sdpa"
            net = AutoModel.from_pretrained(TEACHER8_PATH, torch_dtype=torch.bfloat16, attn_implementation=attn)
            net.eval()
            net.requires_grad_(False)
            self._t8_box.append(net.to(device))
            if self._rank == 0:
                n = sum(p.numel() for p in net.parameters())
                print(f">>> [reason2vec] frozen teacher {TEACHER8_PATH} loaded: {n / 1e9:.2f}B params, bf16, attn {attn}, "
                      f"KD8_W {KD8_W}", flush=True)
        return self._t8_box[0]

    @torch.no_grad()
    def _pool_t8(self, features):
        """The frozen teacher's last-token pooled, L2-normalised vectors (n, H8) fp32 for the student's own inputs."""
        parts = features if isinstance(features, list) else [features]
        feats = []
        for f in parts:
            n = f["attention_mask"].size(0)
            feats += [{k: v[i:i + KD8_SUB] for k, v in f.items()} for i in range(0, n, KD8_SUB)]
        net = self._teacher8(feats[0]["input_ids"].device)
        out = []
        for f in feats:
            h = net(**f, return_dict=True).last_hidden_state
            lp = last_position(f["attention_mask"])
            out.append(F.normalize(h[torch.arange(h.size(0), device=h.device), lp].float(), dim=-1))
            del h
        return torch.cat(out, 0)

    # ---------------------------------------------------------------------------------------------------------------- loss
    @staticmethod
    def _multipos(logits, posmask):
        """Per-query InfoNCE. logits (Nq, Np); posmask (Nq, Np) bool -> (Nq,). With one positive per query (Reason2Vec) this is
        the cross entropy of ReasonEmbed: -log(e^s_p / (e^s_p + sum_neg e^s))."""
        neg = logits.masked_fill(posmask, float("-inf"))
        lse_neg = torch.logsumexp(neg, dim=1, keepdim=True)
        per = F.softplus(lse_neg - logits)
        per = per.masked_fill(~posmask, 0.0)
        return per.sum(1) / posmask.sum(1).clamp(min=1)

    def forward(self, queries=None, reasoning_queries=None, passages=None, teacher_scores=None, no_in_batch_neg_flag=False,
                pos_counts=None, teacher_queries=None):
        assert teacher_scores is None and not no_in_batch_neg_flag, "Reason2Vec uses ReasonEmbed's setting only"
        use_kd = self.training and self.kd_w > 0 and self.step >= self.kd_start
        qv, _, _ = self._enc(queries, "q", need_tokens=False)
        qt = qm = None
        if use_kd:                               # the privileged teacher's query side = the reasoning text
            assert teacher_queries is not None, "the reasoning teacher needs teacher_queries (Reason2VecCollator)"
            with torch.no_grad():
                _, qt, qm = self._enc(teacher_queries, "q", need_tokens=True)
        pv, pt, pm = self._enc(passages, "d", need_tokens=use_kd)
        Qv, Pv = self._gather_rows(qv), self._gather_rows(pv)
        s = Qv @ Pv.T                                                       # (Nq, Np) cosine
        Nq, Np = s.shape
        G = Np // Nq
        kc = self._gather_rows(pos_counts.to(s.device).view(-1, 1).float()).view(-1).long()
        col = torch.arange(Np, device=s.device)
        posmask = (col.view(1, -1) // G == torch.arange(Nq, device=s.device).view(-1, 1)) & \
                  (col.view(1, -1) % G < kc.view(-1, 1))
        logits = s / self.temperature
        loss = self._multipos(logits, posmask)

        if not self.training:
            return EmbedderOutput(loss=None)
        if self.step >= self.qri_start_step:                                # ReasonEmbed's reasoning-intensity weights
            with torch.no_grad():
                rv, _, _ = self._enc(reasoning_queries, "q", need_tokens=False)
                rlog = (self._gather_rows(rv) @ Pv.detach().T) / self.temperature
                reasoning_loss = self._multipos(rlog, posmask)
                qri_scores = loss.detach() / (reasoning_loss + 1e-6)
                self._update_cur_qri_score_stat(qri_scores, loss.detach())
                weights = self._map_qri_scores_to_weights(qri_scores, device=loss.device)
            main = (loss * weights).sum()
        else:
            main = loss.mean()

        kd = torch.zeros((), device=s.device)
        kd8 = torch.zeros((), device=s.device)
        if use_kd:
            with torch.no_grad():
                qs, qms = self._gather_padded(qt, qm)
                ps, pms = self._gather_padded(pt, pm)
                t = self._maxsim_scores(qs, qms, ps, pms)                   # (Nq, Np) reasoning-to-document MaxSim
                tlog = (s.detach() + t) / (2.0 * self.temperature)
                p_t = torch.softmax(tlog, dim=1)
                logp_t = torch.log_softmax(tlog, dim=1)
                if self.use_teacher8:
                    s8 = self._gather_rows(self._pool_t8(queries)) @ self._gather_rows(self._pool_t8(passages)).T
                    l8 = s8 / self.temperature
                    p_8, logp_8 = torch.softmax(l8, dim=1), torch.log_softmax(l8, dim=1)
            logp_s = torch.log_softmax(logits, dim=1)
            kd = (p_t * (logp_t - logp_s)).sum(1).mean()
            if self.use_teacher8:
                kd8 = (p_8 * (logp_8 - logp_s)).sum(1).mean()
        final_loss = main + self.kd_w * kd
        if self.use_teacher8:
            final_loss = final_loss + KD8_W * kd8

        if self.diag_every > 0 and self.step % self.diag_every == 0 and self._rank == 0:
            with torch.no_grad():
                hit = lambda sc: float((sc.argmax(1).view(-1, 1) == col.view(1, -1)).logical_and(posmask).any(1).float().mean())
                msg = (f">>> [reason2vec] step={self.step} loss={float(final_loss):.4f} infonce={float(main):.4f} "
                       f"kd={float(kd):.4f} (on={use_kd}) nq={Nq} np={Np} acc_student={hit(s):.3f}")
                if use_kd:
                    msg += (f" acc_teacher={hit(s.detach() + t):.3f} corr(s,t)="
                            f"{float(torch.corrcoef(torch.stack([s.detach().flatten(), t.flatten()]))[0, 1]):.3f}")
                    if self.use_teacher8:
                        msg += (f" kd8={float(kd8):.4f} acc_8b={hit(s8):.3f} corr(s,s8)="
                                f"{float(torch.corrcoef(torch.stack([s.detach().flatten(), s8.flatten()]))[0, 1]):.3f}")
                msg += f" | peak mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB"
                if self._nomark:
                    msg += f" | WARNING rows without Query: marker {self._nomark}"
                print(msg, flush=True)
        self.step += 1
        return EmbedderOutput(loss=final_loss)
