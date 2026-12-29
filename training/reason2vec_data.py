"""Reason2Vec training data: graded positives + the reasoning text for the privileged teacher.

Dataset (Reason2VecTrainDataset): ReasonEmbed's same-dataset batching (per-file batch_size / train_group_size), with ONE change in
how the step's positive is drawn. On rows that appear in the graded-positives map (POSGRADE_MAP, from the HF dataset
DataScience-UIBK/Reason2Vec-graded-positives: expected relevance grades E[g] on ReasonEmbed's 1-5 scale from Qwen3.8-27B),
the positive is drawn with probability proportional to
    w = max(E[g] - 2, FLOOR)        (FLOOR = 0.1)
so weakly relevant positives are drawn less often. Grades are matched to positives by text hash. A positive without a
grade gets the mean weight of the row's graded positives; a row without an entry keeps the uniform draw.
Negatives, group size and the instruction format are ReasonEmbed's.

Collator (Reason2VecCollator): ReasonEmbed's collator, plus "pos_counts" (one positive per query) and "teacher_queries" = the
row's reasoning text ('Instruct: {task}\\nQuery: {reasoning}') tokenised at TEACHER_MAXLEN (1,024) tokens for the teacher.

Environment: POSGRADE_MAP (path, required), FLOOR (0.1), TEACHER_MAXLEN (1024), DIAG_EVERY (20).
"""
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass

import torch

from custom_dataset import DynQRIEmbedderSameDatasetTrainDataset, DynQRIEmbedderSameDatasetCollator

FLOOR = float(os.environ.get("FLOOR", "0.1"))
TEACHER_MAXLEN = int(os.environ.get("TEACHER_MAXLEN", "1024"))


def row_key(prompt, query):
    return hashlib.sha1((prompt + "\n" + query).encode("utf-8", "ignore")).hexdigest()


def text_key(text):
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:20]


class Reason2VecTrainDataset(DynQRIEmbedderSameDatasetTrainDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pg_map = {}
        path = os.environ.get("POSGRADE_MAP", "")
        if path:
            with open(path) as fh:
                for line in fh:
                    r = json.loads(line)
                    self.pg_map[r["key"]] = r["eg"]
        self.pg_diag_every = int(os.environ.get("DIAG_EVERY", "20"))
        self._pg_step = 0
        if self.process_index == 0:
            n = sum(len(v) for v in self.pg_map.values())
            print(f">>> [reason2vec-data] graded positives: {len(self.pg_map)} rows, {n} graded positives from {path or 'none'}; "
                  f"w = max(E - 2, {FLOOR})", flush=True)

    def __getitem__(self, _):
        batch_indices, no_in_batch_neg_flag = self.batch_datas[self.step]
        cur_batch_size = int(len(batch_indices) / self.num_processes)
        batch_indices = batch_indices[self.process_index * cur_batch_size: (self.process_index + 1) * cur_batch_size]
        batch_data = self.dataset[batch_indices]
        self.step += 1
        q, rq, p, ts, pos_counts = self._create_batch_data(batch_raw_data=batch_data)
        return q, rq, p, ts, no_in_batch_neg_flag, pos_counts

    def _draw_positive(self, prompt, query, pos):
        eg = self.pg_map.get(row_key(prompt, query))
        if not eg:
            return random.choice(list(range(len(pos)))), None, None
        E = [eg.get(text_key(p)) for p in pos]
        known = [e for e in E if e is not None]
        if not known:
            return random.choice(list(range(len(pos)))), None, None
        w_known = [max(e - 2.0, FLOOR) for e in known]
        w_fill = sum(w_known) / len(w_known)
        w = [max(e - 2.0, FLOOR) if e is not None else w_fill for e in E]
        j = random.choices(range(len(pos)), weights=w, k=1)[0]
        return j, E[j], sum(known) / len(known)

    def _create_batch_data(self, batch_raw_data):
        queries, reasoning_queries, passages, pos_counts = [], [], [], []
        train_group_size, _ = self._get_train_group_size(batch_raw_data)
        n_entry, drawn_e, mean_e = 0, [], []
        for i in range(len(batch_raw_data["query"])):
            prompt = batch_raw_data["prompt"][i] if "prompt" in batch_raw_data else self.args.query_instruction_for_retrieval
            queries.append(self.args.query_instruction_format.format(prompt, batch_raw_data["query"][i]))
            reasoning_queries.append(self.args.query_instruction_format.format(prompt, batch_raw_data["reasoning_query"][i]))
            pos, negs = batch_raw_data["pos"][i], batch_raw_data["neg"][i]
            p0, e0, em = self._draw_positive(prompt, batch_raw_data["query"][i], pos)
            if em is not None:
                n_entry += 1
                mean_e.append(em)
                if e0 is not None:
                    drawn_e.append(e0)
            n_neg = train_group_size - 1
            neg_all = list(range(len(negs)))
            if len(negs) < n_neg:
                neg_idxs = random.sample(neg_all * math.ceil(n_neg / len(negs)), n_neg)
            else:
                neg_idxs = random.sample(neg_all, n_neg)
            group = [self._shuffle_text(pos[p0])] + [negs[j] for j in neg_idxs]
            if self.args.passage_instruction_for_retrieval is not None:
                group = [self.args.passage_instruction_format.format(self.args.passage_instruction_for_retrieval, x)
                         for x in group]
            passages.extend(group)
            pos_counts.append(1)
        if self.process_index == 0 and self.pg_diag_every > 0 and self._pg_step % self.pg_diag_every == 0:
            de = sum(drawn_e) / len(drawn_e) if drawn_e else float("nan")
            me = sum(mean_e) / len(mean_e) if mean_e else float("nan")
            print(f">>> [reason2vec-data] batch {self._pg_step} (rank 0): {len(queries)} queries x {train_group_size}, rows with "
                  f"grades {n_entry}, mean E of drawn positives {de:.2f} vs row mean {me:.2f}", flush=True)
        self._pg_step += 1
        return queries, reasoning_queries, passages, None, pos_counts


@dataclass
class Reason2VecCollator(DynQRIEmbedderSameDatasetCollator):
    def __call__(self, features):
        base = super().__call__([features[0][:5]])
        base["pos_counts"] = torch.tensor(features[0][5], dtype=torch.long)
        enc = self.tokenizer(features[0][1], truncation=True, max_length=TEACHER_MAXLEN, return_tensors=None)
        if self.sub_batch_size is None or self.sub_batch_size <= 0:
            base["teacher_queries"] = self.tokenizer.pad(enc, padding=self.padding, max_length=TEACHER_MAXLEN,
                                                         pad_to_multiple_of=self.pad_to_multiple_of, return_tensors=self.return_tensors)
        else:
            out = []
            n = len(enc["attention_mask"])
            for i in range(0, n, self.sub_batch_size):
                sub = {k: v[i:i + self.sub_batch_size] for k, v in enc.items()}
                out.append(self.tokenizer.pad(sub, padding=self.padding, max_length=TEACHER_MAXLEN,
                                              pad_to_multiple_of=self.pad_to_multiple_of, return_tensors=self.return_tensors))
            base["teacher_queries"] = out
        return base
