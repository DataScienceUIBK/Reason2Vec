# Reproducibility checks

We checked this repository against the run that produced Reason2Vec-4B (BRIGHT nDCG@10 44.47) and the run that produced
Reason2Vec-8B-teacher. This page lists what was checked and what we measured.

## 1. Same inputs (byte-identical)

`scripts/prepare_data.py` downloads every training input and compares it with the SHA-256 of the file used in the paper's run:

- the 12 ReasonEmbed files (`hanhainebula/reason-embed-data`, revision `8dada2e`), as released;
- the 15 files of `DataScience-UIBK/Reason2Vec-train`;
- the graded-positives map (`DataScience-UIBK/Reason2Vec-graded-positives`).

All 28 match. The starting checkpoint (`hanhainebula/qwen3-4b-ft-msmarco`), the 8B teacher and the released Reason2Vec-4B,
Reason2Vec-8B-teacher and Reason2Vec-Agent-4B weights are byte-identical (every safetensors shard) to the checkpoints of the paper's runs.

FlagEmbedding reads a data folder in `os.listdir` order, which depends on the file system. The data script therefore writes the
file lists `data/reason2vec_4b.files` and `data/reason2vec_teacher_8b.files` in the exact order recorded in the logs of the paper's runs, and
the training scripts pass these lists, so the batches are the same on any machine.

## 2. Same training computation

We ran the original training code of the 44.47 run (A), this repository's `scripts/train_reason2vec_4b.sh` (B) and the original code
again (C), each for 20 steps on 4 H100s, from the same start model, teacher, data and seed, with every loss term switched on
from step 2.

| Step | Loss A (original) | Loss B (this repo) | Loss C (original again) |
|---|---|---|---|
| 0 | 2.8757 | 2.8757 | 2.8757 |
| 1 | 3.6062 | 3.6062 | 3.6062 |
| 2 (all losses on) | 7.1368 | 7.1368 | 7.1368 |
| 3 | 11.9980 | 11.9802 | 11.9779 |
| 10 | 3.8658 | 3.8724 | 3.8769 |
| 19 | 3.8321 | 3.8452 | 3.8398 |

- **Identical at identical weights.** Steps 0 to 2 match in every loss term (contrastive, reasoning teacher, 8B teacher) and in
  the gradient norm (0.658, 1.200, 2.986), so the two code bases compute the same objective and the same gradients.
- **Same data.** The batch sampler (graded positives, negatives) produces identical batches in A and B for all steps; it runs on
  the CPU, so this comparison is exact.
- **Same run-to-run variation.** From step 3, GPU kernels that are not bit-deterministic make every run drift slightly. The
  repository's run stays as close to the original as the original stays to itself: the largest loss difference over 20 steps
  is 0.018 between A and B and 0.020 between A and C, with the same pattern for each loss term.

The same comparison was made for `scripts/train_reason2vec_8b_teacher.sh` against the original code of the 8B teacher's run, with the
teacher's data and settings (run on the 4B start model; the code path does not depend on the model size). Steps 0 to 2 are
identical (losses 2.9381, 2.0077, 2.8605 in all three runs), and the largest loss difference over 20 steps is 0.035 between the
original and this repository and 0.045 between two runs of the original.

## 3. Fresh environment

We installed `requirements.txt` into a new Python 3.10 environment and ran `scripts/train_reason2vec_4b.sh` for 3 steps with every loss
term on and the final merge switched on.

- **Same numbers.** The losses at step 2 equal those of the environment of the paper's run (total 7.1368, contrastive 4.1673,
  reasoning teacher 0.7068, 8B teacher 2.2628).
- **Same model structure.** The merged model differs from the start model in exactly the trained weights: all 88 weight tensors
  of layers 28 to 35 (trained in full) and the seven LoRA projections of layers 0 to 27 (196 tensors). The embeddings, the
  final norm and the norms of layers 0 to 27 are unchanged (114 tensors). The released Reason2Vec-4B has the same structure.
- **Usage snippets.** Both snippets of the README's quick start run as printed and rank the relevant document first.

## 4. Same evaluation

In the fresh environment we downloaded Reason2Vec-4B from the Hugging Face Hub and encoded all 12 BRIGHT domains with the repository's
evaluation. The ranked lists (top 2,000 documents per query, with their scores) are **byte-identical** to those of the paper's
evaluation in all 12 domains. Scored by `scripts/eval_bright.sh` at its default BRIGHT revision, they give **44.47** nDCG@10, with
every domain equal to the paper's value. A final end-to-end run of `scripts/eval_bright.sh` (4 GPUs, one domain, from download
to score) again returns byte-identical ranked lists.

### BRIGHT label revision

In November 2026 the BRIGHT maintainers revised the relevance labels of four domains on the Hugging Face Hub
(`xlangai/BRIGHT` commits `c12d445` and `8c3fa98`). All our numbers use the last revision before these changes, `3066d29`, and
almost all published results we compare with predate them, so `scripts/eval_bright.sh` evaluates on that revision by default. Set `BRIGHT_REVISION=main` to use the revised labels. With the same ranked lists, Reason2Vec-4B scores (nDCG@10):

| BRIGHT revision | Biology | Earth Sci. | Robotics | Stack Overflow | Other 8 domains | Average |
|---|---|---|---|---|---|---|
| `3066d29` (all numbers here) | 69.886 | 62.914 | 38.682 | 42.136 | equal | **44.466** |
| `main` (revised labels) | 71.282 | 63.505 | 38.744 | 43.165 | equal | **44.723** |

## What a full retrain gives

Training is not bit-deterministic on GPUs, so a full retrain will not reproduce 44.47 to the last digit; expect a result close to
it, not identical. The released Reason2Vec-4B weights reproduce 44.47 exactly (section 4).
