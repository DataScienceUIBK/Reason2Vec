<div align="center">

# 🧠 Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning

**A training method that uses LLM reasoning only in training. At test time, the retriever encodes the plain query once, with no LLM.**

[![Model](https://img.shields.io/badge/🤗%20Model-Reason2Vec--4B-yellow)](https://huggingface.co/DataScience-UIBK/Reason2Vec-4B)
[![Teacher](https://img.shields.io/badge/🤗%20Model-Reason2Vec--8B--teacher-yellow)](https://huggingface.co/DataScience-UIBK/Reason2Vec-8B-teacher)
[![Agent](https://img.shields.io/badge/🤗%20Model-Reason2Vec--Agent--4B-yellow)](https://huggingface.co/DataScience-UIBK/Reason2Vec-Agent-4B)
[![Data](https://img.shields.io/badge/🤗%20Dataset-Reason2Vec--train-orange)](https://huggingface.co/datasets/DataScience-UIBK/Reason2Vec-train)
[![Grades](https://img.shields.io/badge/🤗%20Dataset-Reason2Vec--graded--positives-orange)](https://huggingface.co/datasets/DataScience-UIBK/Reason2Vec-graded-positives)
<br>
[![BRIGHT](https://img.shields.io/badge/BRIGHT%20nDCG@10-44.5-0F6E8C)](#-results)
[![TEMPO](https://img.shields.io/badge/TEMPO%20nDCG@10-34.7-0F6E8C)](#-beyond-bright)
[![BRIGHT-Pro](https://img.shields.io/badge/BRIGHT--Pro%20α--nDCG@25-72.8-0F6E8C)](#-beyond-bright)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10-blue)](requirements.txt)

</div>

In reasoning-intensive retrieval, the relevant document often explains a principle that the query never names. The strongest
systems therefore call a large language model (LLM) for every query, to write out the reasoning or to run a search agent.
**Reason2Vec uses LLM reasoning in training instead.** Every training query already comes with a reasoning text that an LLM wrote.
During training, the retriever reads this text token by token to rank the candidate documents, and its single vector of the plain
query learns to reproduce that ranking. The trained model, **Reason2Vec-4B**, is an ordinary dense retriever: one vector per query,
one dot product per document, no LLM at test time.

## ✨ Highlights

- 🏆 **44.5 nDCG@10 on BRIGHT** with the original queries: **6.2 points above** the best published retriever that uses no LLM
  at test time (llama-nv-embed-reasoning-3b, 38.3) and **7.4 above** ReasonEmbed-Qwen3-4B, which shares its backbone. It is also
  4.9 above MRE-T1 (39.6), the strongest model that generates reasoning before retrieval.
- 🧩 **Best on 7 of the 12 BRIGHT domains**, with the largest margins on LeetCode (52.0 vs 43.2), Biology (69.9 vs 63.4) and
  Stack Overflow (42.1 vs 36.6).
- 🌍 **Leads beyond BRIGHT**: best average on TEMPO (34.7) and on BRIGHT-Pro (72.8 α-nDCG@25, best on all seven domains), and
  on par with an 8B model on the medical benchmark R2MED.
- 💡 **No test-time reasoning needed**: with the plain query, Reason2Vec-4B matches a control model that receives GPT-4's reasoning at
  test time (44.5 vs 44.6).
- 🤖 **A strong search tool for agents**: with the same open-weight LLM, an agent built on Reason2Vec-4B scores **5.0 points above**
  NVIDIA's agentic retrieval pipeline on BRIGHT (46.3 vs 41.3).
- 🔁 **Fully open**: weights, training data, graded labels and the training code, checked against the paper's run (see
  [Reproducibility checks](#-reproducibility-checks)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bright_leaderboard_dark.png">
    <img src="assets/bright_leaderboard_light.png" width="760" alt="BRIGHT nDCG@10 of retrievers that use no LLM at test time: Reason2Vec-4B 44.5, llama-nv-embed-reasoning-3b 38.3, ReasonEmbed-Qwen3-8B 38.1, ReasonEmbed-Qwen3-4B 37.1, DIVER-Retriever-4B 31.9, Seed-1.5-Embedding 27.2, RaDeR-7B 25.5, ReasonIR-8B 24.4, Qwen3-Embedding-8B 22.8, BM25 14.5">
  </picture>
</p>

## 📑 Contents

- [How Reason2Vec works](#-how-reason2vec-works)
- [Models and data](#-models-and-data)
- [Quick start](#-quick-start)
- [Results](#-results)
- [Installation](#%EF%B8%8F-installation)
- [Reproduce the paper](#-reproduce-the-paper)
- [Repository layout](#%EF%B8%8F-repository-layout)
- [Citation](#-citation)

## 🔍 How Reason2Vec works

<p align="center"><img src="assets/reason2vec_overview.png" width="900" alt="Reason2Vec overview: prior pipelines call an LLM for every query; Reason2Vec-4B encodes the plain query; during training the same encoder reads the reasoning text token by token and teaches its own query vector"></p>

Reason2Vec starts from ReasonEmbed's training recipe (a contrastive loss whose query weights depend on how much the reasoning helps)
and adds three training signals:

1. **🎓 The privileged reasoning teacher (self-distillation).** The teacher is the retriever itself. It reads the reasoning
   text $r$ of a training query and scores each candidate document $d$ by late interaction over the final-layer token states
   (computed without gradient):

   $$t(r,d)=\frac{1}{|r|}\sum_{i}\max_{j}\ \mathbf{h}_i(r)^{\top}\mathbf{h}_j(d)$$

   The teacher distribution mixes this score with the student's own score, $p_T\propto\exp\big((\mathrm{sg}[s(q,d)]+t(r,d))/2\tau\big)$,
   and the single vector of the plain query is trained toward it with $\mathrm{KL}(p_T\,\Vert\,p_S)$. The reasoning text is
   used **only in training**.
2. **⚖️ Graded positives.** ReasonEmbed's positives are regraded by Qwen3.8-27B on ReasonEmbed's 1 to 5 scale, and each
   step's positive is drawn with probability proportional to $\max(\mathbb{E}[g]-2,\,0.1)$, so the most relevant positives
   are drawn most often (450,979 graded positives).
3. **🐘 A larger retriever as a second teacher.** An 8B retriever trained with signals 1 and 2 is frozen, and its
   single-vector scores are distilled into the 4B student.

The final objective is $\mathcal{L}=\mathcal{L}_{\mathrm{RI}}+\mathcal{L}_{\mathrm{SD}}+\mathcal{L}_{8\mathrm{B}}$. The
training data adds real questions to ReasonEmbed's release: cleaned ReasonRank questions, StackExchange questions with the
Wikipedia pages cited by their accepted answers, LeetCode "similar questions" pairs and NuminaMath technique pairs.

<p align="center"><img src="assets/reason2vec_ablation.png" width="820" alt="Left: cumulative BRIGHT scores as training steps are added, self-distillation gives the largest gain (+3.20). Right: Reason2Vec-4B with the plain query matches the control with GPT-4 reasoning"></p>

Self-distillation gives the largest share of the 7.95 points that Reason2Vec-4B gains over ReasonEmbed's recipe (left). With the
plain query, Reason2Vec-4B matches a control that is given GPT-4's reasoning at test time (right).

## 📦 Models and data

| | Repository | What it is | Headline |
|---|---|---|---|
| 🥇 | [**DataScience-UIBK/Reason2Vec-4B**](https://huggingface.co/DataScience-UIBK/Reason2Vec-4B) | The retriever trained with Reason2Vec (Qwen3-4B) | BRIGHT **44.47**, TEMPO 34.7, BRIGHT-Pro 72.8, R2MED 43.24 |
| 🐘 | [DataScience-UIBK/Reason2Vec-8B-teacher](https://huggingface.co/DataScience-UIBK/Reason2Vec-8B-teacher) | The frozen 8B teacher used to train Reason2Vec-4B (Qwen3-8B) | BRIGHT 43.07 |
| 🤖 | [DataScience-UIBK/Reason2Vec-Agent-4B](https://huggingface.co/DataScience-UIBK/Reason2Vec-Agent-4B) | A deep-research retriever that searches with the agent's reasoning and query | 79.1% BrowseComp-Plus accuracy with MiniMax-M2.5 (AgentIR-4B: 79.3%) |
| 📚 | [DataScience-UIBK/Reason2Vec-train](https://huggingface.co/datasets/DataScience-UIBK/Reason2Vec-train) | Our 7,525 new training rows (15 files), each with positives, hard negatives and a reasoning text | real questions for 11 of the 12 BRIGHT domains |
| 🏷️ | [DataScience-UIBK/Reason2Vec-graded-positives](https://huggingface.co/datasets/DataScience-UIBK/Reason2Vec-graded-positives) | Expected grades of 450,979 positives of ReasonEmbed's release (46,342 rows) | drives the graded sampling |

Reason2Vec-4B is trained on 91,038 rows per epoch: ReasonEmbed's released data (81,659 rows, used as released from
[hanhainebula/reason-embed-data](https://huggingface.co/datasets/hanhainebula/reason-embed-data)) plus the rows of
Reason2Vec-train (the 927 LeetCode rows appear three times).

## 🚀 Quick start

Reason2Vec-4B is a standard decoder-only embedding model: the query carries a task instruction, documents are encoded as they are,
and the embedding is the normalized last-token state.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("DataScience-UIBK/Reason2Vec-4B")
tok.padding_side = "left"
model = AutoModel.from_pretrained("DataScience-UIBK/Reason2Vec-4B", torch_dtype=torch.bfloat16).cuda().eval()

@torch.no_grad()
def encode(texts):
    batch = tok(texts, padding=True, truncation=True, max_length=8192, return_tensors="pt").to(model.device)
    return F.normalize(model(**batch).last_hidden_state[:, -1].float(), dim=-1)

task = "Given a Biology post, retrieve relevant passages that help answer the post."
q = encode([f"Instruct: {task}\nQuery: Why do onions make us cry but garlic doesn't?"])
d = encode(["Cutting an onion releases alliinase, which produces syn-propanethial-S-oxide, a volatile irritant ...",
            "Onions are a cool-season crop and are usually planted from sets in early spring."])
print(q @ d.T)   # the first document scores higher
```

The same model works with [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding):

```python
from FlagEmbedding import FlagLLMModel

model = FlagLLMModel("DataScience-UIBK/Reason2Vec-4B", query_instruction_for_retrieval=task,
                     query_instruction_format="Instruct: {}\nQuery: {}", use_fp16=True,
                     query_max_length=8192, passage_max_length=8192, devices="cuda:0")
docs = ["Cutting an onion releases alliinase, ...", "Onions are a cool-season crop, ..."]
scores = model.encode_queries(["Why do onions make us cry?"]) @ model.encode_corpus(docs).T
```

A runnable version is in [`examples/quickstart.py`](examples/quickstart.py). BRIGHT's instruction for each domain is in
FlagEmbedding's BRIGHT evaluation (`FlagEmbedding/evaluation/bright/prompts.py`).

## 📊 Results

All numbers use the **original queries** (no LLM rewriting, no reranker). BRIGHT is evaluated with FlagEmbedding's BRIGHT code,
BRIGHT's short task instructions and inputs of up to 8,192 tokens, on BRIGHT revision `3066d29`, the last one before the
November 2026 label changes (see the [note on BRIGHT's label revision](#1-evaluate-on-bright-about-1-hour-on-4-h100s)).
Our harness reproduces the released ReasonEmbed-Qwen3-4B at 37.17 against its published 37.1.

### BRIGHT (nDCG@10)

| Model | Bio. | Earth. | Econ. | Psy. | Rob. | Stack. | Sus. | Leet. | Pony | AoPS | TheoQ. | TheoT. | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 18.9 | 27.2 | 14.9 | 12.5 | 13.6 | 18.4 | 15.0 | 24.4 | 7.9 | 6.2 | 10.4 | 4.9 | 14.5 |
| Qwen3-Embedding-8B | 21.0 | 33.0 | 18.4 | 26.1 | 15.7 | 19.4 | 17.3 | 33.8 | 1.2 | 9.4 | 39.2 | 39.3 | 22.8 |
| ReasonIR-8B | 26.2 | 31.4 | 23.3 | 30.0 | 18.0 | 23.9 | 20.5 | 35.0 | 10.5 | 14.7 | 31.9 | 27.2 | 24.4 |
| RaDeR-7B | 34.6 | 38.9 | 22.1 | 33.0 | 14.8 | 22.5 | 23.7 | 37.3 | 5.0 | 10.2 | 28.4 | 35.1 | 25.5 |
| Seed-1.5-Embedding | 34.8 | 46.9 | 23.4 | 31.6 | 19.1 | 25.4 | 21.0 | 43.2 | 4.9 | 12.2 | 33.3 | 30.5 | 27.2 |
| DIVER-Retriever-4B | 49.0 | 49.7 | 32.0 | 41.9 | 30.2 | 28.4 | 33.7 | 13.3 | 16.2 | 8.6 | 37.5 | 42.3 | 31.9 |
| ReasonEmbed-Qwen3-4B | 55.4 | 54.5 | 34.9 | 46.9 | 34.0 | 36.1 | 37.4 | 34.5 | 13.6 | 11.3 | 41.4 | 45.1 | 37.1 |
| ReasonEmbed-Qwen3-8B | 55.5 | 56.6 | 36.2 | 47.4 | 35.3 | 36.6 | 39.1 | 33.6 | 16.4 | 12.5 | 41.4 | 47.2 | 38.1 |
| llama-nv-embed-reasoning-3b | 63.4 | 60.2 | **39.5** | 45.5 | 32.6 | 34.0 | **43.3** | 37.5 | 15.0 | 10.5 | 39.5 | 38.5 | 38.3 |
| *Reasoning at test time* | | | | | | | | | | | | | |
| MRE-T1-4B (generated reasoning) | 55.3 | 56.5 | 32.9 | 48.2 | 33.1 | 34.2 | 37.3 | 35.0 | 35.5 | 16.7 | **43.3** | 46.9 | 39.6 |
| CRE-T1-4B (generated reasoning) | 57.4 | 54.8 | 30.6 | 48.2 | 33.1 | 36.4 | 35.6 | 14.9 | 31.9 | 11.9 | 41.6 | **48.5** | 37.1 |
| AURA-4B (96 generated tokens) | 47.5 | 48.6 | 28.3 | 43.5 | 23.8 | 31.2 | 34.6 | 40.9 | 14.2 | **17.0** | 43.2 | 43.3 | 34.7 |
| RGLT-8B (latent tokens) | | | | | | | | | | | | | 35.8 |
| SHIFT-8B (latent tokens) | 54.8 | 49.4 | 32.0 | 42.4 | 26.7 | 35.2 | 34.3 | 14.2 | 14.1 | 7.1 | 26.6 | 35.6 | 31.0 |
| LaSER-8B (latent tokens) | 58.0 | 51.8 | 29.0 | 44.1 | 26.0 | 32.9 | 34.5 | 9.2 | 11.7 | 1.6 | 18.7 | 34.0 | 29.3 |
| **Reason2Vec-4B (ours)** | **69.9** | **62.9** | 37.8 | **50.6** | **38.7** | **42.1** | 39.4 | **52.0** | **36.4** | 15.3 | 40.1 | 48.4 | **44.5** |

Published rows as reported by their authors, except Qwen3-Embedding-8B, which is as evaluated by ReasonEmbed. MRE-T1 is
self-reported on its model card, and RGLT reports only its average. The LaSER, SHIFT and RGLT papers report 14.0 instead of 22.8 for
Qwen3-Embedding-8B, so their rows are not directly comparable with the others.

Reason2Vec-4B per domain, unrounded: 69.886 / 62.914 / 37.821 / 50.593 / 38.682 / 42.136 / 39.392 / 51.978 / 36.383 / 15.336 /
40.108 / 48.368, average **44.466**.

### 🌍 Beyond BRIGHT

**TEMPO** (temporal reasoning, 13 domains, 1,730 questions, official protocol, nDCG@10)

| Model | Bitc. | Card. | IOTA | Mon. | Econ. | Law | Pol. | Hist. | Quant | Trav. | Work. | Gen. | HSM | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 6.2 | 13.4 | 9.7 | 2.8 | 5.8 | 12.7 | 32.7 | 9.2 | 2.5 | 4.6 | 6.2 | 13.3 | 21.2 | 10.8 |
| GritLM-7B | **19.1** | 21.7 | 36.6 | 14.7 | 17.2 | 38.3 | 41.4 | 27.3 | 21.6 | 25.0 | 30.8 | 26.9 | 33.4 | 27.2 |
| ReasonIR-8B | 16.3 | 22.9 | 41.7 | 19.6 | 20.0 | 37.9 | 35.4 | 34.3 | 19.5 | 21.4 | 30.0 | 30.3 | 24.7 | 27.2 |
| RaDeR-7B | 14.9 | 18.6 | 19.2 | 21.0 | 22.7 | 33.5 | 32.4 | 25.8 | **27.8** | 26.1 | 36.6 | 18.7 | 16.9 | 24.2 |
| SFR-Embedding-Mistral | 17.6 | 28.1 | 37.1 | **23.7** | 21.9 | **40.8** | 44.9 | 32.4 | 16.8 | **29.7** | 31.6 | 31.7 | 33.5 | 30.0 |
| E5-Mistral-7B | 16.3 | **35.7** | 41.7 | 20.0 | 25.0 | 34.0 | 47.9 | 28.7 | 13.8 | 28.3 | 32.9 | 33.5 | 37.7 | 30.4 |
| DIVER-Retriever-4B | 17.4 | 29.3 | 38.2 | 20.3 | 27.8 | 40.4 | 45.5 | 34.5 | 27.2 | 26.8 | 42.6 | 35.6 | 31.0 | 32.0 |
| **Reason2Vec-4B** | 16.1 | 33.0 | **42.6** | 16.8 | **39.3** | 34.8 | **56.0** | **40.9** | 21.3 | 21.1 | **52.3** | **36.6** | **39.6** | **34.7** |

**BRIGHT-Pro** (expert-collected evidence for 739 BRIGHT StackExchange queries, static protocol, α-nDCG@25)

| Model | Bio. | Earth. | Econ. | Psy. | Rob. | Stack. | Sus. | **Avg.** |
|---|---|---|---|---|---|---|---|---|
| BM25 | 41.9 | 49.1 | 40.2 | 30.6 | 39.2 | 40.2 | 40.7 | 40.3 |
| ReasonIR-8B | 42.6 | 52.2 | 34.9 | 35.6 | 40.9 | 45.7 | 35.1 | 41.0 |
| Qwen3-Embedding-8B | 52.7 | 58.6 | 46.0 | 46.6 | 48.4 | 52.8 | 41.0 | 49.5 |
| RTriever-4B | 63.1 | 64.7 | 53.6 | 50.1 | 49.2 | 52.7 | 53.9 | 55.3 |
| DIVER-4B-1020 | 72.8 | 72.1 | 61.9 | 59.9 | 56.7 | 63.8 | 58.8 | 63.7 |
| BGE-Reasoner-Embed-Qwen3-8B | 73.5 | 74.6 | 66.0 | 65.5 | 64.7 | 67.7 | 63.8 | 68.0 |
| ReasonEmbed-Qwen3-4B (our run of the official code) | 75.5 | 77.0 | 65.4 | 65.8 | 65.9 | 69.5 | 66.0 | 69.3 |
| **Reason2Vec-4B** | **79.8** | **80.0** | **70.5** | **70.1** | **69.9** | **72.3** | **67.2** | **72.8** |

Other rows as reported by the BRIGHT-Pro authors. Reason2Vec-4B's lead on BRIGHT-Pro comes from the **newly collected expert
evidence**: 73.6 on the web documents that BRIGHT-Pro's experts added, against 69.0 for ReasonEmbed-Qwen3-4B and 67.0 for
BGE-Reasoner-Embed-Qwen3-8B.

**R2MED** (8 tasks, 876 questions, ReasonEmbed's protocol, nDCG@10): Reason2Vec-4B **43.24**, on par with ReasonEmbed-Qwen3-8B
(43.18), a model twice its size. On the seven medical tasks without BRIGHT's Biology task, it is on par with ReasonEmbed-Qwen3-4B
(39.81 vs 39.54).

### 🤖 Reason2Vec-4B inside a search agent

Reason2Vec-4B ranks the corpus with the question and the agent's searches (all questions, original queries, nDCG@10):

| System | Agent LLM | BRIGHT | TEMPO | R2MED |
|---|---|---|---|---|
| NVIDIA, retriever alone | | 38.3 | | |
| NVIDIA, with agent | gpt-oss-120b | 41.3 | | |
| NVIDIA, with agent | Claude Opus 4.5 (closed) | 50.8 | | |
| **Reason2Vec-4B alone** | | 44.4 | 34.6 | 43.2 |
| **Reason2Vec-4B + agent searches** | gpt-oss-120b | 46.3 | 36.4 | 48.1 |
| **Reason2Vec-4B + agent searches** | MiniMax-M2.5 | **47.0** | **36.4** | **49.8** |

NVIDIA: its agentic retrieval pipeline on llama-nv-embed-reasoning-3b, as reported by Esfandiarpoor et al. (2026). Bold:
best with an open-weight LLM.

### 🧪 What each training signal adds (BRIGHT nDCG@10)

| Training | StackEx. | Coding | Math | **All** |
|---|---|---|---|---|
| ReasonEmbed recipe and data | 41.8 | 23.1 | 33.2 | 36.52 |
| + self-distillation (teacher reads the query) | 41.6 | 34.3 | 32.4 | 38.09 |
| + graded positives | 43.2 | 34.4 | 32.7 | 39.10 |
| + self-distillation (teacher reads the reasoning) | 45.6 | 35.2 | 33.1 | 40.73 |
| + ReasonRank, NuminaMath | 47.1 | 33.5 | 33.2 | 41.37 |
| + StackExchange rows | 48.4 | 30.8 | 34.4 | 41.95 |
| + 8B teacher | 48.6 | 33.9 | 33.9 | 42.50 |
| + top 8 layers trained in full | 48.9 | 35.6 | 33.4 | 42.79 |
| **+ LeetCode rows (Reason2Vec-4B)** | 48.8 | **44.2** | 34.6 | **44.47** |

## 🛠️ Installation

```bash
git clone https://github.com/DataScienceUIBK/Reason2Vec.git && cd Reason2Vec
conda create -n reason2vec python=3.10 -y && conda activate reason2vec
pip install torch==2.6.0
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions behind every number in the paper, including
[FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) at the commit used by ReasonEmbed.

## 🔁 Reproduce the paper

### 1. Evaluate on BRIGHT (about 1 hour on 4 H100s)

```bash
GPUS=4 bash scripts/eval_bright.sh DataScience-UIBK/Reason2Vec-4B
```

This runs FlagEmbedding's BRIGHT evaluation with the paper's settings and writes `eval_results.md` (nDCG@10, Recall@10,
Recall@100 per domain).

> [!NOTE]
> **BRIGHT revision.** In November 2026 the BRIGHT maintainers revised the relevance labels of four domains on the Hub
> (biology, earth science, robotics, Stack Overflow). The script evaluates on revision `3066d29` of `xlangai/BRIGHT`, the
> last revision before these changes. All our numbers use it. The published results we compare with predate the changes, except
> RGLT's average, which comes from the December 2026 version of its paper. `BRIGHT_REVISION=main` uses the revised labels, on
> which Reason2Vec-4B scores **44.72** (biology 71.3, earth science 63.5, Stack Overflow 43.2, robotics 38.7 as before; the
> other eight domains are unchanged).

### 2. Prepare the training data

```bash
python scripts/prepare_data.py --out ./data
```

The script downloads ReasonEmbed's release (12 files, as released) and Reason2Vec-train (15 files), checks every file against the
SHA-256 of the file used in the paper's run, and builds `data/reason2vec_4b` (29 files, 91,038 rows) and `data/reason2vec_teacher_8b`
(21 files). It also writes the file lists in the exact order the paper's runs loaded them, so the batches are the same on any
machine. If you already have ReasonEmbed's data, pass `--reasonembed-dir /path/to/reason-embed-data-0928`.

### 3. Train Reason2Vec-4B (8 GPUs, 1,442 steps, about 5 hours on 8 H100s)

```bash
bash scripts/train_reason2vec_4b.sh
```

The script downloads the starting checkpoint
([hanhainebula/qwen3-4b-ft-msmarco](https://huggingface.co/hanhainebula/qwen3-4b-ft-msmarco)) and the frozen 8B teacher
([DataScience-UIBK/Reason2Vec-8B-teacher](https://huggingface.co/DataScience-UIBK/Reason2Vec-8B-teacher)) and writes the merged
model to `outputs/reason2vec_4b/merged_model`, ready for `scripts/eval_bright.sh`. For two nodes with 4 GPUs each, set
`NNODES=2`, `NPROC_PER_NODE=4`, `NODE_RANK` and `MASTER_ADDR` on each node.

To train the 8B teacher yourself (8 GPUs, 1,364 steps), run `bash scripts/train_reason2vec_8b_teacher.sh` and pass its output to the
4B run with `TEACHER8_PATH=outputs/reason2vec_8b_teacher/merged_model`.

<details>
<summary><b>All training settings</b></summary>

| Setting | Value |
|---|---|
| Start | Qwen3-4B fine-tuned on MS MARCO (`hanhainebula/qwen3-4b-ft-msmarco`) |
| Trainable parameters | LoRA r = 32, α = 64 on layers 0 to 27 (q, k, v, o, gate, up, down); every weight of the top 8 layers trained in full as W0 + 0.1 · D |
| Batch | 8 queries per GPU from one file at a time, 8 GPUs, cross-device negatives; 1 positive and 15 hard negatives per query |
| Lengths | queries and documents 512 tokens; the teacher reads up to 1,024 tokens of the reasoning text |
| Optimizer | AdamW, learning rate 1e-4, warmup 10%, one epoch, bf16, DeepSpeed ZeRO-1, gradient checkpointing |
| Loss | InfoNCE at τ = 0.02 with ReasonEmbed's reasoning-intensity weights (from step 100) + KL to the reasoning teacher (weight 1, from step 100) + KL to the frozen 8B teacher (weight 1, from step 100) |
| Pooling | last token, L2-normalized; query format `Instruct: {task}\nQuery: {query}` |
| Graded positives | positive drawn ∝ max(E[g] − 2, 0.1) on the rows of the grade map |

Each setting is an environment variable of `scripts/train_reason2vec_4b.sh` (see the header of `training/reason2vec_model.py`); the
defaults are the paper's values.
</details>

### ✅ Reproducibility checks

We verified this repository against the paper's run:

- **Same inputs.** Every training file, the grade map, the starting checkpoint and the 8B teacher downloaded by these scripts
  are byte-identical (SHA-256) to the ones used for the paper's Reason2Vec-4B run, and the released Reason2Vec-4B,
  Reason2Vec-8B-teacher and Reason2Vec-Agent-4B weights are byte-identical to the evaluated checkpoints.
- **Same training computation.** From the same start, data and seed, `scripts/train_reason2vec_4b.sh` computes exactly the losses and
  gradients of the original training code (identical in every loss term and in the gradient norm until GPU non-determinism
  sets in), and over 20 steps it stays as close to the original as the original stays to itself (largest loss difference 0.018,
  against 0.020 between two runs of the original). `scripts/train_reason2vec_8b_teacher.sh` passes the same check.
- **Same environment.** In a fresh environment built from `requirements.txt`, training gives the same losses as the paper's
  environment and writes a merged model in which exactly the trained weights changed.
- **Same evaluation.** In that fresh environment, Reason2Vec-4B downloaded from the Hub returns ranked lists byte-identical to the
  paper's evaluation in all 12 domains, and `scripts/eval_bright.sh` scores them at **44.47** nDCG@10, every domain equal to
  the paper's value.

The full measurements are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 🗂️ Repository layout

```
Reason2Vec/
├── training/
│   ├── train_reason2vec.py        entry point
│   ├── reason2vec_model.py        the loss: InfoNCE + reasoning teacher (MaxSim) + frozen 8B teacher
│   ├── reason2vec_data.py         graded-positive sampling, reasoning text for the teacher
│   ├── reason2vec_runner.py       model loading, LoRA + top-layer training, merging
│   ├── reason2vec_topfull.py      top layers trained in full (W0 + c · D)
│   ├── reason2vec_tokens.py       token sets of the late-interaction teacher
│   └── arguments.py, modeling.py, runner.py, trainer.py, custom_dataset.py, ds_stage1.json
│                                  ReasonEmbed's training code, unchanged (MIT, see training/LICENSE_ReasonEmbed)
├── scripts/
│   ├── prepare_data.py            download, verify and assemble the training data
│   ├── train_reason2vec_4b.sh     Reason2Vec-4B
│   ├── train_reason2vec_8b_teacher.sh
│   ├── eval_bright.sh             BRIGHT evaluation
│   └── run_bright_eval.py         FlagEmbedding's BRIGHT evaluation on a fixed BRIGHT revision
├── docs/REPRODUCIBILITY.md        what we checked against the paper's runs, with measurements
├── examples/quickstart.py
└── assets/                        figures
```

## 📝 Citation

A citation will be added here when the paper is public.

## 🙏 Acknowledgements

Reason2Vec builds on [ReasonEmbed](https://github.com/VectorSpaceLab/agentic-search) (training recipe, released data and starting
checkpoint), [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) (training and evaluation framework) and
[BRIGHT](https://brightbenchmark.github.io/). We thank their authors for releasing their work.

## ⚖️ License

The code is released under the [MIT License](LICENSE); `training/` includes ReasonEmbed's MIT-licensed code. The models follow
the Apache-2.0 license of their Qwen3 base models. The training data keeps the licenses of its sources (see the
[Reason2Vec-train](https://huggingface.co/datasets/DataScience-UIBK/Reason2Vec-train) card).
