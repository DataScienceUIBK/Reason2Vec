#!/bin/bash
# BRIGHT evaluation of a Reason2Vec model with FlagEmbedding's BRIGHT harness (original queries, 12 domains, nDCG@10).
# This is the exact command behind the paper's BRIGHT numbers (Reason2Vec-4B: 44.47 average).
# Usage:   bash scripts/eval_bright.sh [MODEL] [OUTPUT_DIR]
#          MODEL defaults to DataScience-UIBK/Reason2Vec-4B; GPUS (default 4) sets how many GPUs encode the corpora.
#          BRIGHT_REVISION (default 3066d29, the last xlangai/BRIGHT revision before the November 2026 label changes, used
#          for all numbers in this repository) selects the revision; BRIGHT_REVISION=main uses the revised labels.
#          DATASETS (default: all 12 domains) evaluates a subset, e.g. DATASETS="biology pony".
# Takes about 1 hour on 4 H100s; results in OUTPUT_DIR/eval_results.md (one OUTPUT_DIR per model and BRIGHT revision).
set -eo pipefail
MODEL=${1:-DataScience-UIBK/Reason2Vec-4B}
export BRIGHT_REVISION=${BRIGHT_REVISION:-3066d29c9651a576c8aba4832d249807b181ecae}
OUT=${2:-./outputs/bright_eval/$(basename "$MODEL")_bright-${BRIGHT_REVISION:0:7}}
GPUS=${GPUS:-4}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEVICES=$(seq -s ' ' -f 'cuda:%g' 0 $((GPUS - 1)))
export TOKENIZERS_PARALLELISM=false
# keep faiss-cpu's BLAS threads bounded on many-core nodes
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16} MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
mkdir -p "$OUT"; cd "$OUT"
DS=${DATASETS:-"biology earth_science economics psychology robotics stackoverflow sustainable_living leetcode pony aops theoremqa_questions theoremqa_theorems"}
python "$HERE/run_bright_eval.py" \
  --task_type short --use_special_instructions True \
  --eval_name bright_short --dataset_dir "./data_bright_${BRIGHT_REVISION:0:7}" --dataset_names $DS --splits examples \
  --output_dir ./search_results --search_top_k 2000 \
  --cache_path ./cache_data --overwrite False --k_values 1 10 100 \
  --eval_output_method markdown --eval_output_path ./eval_results.md \
  --eval_metrics ndcg_at_10 recall_at_10 recall_at_100 \
  --embedder_name_or_path "$MODEL" --embedder_model_class decoder-only-base \
  --query_instruction_format_for_retrieval 'Instruct: {}\nQuery: {}' --pooling_method last_token \
  --devices $DEVICES --cache_dir ./cache_model \
  --embedder_batch_size 8 --embedder_query_max_length 8192 --embedder_passage_max_length 8192
cat ./eval_results.md
