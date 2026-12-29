#!/bin/bash
# Reason2Vec-8B teacher (BRIGHT nDCG@10 43.07): the frozen teacher whose scores Reason2Vec-4B also distils.
#   start   : hanhainebula/qwen3-8b-ft-msmarco
#   data    : data/reason2vec_teacher_8b.files (ReasonEmbed + cleaned ReasonRank + NuminaMath; run scripts/prepare_data.py first)
#   signals : ReasonEmbed's reasoning-intensity-weighted InfoNCE + graded positives + the privileged reasoning teacher
#             (self-distillation); LoRA r32 on every layer; no larger teacher
#   compute : 8 GPUs, 1,364 steps, about 4.5 hours on 8 H100s
# Usage:   bash scripts/train_reason2vec_8b_teacher.sh
# Options (environment): DATA, OUTPUT_DIR, BASE_MODEL, NPROC_PER_NODE, NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT, SEED,
#   MAX_STEPS, SAVE_MERGED (True), KD_START (100), QRI_START (100), DIAG_EVERY (20)
set -eo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA=${DATA:-$HERE/data}
OUTPUT_DIR=${OUTPUT_DIR:-$HERE/outputs/reason2vec_8b_teacher}
BASE_MODEL=${BASE_MODEL:-hanhainebula/qwen3-8b-ft-msmarco}
[ -s "$DATA/reason2vec_teacher_8b.files" ] || { echo "missing $DATA/reason2vec_teacher_8b.files: run python scripts/prepare_data.py --out $DATA"; exit 1; }

# Reason2Vec settings (the paper's values)
export TEACHER8_PATH=""                                # no larger teacher
export TOPFULL_N=0                                     # LoRA on every layer
export POSGRADE_MAP=$DATA/posgrade_map.jsonl FLOOR=0.1 # graded positives
export KD_W=1.0 KD_START=${KD_START:-100} TEACHER_MAXLEN=1024 MAXSIM_CHUNK=32 DIAG_EVERY=${DIAG_EVERY:-20}
export TOKENIZERS_PARALLELISM=false WANDB_MODE=${WANDB_MODE:-disabled} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORLD=$(( ${NNODES:-1} * ${NPROC_PER_NODE:-8} ))
if [ "$WORLD" != "8" ]; then
  echo "WARNING: $WORLD GPUs. The paper's recipe uses 8 (8 queries per GPU and cross-device negatives), so another count changes the"
  echo "         global batch and the number of steps; results will differ from the paper's."
fi
mapfile -t FILES < "$DATA/reason2vec_teacher_8b.files"
CACHE_PATH=${CACHE_PATH:-$HERE/.cache/datasets}
# build the datasets cache once, in one process, before the GPU processes start (they then all read it)
python - "$CACHE_PATH" "${FILES[@]}" <<'PY'
import sys, datasets
for f in sys.argv[2:]:
    datasets.load_dataset("json", data_files=f, split="train", cache_dir=sys.argv[1])
PY
mkdir -p "$OUTPUT_DIR"
cd "$HERE/training"
torchrun --nnodes "${NNODES:-1}" --node_rank "${NODE_RANK:-0}" --nproc_per_node "${NPROC_PER_NODE:-8}" \
  --master_addr "${MASTER_ADDR:-127.0.0.1}" --master_port "${MASTER_PORT:-29500}" \
  train_reason2vec.py \
  --model_name_or_path "$BASE_MODEL" \
  --use_lora True --lora_rank 32 --lora_alpha 64 \
  --target_modules q_proj k_proj v_proj o_proj gate_proj down_proj up_proj --save_merged_lora_model "${SAVE_MERGED:-True}" \
  --train_data "${FILES[@]}" --cache_path "$CACHE_PATH" --train_group_size 16 \
  --query_max_len 512 --passage_max_len 512 --pad_to_multiple_of 8 \
  --reasoning_query_max_len 512 --query_instruction_format 'Instruct: {}\nQuery: {}' \
  --knowledge_distillation False --same_dataset_within_batch True --small_threshold 0 --drop_threshold 0 \
  --output_dir "$OUTPUT_DIR" --overwrite_output_dir --learning_rate 1e-4 --bf16 --num_train_epochs 1 \
  --per_device_train_batch_size 8 --dataloader_drop_last True --warmup_ratio 0.1 --gradient_checkpointing \
  --deepspeed ./ds_stage1.json --logging_steps 1 --save_steps "${SAVE_STEPS:-500}" --save_total_limit "${SAVE_TOTAL_LIMIT:-1}" \
  --negatives_cross_device --temperature 0.02 --sentence_pooling_method last_token --normalize_embeddings True \
  --sub_batch_size 4 --qri_start_step "${QRI_START:-100}" --seed "${SEED:-42}" \
  ${MAX_STEPS:+--max_steps ${MAX_STEPS}}
echo "Reason2Vec-8B teacher done: $OUTPUT_DIR/merged_model"
