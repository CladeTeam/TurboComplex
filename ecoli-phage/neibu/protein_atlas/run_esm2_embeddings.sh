#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
set -euo pipefail

ROOT="$TC_ROOT/ecoli-phage/neibu/protein_atlas"
MODEL_PATH="${MODEL_PATH:-$TC_ROOT/PLM-interact-main/offline/esm2_t33_650M_UR50D}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
BATCH_SIZE="${BATCH_SIZE:-2}"
NUM_WORKERS="${NUM_WORKERS:-2}"
OVERWRITE="${OVERWRITE:-0}"
SHARD_DIR="${SHARD_DIR:-$ROOT/embeddings/esm2_shards_${NPROC_PER_NODE}}"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "Missing ESM2 model config: $MODEL_PATH/config.json" >&2
  exit 1
fi
if ! command -v torchrun >/dev/null 2>&1; then
  echo "torchrun is unavailable in the current environment." >&2
  exit 1
fi
python3 -c "import torch, transformers, tqdm, numpy" >/dev/null
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'"

mkdir -p "$SHARD_DIR" "$ROOT/logs"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

EXTRA_ARGS=()
if [[ "$OVERWRITE" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

torchrun \
  --standalone \
  --nproc_per_node="$NPROC_PER_NODE" \
  "$ROOT/scripts/extract_esm2_embeddings.py" \
  --input-csv "$ROOT/data/unique_sequences.csv" \
  --model-path "$MODEL_PATH" \
  --output-dir "$SHARD_DIR" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --chunk-residues 1022 \
  --amp \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$ROOT/logs/esm2_extraction.log"

python3 "$ROOT/scripts/merge_esm2_embeddings.py" \
  --input-csv "$ROOT/data/unique_sequences.csv" \
  --shard-dir "$SHARD_DIR" \
  --output-npy "$ROOT/embeddings/esm2_embeddings.npy" \
  --output-ids "$ROOT/embeddings/esm2_embedding_ids.txt" \
  2>&1 | tee "$ROOT/logs/esm2_merge.log"
