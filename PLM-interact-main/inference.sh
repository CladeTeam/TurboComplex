#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -euo pipefail


: "${USER:=$(id -un)}"
export USER


nvidia-smi
# export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The inference entrypoint is repository-local and does not import the PyPI
# PLMinteract package. Installing it pulls a large training dependency tree and
# causes expensive resolver backtracking on every preemptible restart.
if ! python -c 'import numpy, torch, transformers, tqdm'; then
  python -m pip install numpy transformers tqdm
fi
python -c 'import numpy, torch, transformers, tqdm; print("[INFO] Python dependencies ready")'


REPO_ROOT="$TC_ROOT/PLM-interact-main"

MODE="saprot"
INPUT_CSV="$TC_ROOT/ecoli-phage/new_data/ppi_pairs/bl21_expression_phage_filtered_pairs/bl21_mean_ge_1000_internal_pairs_undirected.csv"
OUTPUT_CSV="$TC_ROOT/ecoli-phage/pairs/bl21_internal_ge_1000_saprot_pred.csv"
NPROC_PER_NODE=8
EMBEDDING_SIZE=1280
MAX_LENGTH=1650
BATCH_SIZE=100
NUM_WORKERS=32
PREFETCH_FACTOR=8
FLUSH_EVERY=200
AMP_DTYPE="float16"
EXTRA_ARGS=()

ESM2_DEFAULT_CHECKPOINT="$REPO_ROOT/results/retrain_mlm/mlm_pretrain_custom_esm2_t33_650M_UR50D-2026-01-18_06-33-32/epoch_5.pt"
ESM2_DEFAULT_MODEL_PATH="$REPO_ROOT/offline/esm2_t33_650M_UR50D"

SAPROT_DEFAULT_CHECKPOINT="$REPO_ROOT/results/retrain_mlm_sdpa_saprot/mlm_pretrain_origin_custom_SaProt_650M_AF2-2026-03-20_03-41-52/best.pt"
SAPROT_DEFAULT_MODEL_PATH="$REPO_ROOT/SaProt/SaProt_650M_AF2"

CHECKPOINT=""
ESM_MODEL_PATH=""
BACKBONE_TYPE=""
SAPROT_SEQ_MODE=""

usage() {
  cat <<'EOF'
Usage:
  bash inference.sh [options]

Core options:
  --mode esm2|saprot          Select inference pipeline. Default: saprot
  --input_csv PATH            Input CSV with id_1,id_2,seq_1,seq_2
  --output_csv PATH           Output CSV path
  --checkpoint PATH           Override checkpoint path
  --esm_model_path PATH       Override backbone/tokenizer path
  --nproc_per_node N          torchrun processes. Default: 4

Runtime options:
  --embedding_size N          Default: 1280
  --max_length N              Default: 1650
  --batch_size N              Default: 100
  --num_workers N             Default: 4
  --prefetch_factor N         Default: 4
  --flush_every N             Flush part output every N batches
  --amp_dtype float16|bfloat16
  --strict_load               Enable strict checkpoint loading
  --clean_seq                 Force clean_seq for non-SaProt mode
  --no_amp                    Disable AMP
  --no_pin_memory             Disable pin_memory
  --no_persistent_workers     Disable persistent_workers
  --no_cudnn_benchmark        Disable cuDNN benchmark
  --no_tf32                   Disable TF32
  --resume_parts              Resume existing per-rank part files
  --keep_parts                Keep rank parts after successful merge
  --help                      Show this message

Notes:
  1. esm2 mode uses raw AA sequence pairs.
  2. saprot mode uses aa_hash preprocessing automatically during inference.
EOF
}

USE_AMP=1
USE_PIN_MEMORY=1
USE_PERSISTENT_WORKERS=1
USE_CUDNN_BENCHMARK=1
USE_TF32=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --input_csv)
      INPUT_CSV="$2"
      shift 2
      ;;
    --output_csv)
      OUTPUT_CSV="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --esm_model_path)
      ESM_MODEL_PATH="$2"
      shift 2
      ;;
    --nproc_per_node)
      NPROC_PER_NODE="$2"
      shift 2
      ;;
    --embedding_size)
      EMBEDDING_SIZE="$2"
      shift 2
      ;;
    --max_length)
      MAX_LENGTH="$2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --num_workers)
      NUM_WORKERS="$2"
      shift 2
      ;;
    --prefetch_factor)
      PREFETCH_FACTOR="$2"
      shift 2
      ;;
    --flush_every)
      FLUSH_EVERY="$2"
      shift 2
      ;;
    --amp_dtype)
      AMP_DTYPE="$2"
      shift 2
      ;;
    --strict_load|--clean_seq|--resume_parts|--keep_parts)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --no_amp)
      USE_AMP=0
      shift
      ;;
    --no_pin_memory)
      USE_PIN_MEMORY=0
      shift
      ;;
    --no_persistent_workers)
      USE_PERSISTENT_WORKERS=0
      shift
      ;;
    --no_cudnn_benchmark)
      USE_CUDNN_BENCHMARK=0
      shift
      ;;
    --no_tf32)
      USE_TF32=0
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "$MODE" in
  esm2)
    BACKBONE_TYPE="esm2"
    SAPROT_SEQ_MODE="raw"
    CHECKPOINT="${CHECKPOINT:-$ESM2_DEFAULT_CHECKPOINT}"
    ESM_MODEL_PATH="${ESM_MODEL_PATH:-$ESM2_DEFAULT_MODEL_PATH}"
    ;;
  saprot)
    BACKBONE_TYPE="saprot"
    SAPROT_SEQ_MODE="aa_hash"
    CHECKPOINT="${CHECKPOINT:-$SAPROT_DEFAULT_CHECKPOINT}"
    ESM_MODEL_PATH="${ESM_MODEL_PATH:-$SAPROT_DEFAULT_MODEL_PATH}"
    ;;
  *)
    echo "Unsupported --mode: $MODE. Use esm2 or saprot." >&2
    exit 1
    ;;
esac

mkdir -p "$(dirname "$OUTPUT_CSV")"

CMD=(
  torchrun
  --nproc_per_node="$NPROC_PER_NODE"
  "$REPO_ROOT/PLMinteract/inference/inference_ppi_pairs_ddp.py"
  --input_csv "$INPUT_CSV"
  --output_csv "$OUTPUT_CSV"
  --checkpoint "$CHECKPOINT"
  --esm_model_path "$ESM_MODEL_PATH"
  --backbone_type "$BACKBONE_TYPE"
  --saprot_seq_mode "$SAPROT_SEQ_MODE"
  --embedding_size "$EMBEDDING_SIZE"
  --max_length "$MAX_LENGTH"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --prefetch_factor "$PREFETCH_FACTOR"
  --flush_every "$FLUSH_EVERY"
  --amp_dtype "$AMP_DTYPE"
)

if [[ "$USE_PIN_MEMORY" -eq 1 ]]; then
  CMD+=(--pin_memory)
fi
if [[ "$USE_PERSISTENT_WORKERS" -eq 1 ]]; then
  CMD+=(--persistent_workers)
fi
if [[ "$USE_AMP" -eq 1 ]]; then
  CMD+=(--amp)
fi
if [[ "$USE_CUDNN_BENCHMARK" -eq 1 ]]; then
  CMD+=(--cudnn_benchmark)
fi
if [[ "$USE_TF32" -eq 1 ]]; then
  CMD+=(--tf32)
fi
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[INFO] mode=$MODE"
echo "[INFO] checkpoint=$CHECKPOINT"
echo "[INFO] esm_model_path=$ESM_MODEL_PATH"
echo "[INFO] output_csv=$OUTPUT_CSV"

"${CMD[@]}"


#   --mode esm2 \


#   --mode saprot \


#   --mode saprot \
#   --checkpoint /你的/best.pt \
#   --esm_model_path /你的/SaProt_650M_AF2 \
#   --output_csv /你的/output.csv
