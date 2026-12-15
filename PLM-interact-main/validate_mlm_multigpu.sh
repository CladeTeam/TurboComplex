#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -euo pipefail

REPO_DIR="$TC_ROOT/PLM-interact-main"
DATA_DIR="${REPO_DIR}/data"

VAL_IN="${DATA_DIR}/protein_sequences_val_dedup.csv"
VAL_OUT="${DATA_DIR}/protein_sequences_val_dedup.query_text_label.csv"

MODEL_NAME="${MODEL_NAME:-esm2_t33_650M_UR50D}"
EMBEDDING_SIZE="${EMBEDDING_SIZE:-1280}"
OFFLINE_MODEL_DIR="${OFFLINE_MODEL_DIR:-$TC_ROOT/PLM-interact-main/offline}"
OFFLINE_MODEL_DIR="${OFFLINE_MODEL_DIR%/}/"

MAX_LENGTH="${MAX_LENGTH:-2146}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE_VAL="${BATCH_SIZE_VAL:-16}"

GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
SEED="${SEED:-2}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/results/retrain_mlm}"
OUTPUT_ROOT="${OUTPUT_ROOT%/}/"

python3 - <<'PY' "${VAL_IN}" "${VAL_OUT}"
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
if not src.exists():
    raise SystemExit(f"Missing input file: {src}")

with src.open("r", encoding="utf-8") as r:
    header = r.readline()
    if not header:
        raise SystemExit(f"Empty file: {src}")
    content = r.read()

dst.parent.mkdir(parents=True, exist_ok=True)
with dst.open("w", encoding="utf-8") as w:
    w.write("query,text,label\n")
    w.write(content)
print(f"Wrote {dst}")
PY

if [ ! -d "${OFFLINE_MODEL_DIR}${MODEL_NAME}" ]; then
  echo "Missing offline model dir: ${OFFLINE_MODEL_DIR}${MODEL_NAME}" >&2
  exit 1
fi

RUN_DIR="${RUN_DIR:-}"
if [ -z "${RUN_DIR}" ]; then
  RUN_DIR="$(ls -dt "${OUTPUT_ROOT}"*/ 2>/dev/null | head -n 1 || true)"
fi
if [ -z "${RUN_DIR}" ]; then
  echo "Could not find a training run dir under ${OUTPUT_ROOT}. Set RUN_DIR explicitly." >&2
  exit 1
fi
RUN_DIR="${RUN_DIR%/}/"

EVAL_OUT="${EVAL_OUT:-${RUN_DIR}eval_val/}"
EVAL_OUT="${EVAL_OUT%/}/"
mkdir -p "${EVAL_OUT}"

cd "${REPO_DIR}/PLMinteract"

export TOKENIZERS_PARALLELISM=false

torchrun --standalone --nproc_per_node="${GPUS_PER_NODE}" predict_ddp.py \
  --seed "${SEED}" \
  --batch_size_val "${BATCH_SIZE_VAL}" \
  --epochs "${EPOCHS}" \
  --dev_filepath "${VAL_OUT}" \
  --test_filepath "${VAL_OUT}" \
  --output_filepath "${EVAL_OUT}" \
  --resume_from_checkpoint "${RUN_DIR}" \
  --model_name "${MODEL_NAME}" \
  --embedding_size "${EMBEDDING_SIZE}" \
  --max_length "${MAX_LENGTH}" \
  --offline_model_path "${OFFLINE_MODEL_DIR}"
