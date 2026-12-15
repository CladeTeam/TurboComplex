#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -euo pipefail


pip show torch
pip show transformers


export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-16}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE:-1}"


export PATH=$PATH:/usr/local/nvidia/bin
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64
export TOKENIZERS_PARALLELISM=true
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=0
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

REPO_DIR="$TC_ROOT/PLM-interact-main"
DATA_DIR="${REPO_DIR}/data"

FILTER_DIR="$TC_ROOT/baseline/trainval_filter_vs_human_micro_test_id070_multicov_zh_20260424/id070_cov80/results"

TRAIN_IN="${TRAIN_IN:-${FILTER_DIR}/protein_sequences_train_dedup_filtered_id070_cov50.csv}"
TRAIN_OUT="${TRAIN_OUT:-${FILTER_DIR}/protein_sequences_train_dedup_filtered_id070_cov80.query_text_label.csv}"
VAL_IN="${VAL_IN:-${FILTER_DIR}/protein_sequences_val_dedup_filtered_id070_cov50.csv}"
VAL_OUT="${VAL_OUT:-${FILTER_DIR}/protein_sequences_val_dedup_filtered_id070_cov80.query_text_label.csv}"

BACKBONE_TYPE="${BACKBONE_TYPE:-saprot}"          # esm2 / saprot
SAPROT_SEQ_MODE="${SAPROT_SEQ_MODE:-aa_hash}"     # aa_hash / raw
SAPROT_PROJECT_ROOT="${SAPROT_PROJECT_ROOT:-${REPO_DIR}/SaProt}"
SAPROT_USE_ORIGINAL_CODE="${SAPROT_USE_ORIGINAL_CODE:-true}"
SAPROT_ATTN_IMPL="${SAPROT_ATTN_IMPL:-sdpa}"      # sdpa / flash_attention_2 / empty
ENABLE_SDPA_PROBE="${ENABLE_SDPA_PROBE:-true}"
SDPA_PROBE_MAX_PRINT="${SDPA_PROBE_MAX_PRINT:-50}"
FORCE_SDPA="${FORCE_SDPA:-true}"

MODEL_NAME="${MODEL_NAME:-SaProt_650M_AF2}"       # required by train_mlm.py
BACKBONE_PATH="${BACKBONE_PATH:-$TC_ROOT/PLM-interact-main/SaProt/SaProt_650M_AF2}"                # if set, overrides offline_model_path + model_name
OFFLINE_MODEL_DIR="${OFFLINE_MODEL_DIR:-${REPO_DIR}/offline}"
OFFLINE_MODEL_DIR="${OFFLINE_MODEL_DIR%/}/"

EMBEDDING_SIZE="${EMBEDDING_SIZE:-1280}"
MAX_LENGTH="${MAX_LENGTH:-1650}"
EPOCHS="${EPOCHS:-32}"
BATCH_SIZE_TRAIN="${BATCH_SIZE_TRAIN:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
WARMUP_STEPS="${WARMUP_STEPS:-50000}"
LEARNING_RATE="${LEARNING_RATE:-5e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"
SCHEDULER="${SCHEDULER:-WarmupLinear}"

WEIGHT_LOSS_MLM="${WEIGHT_LOSS_MLM:-1}"
WEIGHT_LOSS_CLASS="${WEIGHT_LOSS_CLASS:-10}"
CLASS_POS_WEIGHT="${CLASS_POS_WEIGHT:-10.0}"
MLM_PROB="${MLM_PROB:-0.20}"
USE_AMP="${USE_AMP:-true}"

TRAIN_LOG_STEPS="${TRAIN_LOG_STEPS:-50}"
PROGRESS_LOG_STEPS="${PROGRESS_LOG_STEPS:-50}"
FORCE_DYNAMIC_PROGRESS="${FORCE_DYNAMIC_PROGRESS:-true}"
EVAL_STEPS="${EVAL_STEPS:-1000}"
VAL_MAX_BATCHES="${VAL_MAX_BATCHES:-5000}"
RANK0_ONLY_LOG="${RANK0_ONLY_LOG:-true}"
NUM_WORKERS="${NUM_WORKERS:-128}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
PIN_MEMORY="${PIN_MEMORY:-true}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-true}"

EARLY_STOP="${EARLY_STOP:-true}"
EARLY_STOP_METRIC="${EARLY_STOP_METRIC:-eval_pr_auc}"
EARLY_STOP_MODE="${EARLY_STOP_MODE:-auto}"
EARLY_STOP_UNIT="${EARLY_STOP_UNIT:-train_step}"
EARLY_STOP_PATIENCE_STEPS="${EARLY_STOP_PATIENCE_STEPS:-30000}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.001}"
EARLY_STOP_WARMUP_STEPS="${EARLY_STOP_WARMUP_STEPS:-50000}"
EARLY_STOP_SMOOTHING="${EARLY_STOP_SMOOTHING:-0.0}"
EARLY_STOP_CHECK_STEPS="${EARLY_STOP_CHECK_STEPS:-0}"
EARLY_STOP_SAVE_BEST="${EARLY_STOP_SAVE_BEST:-true}"

GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29500}"
RUN_ID="${RUN_ID:-${RJOB_NAME:-mlm_retrain}}"
MASTER_ADDR_WAIT_SECS="${MASTER_ADDR_WAIT_SECS:-600}"
PREP_WAIT_SECS="${PREP_WAIT_SECS:-600}"
SEED="${SEED:-2}"
DATA_TAG="${DATA_TAG:-id070_cov80_filtered}"
TASK_NAME="${TASK_NAME:-mlm_pretrain_id070_cov80}"

RESUME_CKPT="${RESUME_CKPT:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_DIR}/results/retrain_mlm_saprot_id070_cov80}"
OUTPUT_ROOT="${OUTPUT_ROOT%/}/"
MASTER_ADDR_FILE="${MASTER_ADDR_FILE:-${OUTPUT_ROOT}/.rdzv_${RUN_ID}.master_addr}"
PREP_DONE_FILE="${PREP_DONE_FILE:-${OUTPUT_ROOT}/.prep_${RUN_ID}.done}"
mkdir -p "${OUTPUT_ROOT}"

resolve_node_rank() {
  if [ -n "${NODE_RANK}" ]; then
    return
  fi

  host_rank=""
  if [[ "${HOSTNAME:-}" =~ -([0-9]+)$ ]]; then
    host_rank="${BASH_REMATCH[1]}"
  fi

  if [ -n "${host_rank}" ]; then
    NODE_RANK="${host_rank}"
  elif [ -n "${RJOB_TASK_INDEX:-}" ]; then
    NODE_RANK="${RJOB_TASK_INDEX}"
  else
    NODE_RANK=0
  fi
}

convert_to_qtl_csv() {
python3 - <<'PY' "$1" "$2"
import sys
from pathlib import Path
from tqdm import tqdm

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
if not src.exists():
    raise SystemExit(f"Missing input file: {src}")

with src.open("r", encoding="utf-8") as r:
    total = max(sum(1 for _ in r) - 1, 0)

with src.open("r", encoding="utf-8") as r, dst.open("w", encoding="utf-8") as w:
    header = r.readline()
    if not header:
        raise SystemExit(f"Empty file: {src}")
    w.write("query,text,label\n")
    for line in tqdm(r, total=total, desc=f"Preparing {dst.name}", unit="line"):
        w.write(line)
print(f"Wrote {dst}")
PY
}

if [ "${NNODES}" -gt 1 ]; then
  resolve_node_rank
  if [ "${NODE_RANK}" = "0" ]; then
    rm -f "${PREP_DONE_FILE}"
    convert_to_qtl_csv "${TRAIN_IN}" "${TRAIN_OUT}"
    if [ -n "${VAL_IN}" ] && [ -f "${VAL_IN}" ]; then
      convert_to_qtl_csv "${VAL_IN}" "${VAL_OUT}"
    fi
    touch "${PREP_DONE_FILE}"
  else
    waited=0
    while [ ! -f "${PREP_DONE_FILE}" ]; do
      sleep 1
      waited=$((waited + 1))
      if [ "${waited}" -ge "${PREP_WAIT_SECS}" ]; then
        echo "Timeout waiting for preprocessing file: ${PREP_DONE_FILE}" >&2
        exit 1
      fi
    done
  fi
else
  convert_to_qtl_csv "${TRAIN_IN}" "${TRAIN_OUT}"
  if [ -n "${VAL_IN}" ] && [ -f "${VAL_IN}" ]; then
    convert_to_qtl_csv "${VAL_IN}" "${VAL_OUT}"
  fi
fi

if [ -n "${BACKBONE_PATH}" ]; then
  if [ ! -d "${BACKBONE_PATH}" ]; then
    echo "Missing backbone path: ${BACKBONE_PATH}" >&2
    exit 1
  fi
  BACKBONE_ARGS=(--backbone_path "${BACKBONE_PATH}" --offline_model_path "" --model_name "${MODEL_NAME}")
else
  if [ ! -d "${OFFLINE_MODEL_DIR}${MODEL_NAME}" ]; then
    echo "Missing model dir: ${OFFLINE_MODEL_DIR}${MODEL_NAME}" >&2
    exit 1
  fi
  BACKBONE_ARGS=(--offline_model_path "${OFFLINE_MODEL_DIR}" --model_name "${MODEL_NAME}")
fi

EXTRA_ARGS=()
if [ -n "${RESUME_CKPT}" ]; then
  EXTRA_ARGS+=(--resume_from_checkpoint "${RESUME_CKPT}")
fi
if [ -n "${VAL_IN}" ] && [ -f "${VAL_IN}" ]; then
  EXTRA_ARGS+=(--val_filepath "${VAL_OUT}")
fi
if [ "${EARLY_STOP}" = "true" ]; then
  EXTRA_ARGS+=(--early_stop)
fi
if [ "${EARLY_STOP_SAVE_BEST}" = "false" ]; then
  EXTRA_ARGS+=(--no-early_stop_save_best)
fi
if [ "${RANK0_ONLY_LOG}" = "false" ]; then
  EXTRA_ARGS+=(--no-rank0_only_log)
fi
if [ "${USE_AMP}" = "false" ]; then
  EXTRA_ARGS+=(--no-use_amp)
fi
if [ "${FORCE_DYNAMIC_PROGRESS}" = "true" ]; then
  EXTRA_ARGS+=(--force_dynamic_progress)
fi
if [ "${SAPROT_USE_ORIGINAL_CODE}" = "false" ]; then
  EXTRA_ARGS+=(--no-saprot_use_original_code)
else
  EXTRA_ARGS+=(--saprot_use_original_code)
fi
if [ "${ENABLE_SDPA_PROBE}" = "false" ]; then
  EXTRA_ARGS+=(--no-enable_sdpa_probe)
else
  EXTRA_ARGS+=(--enable_sdpa_probe)
fi
if [ "${FORCE_SDPA}" = "false" ]; then
  EXTRA_ARGS+=(--no-force_sdpa)
else
  EXTRA_ARGS+=(--force_sdpa)
fi
EXTRA_ARGS+=(--saprot_project_root "${SAPROT_PROJECT_ROOT}" --sdpa_probe_max_print "${SDPA_PROBE_MAX_PRINT}")
if [ -n "${SAPROT_ATTN_IMPL}" ]; then
  EXTRA_ARGS+=(--saprot_attn_implementation "${SAPROT_ATTN_IMPL}")
fi
EXTRA_ARGS+=(--num_workers "${NUM_WORKERS}" --prefetch_factor "${PREFETCH_FACTOR}")
if [ "${PIN_MEMORY}" = "false" ]; then
  EXTRA_ARGS+=(--no-pin_memory)
fi
if [ "${PERSISTENT_WORKERS}" = "false" ]; then
  EXTRA_ARGS+=(--no-persistent_workers)
fi

cd "${REPO_DIR}/PLMinteract"

TORCHRUN_ARGS=()
if [ "${NNODES}" -gt 1 ]; then
  resolve_node_rank

  if [ -z "${MASTER_ADDR}" ]; then
    if [ "${NODE_RANK}" = "0" ]; then
      MASTER_ADDR="$(hostname -I | awk '{print $1}')"
      if [ -z "${MASTER_ADDR}" ]; then
        MASTER_ADDR="$(hostname)"
      fi
      echo "${MASTER_ADDR}" > "${MASTER_ADDR_FILE}"
    else
      waited=0
      while [ ! -s "${MASTER_ADDR_FILE}" ]; do
        sleep 1
        waited=$((waited + 1))
        if [ "${waited}" -ge "${MASTER_ADDR_WAIT_SECS}" ]; then
          echo "Timeout waiting for master addr file: ${MASTER_ADDR_FILE}" >&2
          exit 1
        fi
      done
      MASTER_ADDR="$(cat "${MASTER_ADDR_FILE}")"
    fi
  fi

  TORCHRUN_ARGS=(--nnodes "${NNODES}" --nproc_per_node "${GPUS_PER_NODE}" --node_rank "${NODE_RANK}" --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}")
else
  TORCHRUN_ARGS=(--standalone --nproc_per_node "${GPUS_PER_NODE}")
fi

echo "torchrun config: nnodes=${NNODES}, nproc_per_node=${GPUS_PER_NODE}, node_rank=${NODE_RANK:-0}, master_addr=${MASTER_ADDR:-standalone}, master_port=${MASTER_PORT}"


torchrun "${TORCHRUN_ARGS[@]}" train_mlm_saprot_backbone.py \
  --epochs "${EPOCHS}" \
  --seed "${SEED}" \
  --data "${DATA_TAG}" \
  --task_name "${TASK_NAME}" \
  --batch_size_train "${BATCH_SIZE_TRAIN}" \
  --train_filepath "${TRAIN_OUT}" \
  --embedding_size "${EMBEDDING_SIZE}" \
  --output_filepath "${OUTPUT_ROOT}" \
  --warmup_steps "${WARMUP_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --scheduler "${SCHEDULER}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --max_length "${MAX_LENGTH}" \
  --weight_loss_mlm "${WEIGHT_LOSS_MLM}" \
  --weight_loss_class "${WEIGHT_LOSS_CLASS}" \
  --class_pos_weight "${CLASS_POS_WEIGHT}" \
  --mlm_probability "${MLM_PROB}" \
  --train_log_steps "${TRAIN_LOG_STEPS}" \
  --progress_log_steps "${PROGRESS_LOG_STEPS}" \
  --eval_steps "${EVAL_STEPS}" \
  --val_max_batches "${VAL_MAX_BATCHES}" \
  --early_stop_metric "${EARLY_STOP_METRIC}" \
  --early_stop_mode "${EARLY_STOP_MODE}" \
  --early_stop_unit "${EARLY_STOP_UNIT}" \
  --early_stop_patience_steps "${EARLY_STOP_PATIENCE_STEPS}" \
  --early_stop_min_delta "${EARLY_STOP_MIN_DELTA}" \
  --early_stop_warmup_steps "${EARLY_STOP_WARMUP_STEPS}" \
  --early_stop_smoothing "${EARLY_STOP_SMOOTHING}" \
  --early_stop_check_steps "${EARLY_STOP_CHECK_STEPS}" \
  --backbone_type "${BACKBONE_TYPE}" \
  --saprot_seq_mode "${SAPROT_SEQ_MODE}" \
  "${BACKBONE_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"


# EPOCHS=20 \
