#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"


# mkdir -p human_chai1_ppi/timing_backup_20260325
# cp human_chai1_ppi/prediction/gpu_*/model/chai1_timing.csv human_chai1_ppi/timing_backup_20260325/

# for g in 0 1 2 3 4 5 6 7; do
#   f=human_chai1_ppi/prediction/gpu_${g}/model/recycling_and_timing.json
#   if [ -f "$f" ] && [ ! -s "$f" ]; then
#     printf '{}\n' > "$f"
#   fi
# done


# SEARCH_MSA=0 \
# NO_RECYCLING_EARLY_STOP=1 \
# SEED=5 \
# SKIP_CONDA_INIT=1 \
# SKIP_PREPARE=1 \
# SKIP_EXISTING=1 \


# bash run_chai1_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5 5

PYTHON_BIN="${PYTHON_BIN:-${HOME}/miniconda3/envs/openfold3/bin/python}"
ROOT="$TC_ROOT/PPI-baseline/infer_script/human_openfold3_ppi"
AUDIT="$TC_ROOT/openfold3_audit"
SCRIPTS="$TC_ROOT/PPI-baseline/infer_script/scripts"
PREDICT_SCRIPT="${AF3SPEED_MAIN:-$TC_ROOT/external/Af3Speed/main}/predict.py"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
RECYCLES="${RECYCLES:-10}"
SAMPLING_STEPS="${SAMPLING_STEPS:-200}"
DIFFUSION_SAMPLES="${DIFFUSION_SAMPLES:-5}"
SEED="${SEED:-5}"
# 对 OpenFold3 本地已配好的 msa cache，SEARCH_MSA=1 的含义是：
# 走 predict.py 的 Phase 1，把已有 cache 转成 input_msa/all_queries.json；
# 若缓存齐全，会跳过真实搜索，不会重新去 ColabFold 搜。
SEARCH_MSA="${SEARCH_MSA:-1}"
NO_RECYCLING_EARLY_STOP="${NO_RECYCLING_EARLY_STOP:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
THRESHOLD="${THRESHOLD:-0.05}"
MSA_DIR="${MSA_DIR:-$ROOT/msa}"
RUNNER_YAML="${RUNNER_YAML:-}"

INPUT_DIR="${INPUT_DIR:-$AUDIT/missing_result_json_input}"
STAGE1_OUT="${STAGE1_OUT:-$AUDIT/rerun_stage1_allqueries}"
STAGE2_INPUT_RAW="${STAGE2_INPUT_RAW:-$AUDIT/rerun_stage2_failed_input_raw}"
STAGE2_INPUT="${STAGE2_INPUT:-$AUDIT/rerun_stage2_failed_input_no_paired}"
STAGE2_OUT="${STAGE2_OUT:-$AUDIT/rerun_stage2_allqueries_no_paired}"
STAGE2_FAILED_LIST="${STAGE2_FAILED_LIST:-$AUDIT/rerun_stage1_failed_queries.txt}"


# Stage 1: 保持原参数，使用 all_queries 分片批量重跑
"$PYTHON_BIN" "$SCRIPTS/run_openfold3_ppi_multigpu.py" \
  --input-json-dir "$INPUT_DIR" \
  --output-root "$STAGE1_OUT" \
  --predict-script "$PREDICT_SCRIPT" \
  --gpus "$GPUS" \
  --python-bin "$PYTHON_BIN" \
  --recycling-steps "$RECYCLES" \
  --sampling-steps "$SAMPLING_STEPS" \
  --diffusion-samples "$DIFFUSION_SAMPLES" \
  --openfold3-seed "$SEED" \
  --msa-dir "$MSA_DIR" \
  --shared-msa-dir \
  --threshold "$THRESHOLD" \
  $( [ -n "$RUNNER_YAML" ] && printf -- '--runner-yaml %q ' "$RUNNER_YAML" ) \
  --retry-failed-attempts 1 \
  --retry-batch-size 1 \
  --retry-use-low-mem \
  --retry-num-workers 0 \
  --retry-recycling-steps "$RECYCLES" \
  --retry-sampling-steps "$SAMPLING_STEPS" \
  --retry-diffusion-samples "$DIFFUSION_SAMPLES" \
  $( [ "$SEARCH_MSA" = "1" ] && printf '%s ' --search-msa ) \
  $( [ "$NO_RECYCLING_EARLY_STOP" = "1" ] && printf '%s ' --no-recycling-early-stop ) \
  $( [ "$SKIP_EXISTING" = "1" ] && printf '%s ' --skip-existing ) || true

# 统计 Stage 1 仍未产出结果的 query
"$PYTHON_BIN" - "$INPUT_DIR" "$STAGE1_OUT" "$STAGE2_FAILED_LIST" <<'PYEOF'
import json
import sys
from pathlib import Path

input_dir = Path(sys.argv[1])
stage1_out = Path(sys.argv[2])
failed_list = Path(sys.argv[3])

def has_content(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(path.iterdir())
    except Exception:
        return True

def has_result(query_name: str) -> bool:
    for gpu_dir in sorted(stage1_out.glob("gpu_*")):
        model_root = gpu_dir / "model"
        direct = model_root / query_name
        nested = model_root / "all_queries" / query_name
        if has_content(direct) or has_content(nested):
            return True
    return False

failed = []
for fp in sorted(input_dir.glob("*.json")):
    if fp.name == "prepare_summary.json":
        continue
    with fp.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    queries = data.get("queries", {})
    if len(queries) != 1:
        continue
    query_name = next(iter(queries))
    if not has_result(query_name):
        failed.append(query_name)

failed_list.parent.mkdir(parents=True, exist_ok=True)
with failed_list.open("w", encoding="utf-8") as handle:
    for name in failed:
        handle.write(name + "\n")

print(f"stage1_failed_queries={len(failed)}")
PYEOF

# Stage 2: 仅对 Stage 1 仍失败的残留样本关闭 paired MSA 再跑
if [ -s "$STAGE2_FAILED_LIST" ]; then
if [[ -e "$STAGE2_INPUT_RAW" || -e "$STAGE2_INPUT" ]]; then
  echo "Choose fresh STAGE2_INPUT_RAW and STAGE2_INPUT directories." >&2
  exit 1
fi
mkdir -p "$STAGE2_INPUT_RAW"
"$PYTHON_BIN" - "$INPUT_DIR" "$STAGE2_FAILED_LIST" "$STAGE2_INPUT_RAW" <<'PYEOF'
import shutil
import sys
from pathlib import Path

src_dir = Path(sys.argv[1])
failed_list = Path(sys.argv[2])
dst_dir = Path(sys.argv[3])

failed = {line.strip() for line in failed_list.read_text(encoding="utf-8").splitlines() if line.strip()}
for name in sorted(failed):
    src = src_dir / f"{name}.json"
    if src.is_file():
        shutil.copy2(src, dst_dir / src.name)
print(f"stage2_input_files={len(list(dst_dir.glob('*.json')))}")
PYEOF

"$PYTHON_BIN" "$SCRIPTS/prepare_openfold3_no_paired_inputs.py" \
  --input-dir "$STAGE2_INPUT_RAW" \
  --output-dir "$STAGE2_INPUT"

"$PYTHON_BIN" "$SCRIPTS/run_openfold3_ppi_multigpu.py" \
  --input-json-dir "$STAGE2_INPUT" \
  --output-root "$STAGE2_OUT" \
  --predict-script "$PREDICT_SCRIPT" \
  --gpus "$GPUS" \
  --python-bin "$PYTHON_BIN" \
  --recycling-steps "$RECYCLES" \
  --sampling-steps "$SAMPLING_STEPS" \
  --diffusion-samples "$DIFFUSION_SAMPLES" \
  --openfold3-seed "$SEED" \
  --msa-dir "$MSA_DIR" \
  --shared-msa-dir \
  --threshold "$THRESHOLD" \
  $( [ -n "$RUNNER_YAML" ] && printf -- '--runner-yaml %q ' "$RUNNER_YAML" ) \
  --retry-failed-attempts 1 \
  --retry-batch-size 1 \
  --retry-use-low-mem \
  --retry-num-workers 0 \
  --retry-recycling-steps "$RECYCLES" \
  --retry-sampling-steps "$SAMPLING_STEPS" \
  --retry-diffusion-samples "$DIFFUSION_SAMPLES" \
  $( [ "$SEARCH_MSA" = "1" ] && printf '%s ' --search-msa ) \
  $( [ "$NO_RECYCLING_EARLY_STOP" = "1" ] && printf '%s ' --no-recycling-early-stop ) \
  $( [ "$SKIP_EXISTING" = "1" ] && printf '%s ' --skip-existing ) || true
else
  echo "Stage 1 produced results for all queued queries; Stage 2 skipped."
fi
