#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# conda activate colabfold


source $TC_ROOT/PPI-baseline/scripts/setup_baselines.sh
type conda
conda activate colabfold

# conda activate boltz_design

# SKIP_PREPARE=1 PYTHON_BIN=python3 ./run_boltz1_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 3 200 5


# conda activate protenix


# conda activate openfold3


# time colabfold_search \


# 2> human_runtime4.txt


# { time colabfold_search \


# 2> human_runtime10.txt


# { time colabfold_search \


# 2> micro_runtime.txt


####################################################################################################
# #✅️boltz2✅️   7条
# conda activate boltz_design

# SEARCH_MSA=0 NO_RECYCLING_EARLY_STOP=1 SEED=5 \
# SKIP_CONDA_INIT=1 \
# skip-existing \
# num-workers 8 \

# bash run_boltz2_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5

# #✅️boltz1✅️   11条
# SEARCH_MSA=0 \
# NO_RECYCLING_EARLY_STOP=1 \
# SEED=5 \
# SKIP_CONDA_INIT=1 \
# SKIP_EXISTING=1 \
# SKIP_PREPARE=1 \
# NUM_WORKERS=8 \

# bash run_boltz1_human_ppi_pipeline.sh "0,1,2,3,4,5,6,7" 10 200 5

# #✅️protenix-0.5✅️  0条
# conda activate boltz_design

# SEARCH_MSA=0 \
# NO_RECYCLING_EARLY_STOP=1 \
# SKIP_CONDA_INIT=1 \
# PROTENIX_MODEL_NAME=protenix_base_default_v0.5.0 \


# #✅️protenix-1.0✅️  0条
# PROTENIX_MODEL_NAME=protenix_base_default_v1.0.0 \


# #✅️chai✅️  24条
# conda activate openfold3


# SEARCH_MSA=0 NO_RECYCLING_EARLY_STOP=1 CONVERT_A3M_TO_PQT=0 \
# SKIP_CONDA_INIT=1 \
# SKIP_EXISTING=1 \
# bash run_chai1_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5 5

# SEARCH_MSA=0 \
# NO_RECYCLING_EARLY_STOP=1 \
# SEED=5 \
# SKIP_CONDA_INIT=1 \
# SKIP_PREPARE=1 \
# SKIP_EXISTING=1 \


# bash run_chai1_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5 5


# #✅️openfold3✅️  32条
# conda activate openfold3

# SEARCH_MSA=0 \
# SKIP_CONDA_INIT=1 \
# NO_RECYCLING_EARLY_STOP=1 \


# SEARCH_MSA=0 \
# NO_RECYCLING_EARLY_STOP=1 \
# SEED=5 \
# SKIP_CONDA_INIT=1 \
# SKIP_PREPARE=1 \
# SKIP_EXISTING=1 \
# BUILD_LOCAL_MSA_CACHE=1 \


# bash run_openfold3_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5 5


#AF3
conda activate alphafold3
build_data


# SEARCH_MSA=1 \
# MSA_BACKEND=jackhmmer \
# NO_RECYCLING_EARLY_STOP=1 \
# AF3_MODEL_SEED=5 \


SEARCH_MSA=1 \
SKIP_PREPARE=1 \
AF3_PHASE=msa \
MSA_CPU_JOBS=16 \
JACKHMMER_CPU=128 \
WORK_ROOT=$TC_ROOT/PPI-baseline/infer_script/human_af3_ppi \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
bash $TC_ROOT/PPI-baseline/infer_script/scripts/run_af3_human_ppi_pipeline.sh 0


SEARCH_MSA=1 \
SKIP_PREPARE=1 \
AF3_PHASE=msa \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
MSA_CPU_JOBS=16 \
JACKHMMER_CPU=128 \
bash run_small_msa_on_original_machine.sh 0


PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3 \
SEARCH_MSA=1 \
SKIP_PREPARE=1 \
AF3_PHASE=msa \
JACKHMMER_DB_ROOT=${AF3_DATABASES:-$PWD/data/public_databases} \
MSA_CPU_JOBS=30 \
JACKHMMER_CPU=128 \
bash run_big75_msa.sh 0


AF3_PHASE=predict \
SKIP_PREPARE=1 \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
AF3_MODEL_SEED=5 \
WORK_ROOT=$TC_ROOT/PPI-baseline/infer_script/human_af3_ppi \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
bash $TC_ROOT/PPI-baseline/infer_script/scripts/run_af3_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5


###################################
AF3_PHASE=predict \
SKIP_PREPARE=1 \
SEARCH_MSA=0 \
SKIP_CONDA_INIT=1 \
NO_RECYCLING_EARLY_STOP=1 \
AF3_MODEL_SEED=5 \
WORK_ROOT=$TC_ROOT/PPI-baseline/infer_script/human_af3_ppi_merged_20260513 \
PREDICTION_OUT_DIR=$TC_ROOT/PPI-baseline/infer_script/human_af3_ppi_merged_20260513/prediction_seed5_nostop \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
SKIP_EXISTING=1 \
bash $TC_ROOT/PPI-baseline/infer_script/scripts/run_af3_human_ppi_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5


RUN_ROOT=$TC_ROOT/PPI-baseline/infer_script/human_boltz1_ppi_rerun_incomplete_20260323
INPUT_DIR=$RUN_ROOT/input
SHARD_ROOT=$RUN_ROOT/_shards_8gpu
PYTHON_BIN=${HOME}/miniconda3/envs/boltz_design/bin/python
PREDICT_PY=${AF3SPEED_MAIN:-$TC_ROOT/external/Af3Speed/main}/predict.py
CACHE_DIR=$TC_ROOT/external/Af3Speed/model_weight/boltz
CKPT=$TC_ROOT/external/Af3Speed/model_weight/boltz/boltz1_conf.ckpt

mkdir -p "$SHARD_ROOT"
for i in 0 1 2 3 4 5 6 7; do
  mkdir -p "$SHARD_ROOT/gpu_$i"
done

python3 - <<'PY'
import os, shutil
input_dir = "$TC_ROOT/PPI-baseline/infer_script/human_boltz1_ppi_rerun_incomplete_20260323/input"
shard_root = "$TC_ROOT/PPI-baseline/infer_script/human_boltz1_ppi_rerun_incomplete_20260323/_shards_8gpu"
files = sorted([f for f in os.listdir(input_dir) if f.endswith(".yaml")])
for i, f in enumerate(files):
    src = os.path.join(input_dir, f)
    dst = os.path.join(shard_root, f"gpu_{i % 8}", f)
    if not os.path.exists(dst):
        os.symlink(src, dst)
for i in range(8):
    n = len(os.listdir(os.path.join(shard_root, f"gpu_{i}")))
    print(f"gpu_{i}: {n}")
PY

for gpu in 0 1 2 3 4 5 6 7; do
  nohup "$PYTHON_BIN" "$PREDICT_PY" \
    --model boltz \
    --input "$SHARD_ROOT/gpu_$gpu" \
    --output-dir "$RUN_ROOT/prediction/gpu_$gpu" \
    --boltz-model boltz1 \
    --recycling-steps 10 \
    --sampling-steps 200 \
    --diffusion-samples 5 \
    --seed 5 \
    --num-workers 8 \
    --use-msa-server False \
    --gpu "$gpu" \
    --cache "$CACHE_DIR" \
    --checkpoint "$CKPT" \
    --no-recycling-early-stop \
    > "$RUN_ROOT/prediction/gpu_$gpu.log" 2>&1 &
done


python3 $TC_ROOT/PPI-baseline/infer_script/scripts/evaluate_iptm_metrics_boltz2.py \
  --label-tsv $TC_ROOT/PPI-baseline/human_raw/positives_and_negatives.tsv \
  --pred-root $TC_ROOT/PPI-baseline/infer_script/human_boltz2_ppi/prediction \
  --output-json $TC_ROOT/PPI-baseline/infer_script/human_boltz2_ppi/boltz2_iptm_metrics.json \
  --output-pair-csv $TC_ROOT/PPI-baseline/infer_script/human_boltz2_ppi/boltz2_pair_scores.csv \
  --output-missing-csv $TC_ROOT/PPI-baseline/infer_script/human_boltz2_ppi/boltz2_missing_pairs.csv \
  --threshold 0.5


################################ micro ###################################
#boltz1    在boltz
conda activate boltz_design
cd $TC_ROOT/PPI-baseline/infer_script/scripts
MAX_RERUNS=1000 \
RERUN_ON_FAILURE=1 \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SEED=5 \
SKIP_PREPARE=1 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
PYTHON_BIN=${HOME}/miniconda3/envs/boltz_design/bin/python \
bash run_boltz1_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5,6,7" 10 200 5


GPUS="0,1,2,3,4,5,6,7" \
MAX_RERUNS=100 \
RERUN_ROOT=$TC_ROOT/PPI-baseline/infer_script/ecoliphage_boltz1_ppi/rerun_unfinished_2916_batch_20260419_125207 \
PYTHON_BIN=${HOME}/miniconda3/envs/boltz_design/bin/python \
PATH=${HOME}/miniconda3/envs/boltz_design/bin:$PATH \
STEP1_EXPECT_SAMPLES=2 \
R1_EXPECT_SAMPLES=2 \
R2_EXPECT_SAMPLES=1 \
bash $TC_ROOT/PPI-baseline/infer_script/ecoliphage_boltz1_ppi/rerun_unfinished_2916_boltz1.sh


#✅️boltz2✅️
conda activate boltz_design
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SEED=5 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
PYTHON_BIN=${HOME}/miniconda3/envs/boltz_design/bin/python \
bash run_boltz2_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5,6,7" 10 200 5


#✅️chai✅️
conda activate openfold3
cd $TC_ROOT/PPI-baseline/infer_script/scripts
MAX_RERUNS=1000 \
RERUN_ON_FAILURE=1 \
PYTHON_BIN=${HOME}/miniconda3/envs/openfold3/bin/python \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
SKIP_PREPARE=1 \
MSA_DIR=$TC_ROOT/PPI-baseline/infer_script/ecoliphage_chai1_ppi/msa_pqt_cache \
bash run_chai1_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5,6,7" 10 200 5 5


#✅️protenix  6卡，在protenix-r     ✅️0.5✅️    ✅️1.0✅️  (这次缺的多)
conda activate boltz_design
PYTHON_BIN=${HOME}/miniconda3/envs/boltz_design/bin/python \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
PROTENIX_MODEL_NAME=protenix_base_default_v1.0.0 \
bash run_protenix_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5" 10 200 5 5

# PROTENIX_MODEL_NAME=protenix_base_default_v1.0.0 \
# PROTENIX_MODEL_NAME=protenix_base_default_v0.5.0

PYTHON_BIN=${HOME}/miniconda3/envs/boltz_design/bin/python \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
SKIP_PREPARE=1 \
PROTENIX_MODEL_NAME=protenix_base_default_v0.5.0 \
bash run_protenix_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5,6,7" 10 200 5 5


#✅️openfold3✅️  还没check，可能要low mem重跑
conda activate openfold3
PYTHON_BIN=${HOME}/miniconda3/envs/openfold3/bin/python \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SEED=5 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
BUILD_LOCAL_MSA_CACHE=1 \
bash run_openfold3_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5" 10 200 5 5


PYTHON_BIN=${HOME}/miniconda3/envs/openfold3/bin/python \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
SEED=5 \
SKIP_CONDA_INIT=1 \
SKIP_EXISTING=1 \
SKIP_PREPARE=1 \
BUILD_LOCAL_MSA_CACHE=1 \
MSA_DIR=$TC_ROOT/PPI-baseline/infer_script/ecoliphage_openfold3_ppi/msa \
bash run_openfold3_ecoliphage_ppi_pipeline.sh "0,1,2,3,4,5,6,7" 10 200 5 5


#✅️AF3✅️
SEARCH_MSA=1 \
AF3_PHASE=msa \
MSA_CPU_JOBS=16 \
JACKHMMER_CPU=128 \
WORK_ROOT=$TC_ROOT/PPI-baseline/infer_script/ecoliphage_af3_ppi \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
bash $TC_ROOT/PPI-baseline/infer_script/scripts/run_af3_ecoli_phage_test_pipeline.sh 0 \
|& tee $TC_ROOT/PPI-baseline/infer_script/ecoli_phage_test_af3_ppi/msa_phase.log


AF3_PHASE=predict \
SKIP_PREPARE=1 \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
AF3_MODEL_SEED=5 \
SKIP_EXISTING=1 \
WORK_ROOT=$TC_ROOT/PPI-baseline/infer_script/ecoliphage_af3_ppi \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
bash $TC_ROOT/PPI-baseline/infer_script/scripts/run_af3_ecoli_phage_test_pipeline.sh 0,1,2,3,4,5,6,7 10 200 5 \
|& tee $TC_ROOT/PPI-baseline/infer_script/ecoliphage_af3_ppi/predict_phase.log


#✅️zhay
conda activate alphafold3
PHASE=predict \
SKIP_EXISTING=1 \
SEARCH_MSA=0 \
NO_RECYCLING_EARLY_STOP=1 \
AF3_MODEL_SEED=5 \
PYTHON_BIN=${HOME}/miniconda3/envs/alphafold3/bin/python \
bash $TC_ROOT/external/af3/run_af3_colabfold_ppi.sh 0,1,2 10 200 5 \
|& tee $TC_ROOT/external/af3/af3_colabfold_ppi/predict_phase.log
