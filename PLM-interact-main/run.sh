#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH=$PATH:/usr/local/nvidia/bin
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64


# 5.3.0


pip show torch
pip show transformers


  # --esm_dir $TC_ROOT/PLM-interact-main/offline/esm2_t33_650M_UR50D \
torchrun --standalone --nproc_per_node=8 $TC_ROOT/PLM-interact-main/hh/infer_eval_checkpoint_ddp.py \
  --pairs_csv $TC_ROOT/ecoli-phage/new_data/ppi_pairs/bl21_expression_phage_filtered_pairs/bl21_mean_ge_1000_phage_filtered_pairs.csv \
  --checkpoint $TC_ROOT/PLM-interact-main/results/retrain_mlm_sdpa_saprot/mlm_pretrain_origin_custom_SaProt_650M_AF2-2026-03-20_03-41-52/best.pt \
  --esm_dir $TC_ROOT/PLM-interact-main/SaProt/SaProt_650M_AF2 \
  --backbone_type saprot \
  --saprot_seq_mode aa_hash \
  --strict_load \
  --pooling cls \
  --cls_input_mode raw \
  --force_fp32_head \
  --embedding_size 1280 \
  --max_length 1650 \
  --batch_size 200 \
  --out_dir $TC_ROOT/ecoli-phage/pairs \
  --progress_mode rank0 \
  --num_workers 64 --amp


# micro


# human


#   --esm_dir ./offline/esm2_t33_650M_UR50D \
#   --embedding_size 1280 \
#   --max_length 1650 \
#   --batch_size 80 \
#   --out_dir ./results/infer_micro_V11 \
#   --amp


#   --embedding_size 1280 \
#   --max_length 1650 \
#   --batch_size 200 \

#   --progress_mode rank0 \
#   --num_workers 100 \
#   --amp
