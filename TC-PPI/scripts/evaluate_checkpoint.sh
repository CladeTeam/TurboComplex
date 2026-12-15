#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -euo pipefail

torchrun --standalone --nproc_per_node="${GPUS_PER_NODE:-8}" "$TC_ROOT/TC-PPI/evaluation/evaluate_checkpoint_distributed.py" \
  --pairs_csv "${PAIRS_CSV:-$TC_ROOT/IPMS/new_data/ppi_pairs/bl21_expression_phage_filtered_pairs/bl21_mean_ge_1000_phage_filtered_pairs.csv}" \
  --checkpoint "${CHECKPOINT:-$TC_ROOT/TC-PPI/checkpoints/saprot/best.pt}" \
  --esm_dir "${BACKBONE_PATH:-$TC_ROOT/TC-PPI/SaProt/SaProt_650M_AF2}" \
  --backbone_type saprot \
  --saprot_seq_mode aa_hash \
  --strict_load \
  --pooling cls \
  --cls_input_mode raw \
  --force_fp32_head \
  --embedding_size 1280 \
  --max_length 1650 \
  --batch_size 200 \
  --out_dir "${OUTPUT_DIR:-$TC_ROOT/IPMS/pairs}" \
  --progress_mode rank0 \
  --num_workers 64 --amp
