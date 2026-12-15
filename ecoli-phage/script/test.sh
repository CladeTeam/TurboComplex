#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# 取前K行数据 + 1行表头
K=1000000
in=$TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/pred_sorted.csv
out=$TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/pred_topk.csv
{ head -n 1 "$in"; tail -n +2 "$in" | head -n "$K"; } > "$out"


python3 $TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/build_ccc_from_bbb.py \
  --bbb $TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/BBB_top.csv \
  --input $TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/pred_named_dedup_exact_sorted.csv \
  --output $TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/CCC_top.csv
