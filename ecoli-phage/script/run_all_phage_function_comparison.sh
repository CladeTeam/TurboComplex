#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -euo pipefail

THREADS="${1:-16}"
EVALUE="${2:-1e-5}"
FILTERED_ANNOTATED_CSV="${3:-$TC_ROOT/ecoli-phage/new_data/ppi_pairs/small_data/small_out/prob1_sankey_prep_fixed_bl21_this/phrog_outputs/unique_prob1_phage_targets_phrog_annotated.csv}"
DB_DIR="${4:-$TC_ROOT/.phrog-db}"
ALL_PHAGE_FAA="${5:-$TC_ROOT/ecoli-phage/new_data/phage_all_proteins.faa}"
OUTPUT_DIR="${6:-$TC_ROOT/ecoli-phage/new_data/all_phage_function_comparison}"

python3 $TC_ROOT/ecoli-phage/script/compare_filtered_vs_all_phage_functions.py \
  --filtered-annotated-csv "${FILTERED_ANNOTATED_CSV}" \
  --all-phage-faa "${ALL_PHAGE_FAA}" \
  --db-dir "${DB_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --threads "${THREADS}" \
  --evalue "${EVALUE}"
