#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -euo pipefail

THREADS="${1:-16}"
EVALUE="${2:-1e-5}"
PREPARED_DIR="${3:-$TC_ROOT/IPMS/new_data/ppi_pairs/small_data/small_out/prob1_sankey_prep}"
DB_DIR="${4:-$TC_ROOT/.phrog-db}"
OUTPUT_DIR="${PREPARED_DIR}/phrog_outputs"

python3 $TC_ROOT/IPMS/functional_annotation/annotate_phage_phrog.py \
  --prepared-dir "${PREPARED_DIR}" \
  --db-dir "${DB_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --threads "${THREADS}" \
  --evalue "${EVALUE}"
