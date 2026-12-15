#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <selected_prob1_phage_genomes.tsv> <pharokka_db_dir> <output_dir> [threads]"
  exit 1
fi

manifest="$1"
db_dir="$2"
out_dir="$3"
threads="${4:-8}"
pharokka_bin="${PHAROKKA_BIN:-}"

if [[ -z "${pharokka_bin}" ]]; then
  if command -v pharokka.py >/dev/null 2>&1; then
    pharokka_bin="pharokka.py"
  elif command -v pharokka >/dev/null 2>&1; then
    pharokka_bin="pharokka"
  else
    echo "Could not find pharokka.py or pharokka in PATH. Set PHAROKKA_BIN manually."
    exit 1
  fi
fi

mkdir -p "$out_dir"

tail -n +2 "$manifest" | while IFS=, read -r phage_name contig_path protein_path selected_count; do
  if [[ -z "${phage_name}" || -z "${contig_path}" ]]; then
    continue
  fi
  echo "[pharokka] ${phage_name}  selected_prob1_proteins=${selected_count}"
  "${pharokka_bin}" \
    -i "${contig_path}" \
    -o "${out_dir}/${phage_name}" \
    -d "${db_dir}" \
    -g prodigal-gv \
    -t "${threads}" \
    -f \
    --fast
done
