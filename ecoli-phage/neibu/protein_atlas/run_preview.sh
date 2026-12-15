#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
set -euo pipefail

ROOT="$TC_ROOT/ecoli-phage/neibu/protein_atlas"
VENDOR="$ROOT/.python_packages"
mkdir -p "$ROOT/logs"

if [[ ! -d "$VENDOR/umap" || ! -d "$VENDOR/networkx" ]]; then
  python3 -m pip install \
    --target "$VENDOR" \
    --no-deps \
    -r "$ROOT/requirements-postprocess.txt"
fi
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$ROOT/embeddings/kmer3_proxy_embeddings.npy" ]]; then
  python3 "$ROOT/scripts/build_kmer_proxy_embeddings.py"
fi
if [[ ! -f "$ROOT/analysis/ppi_same_strain_mutual_top10_edges.csv" ]]; then
  python3 "$ROOT/scripts/build_sparse_ppi.py" --top-k 10
fi

python3 "$ROOT/scripts/build_atlas.py" \
  --embedding-npy "$ROOT/embeddings/kmer3_proxy_embeddings.npy" \
  --embedding-ids "$ROOT/embeddings/kmer3_proxy_embedding_ids.txt" \
  --name kmer_preview \
  --embedding-label "3-mer TF-IDF preview"

python3 "$ROOT/scripts/build_functional_annotations.py" \
  --name kmer_preview \
  --node-csv "$ROOT/analysis/atlas_nodes_kmer_preview.csv"


python3 "$ROOT/scripts/validate_atlas.py" \
  --name kmer_preview \
  --embedding-npy "$ROOT/embeddings/kmer3_proxy_embeddings.npy" \
  --embedding-ids "$ROOT/embeddings/kmer3_proxy_embedding_ids.txt"
