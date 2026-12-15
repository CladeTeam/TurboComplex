#!/usr/bin/env bash
TC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
set -euo pipefail

ROOT="$TC_ROOT/ecoli-phage/neibu/protein_atlas"
VENDOR="$ROOT/.python_packages"
REBUILD_PPI="${REBUILD_PPI:-0}"
mkdir -p "$ROOT/logs"

if [[ ! -f "$ROOT/embeddings/esm2_embeddings.npy" ]]; then
  echo "Missing $ROOT/embeddings/esm2_embeddings.npy" >&2
  echo "Run $ROOT/run_esm2_embeddings.sh in a CUDA environment first." >&2
  exit 1
fi

if [[ ! -d "$VENDOR/umap" || ! -d "$VENDOR/networkx" ]]; then
  python3 -m pip install \
    --target "$VENDOR" \
    --no-deps \
    -r "$ROOT/requirements-postprocess.txt"
fi
export PYTHONPATH="$VENDOR${PYTHONPATH:+:$PYTHONPATH}"

EDGE_FILE="$ROOT/analysis/ppi_same_strain_mutual_top10_edges.csv"
if [[ "$REBUILD_PPI" == "1" || ! -f "$EDGE_FILE" ]]; then
  python3 "$ROOT/scripts/build_sparse_ppi.py" --top-k 10 \
    2>&1 | tee "$ROOT/logs/sparse_ppi.log"
fi

python3 "$ROOT/scripts/build_atlas.py" \
  --embedding-npy "$ROOT/embeddings/esm2_embeddings.npy" \
  --embedding-ids "$ROOT/embeddings/esm2_embedding_ids.txt" \
  --name esm2 \
  --embedding-label "ESM2-650M" \
  2>&1 | tee "$ROOT/logs/atlas_esm2.log"

python3 "$ROOT/scripts/build_functional_annotations.py" \
  --name esm2 \
  --node-csv "$ROOT/analysis/atlas_nodes_esm2.csv" \
  2>&1 | tee "$ROOT/logs/functional_annotations_esm2.log"


python3 "$ROOT/scripts/validate_atlas.py" \
  --name esm2 \
  --embedding-npy "$ROOT/embeddings/esm2_embeddings.npy" \
  --embedding-ids "$ROOT/embeddings/esm2_embedding_ids.txt" \
  2>&1 | tee "$ROOT/logs/validation_esm2.log"
