#!/usr/bin/env python3
"""Validate atlas manifests, embeddings, PPI endpoints, coordinates, and figures."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("./ecoli-phage/neibu/protein_atlas")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="esm2")
    parser.add_argument(
        "--embedding-npy",
        type=Path,
        default=ROOT / "embeddings/esm2_embeddings.npy",
    )
    parser.add_argument(
        "--embedding-ids",
        type=Path,
        default=ROOT / "embeddings/esm2_embedding_ids.txt",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    all_rows = read_csv(ROOT / "data/all_proteins.csv")
    unique_rows = read_csv(ROOT / "data/unique_sequences.csv")
    mapping_rows = read_csv(ROOT / "data/protein_to_exact_representative.csv")
    edge_rows = read_csv(
        ROOT / "analysis/ppi_same_strain_mutual_top10_edges.csv"
    )
    atlas_rows = read_csv(ROOT / f"analysis/atlas_nodes_{args.name}.csv")

    all_ids = [row["protein_id"] for row in all_rows]
    representative_ids = [row["representative_id"] for row in unique_rows]
    assert len(all_rows) == 7873, len(all_rows)
    assert len(set(all_ids)) == len(all_ids)
    assert len(unique_rows) == 5279, len(unique_rows)
    assert len(set(representative_ids)) == len(representative_ids)
    assert sum(int(row["member_count"]) for row in unique_rows) == len(all_rows)
    assert len(mapping_rows) == len(all_rows)
    assert {row["protein_id"] for row in mapping_rows} == set(all_ids)
    assert {
        row["exact_representative_id"] for row in mapping_rows
    } <= set(representative_ids)

    species_counts = Counter(row["species"] for row in all_rows)
    assert species_counts == {"BL21": 4261, "KP": 2559, "VP": 1053}
    unique_species_counts = Counter(
        row["species_membership"] for row in unique_rows
    )
    assert unique_species_counts == {"BL21": 4179, "KP": 606, "VP": 494}

    embedding_ids = [
        line.strip()
        for line in args.embedding_ids.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    embeddings = np.load(args.embedding_npy, mmap_mode="r")
    assert embedding_ids == representative_ids
    assert embeddings.shape[0] == len(unique_rows)
    assert embeddings.ndim == 2 and embeddings.shape[1] >= 2
    assert np.isfinite(embeddings).all()

    representative_set = set(representative_ids)
    seen_edges: set[tuple[str, str, str]] = set()
    for edge in edge_rows:
        left = edge["id_1"]
        right = edge["id_2"]
        assert left in representative_set and right in representative_set
        assert left < right
        key = (edge["species"], left, right)
        assert key not in seen_edges
        seen_edges.add(key)
        assert 0.0 <= float(edge["probability"]) <= 1.0
    assert len(edge_rows) == 10205

    assert len(atlas_rows) == len(unique_rows)
    assert [row["representative_id"] for row in atlas_rows] == representative_ids
    coordinates = np.asarray(
        [
            (float(row["umap_1"]), float(row["umap_2"]))
            for row in atlas_rows
        ],
        dtype=np.float64,
    )
    assert np.isfinite(coordinates).all()
    assert np.ptp(coordinates[:, 0]) > 0 and np.ptp(coordinates[:, 1]) > 0


    summary = {
        "status": "PASS",
        "atlas_name": args.name,
        "all_proteins": len(all_rows),
        "exact_unique_sequences": len(unique_rows),
        "species_counts": dict(species_counts),
        "exact_unique_species_counts": dict(unique_species_counts),
        "embedding_shape": list(embeddings.shape),
        "sparse_ppi_edges": len(edge_rows),
        "atlas_rows": len(atlas_rows),
    }
    output_path = ROOT / "analysis" / f"validation_{args.name}.json"
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
