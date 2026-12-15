#!/usr/bin/env python3
"""Merge ESM2 torchrun shards into manifest order and validate all IDs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path("./ecoli-phage/neibu/protein_atlas")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv", type=Path, default=ROOT / "data/unique_sequences.csv"
    )
    parser.add_argument("--shard-dir", type=Path, default=ROOT / "embeddings")
    parser.add_argument(
        "--output-npy", type=Path, default=ROOT / "embeddings/esm2_embeddings.npy"
    )
    parser.add_argument(
        "--output-ids", type=Path, default=ROOT / "embeddings/esm2_embedding_ids.txt"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.input_csv.open("r", encoding="utf-8", newline="") as handle:
        expected_ids = [
            row["representative_id"] for row in csv.DictReader(handle)
        ]
    shards = sorted(args.shard_dir.glob("esm2_embeddings_rank*.npz"))
    if not shards:
        raise FileNotFoundError(f"No embedding shards found in {args.shard_dir}")

    merged: np.ndarray | None = None
    seen = np.zeros(len(expected_ids), dtype=bool)
    shard_counts: dict[str, int] = {}
    for shard_path in shards:
        with np.load(shard_path, allow_pickle=False) as shard:
            indices = shard["global_index"]
            ids = shard["protein_id"].astype(str)
            embeddings = shard["embedding"]
        if len(indices) != len(ids) or len(ids) != len(embeddings):
            raise ValueError(f"Length mismatch in {shard_path}")
        if merged is None:
            merged = np.empty(
                (len(expected_ids), embeddings.shape[1]), dtype=np.float32
            )
        if embeddings.shape[1] != merged.shape[1]:
            raise ValueError(f"Embedding width mismatch in {shard_path}")
        for index, protein_id in zip(indices.tolist(), ids.tolist()):
            if index < 0 or index >= len(expected_ids):
                raise ValueError(f"Out-of-range index {index} in {shard_path}")
            if expected_ids[index] != protein_id:
                raise ValueError(
                    f"ID mismatch at {index}: {protein_id} != {expected_ids[index]}"
                )
            if seen[index]:
                raise ValueError(f"Duplicate embedding index {index}")
        merged[indices] = embeddings
        seen[indices] = True
        shard_counts[shard_path.name] = len(indices)

    if merged is None or not np.all(seen):
        missing = np.flatnonzero(~seen)
        raise ValueError(f"Missing {len(missing)} embeddings; examples={missing[:10]}")
    if not np.isfinite(merged).all():
        raise ValueError("Merged embeddings contain NaN or infinity")

    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, merged)
    args.output_ids.write_text("\n".join(expected_ids) + "\n", encoding="utf-8")
    summary = {
        "protein_count": len(expected_ids),
        "embedding_shape": list(merged.shape),
        "embedding_dtype": str(merged.dtype),
        "shards": shard_counts,
        "output_npy": str(args.output_npy),
        "output_ids": str(args.output_ids),
    }
    (args.output_npy.parent / "esm2_embedding_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
