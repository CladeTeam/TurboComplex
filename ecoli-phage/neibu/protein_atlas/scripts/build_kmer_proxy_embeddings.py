#!/usr/bin/env python3
"""Build sequence k-mer embeddings for end-to-end atlas pipeline validation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


ROOT = Path("./ecoli-phage/neibu/protein_atlas")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=ROOT / "data/unique_sequences.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "embeddings",
    )
    parser.add_argument("--components", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    protein_ids: list[str] = []
    sequences: list[str] = []
    with args.input_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            protein_ids.append(row["representative_id"])
            sequences.append(row["sequence"])
    if len(protein_ids) < 3:
        raise ValueError(f"Too few proteins in {args.input_csv}")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 3),
        lowercase=False,
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(sequences)
    n_components = min(args.components, matrix.shape[0] - 1, matrix.shape[1] - 1)
    if n_components < 2:
        raise ValueError(f"Too few k-mer features: matrix shape is {matrix.shape}")

    reducer = TruncatedSVD(
        n_components=n_components,
        n_iter=7,
        random_state=args.seed,
    )
    embeddings = reducer.fit_transform(matrix).astype(np.float32)
    embeddings = normalize(embeddings, norm="l2").astype(np.float32)

    embedding_path = args.output_dir / "kmer3_proxy_embeddings.npy"
    id_path = args.output_dir / "kmer3_proxy_embedding_ids.txt"
    np.save(embedding_path, embeddings)
    id_path.write_text("\n".join(protein_ids) + "\n", encoding="utf-8")

    summary = {
        "purpose": "pipeline validation only; not a substitute for ESM2",
        "input": str(args.input_csv),
        "protein_count": len(protein_ids),
        "tfidf_shape": list(matrix.shape),
        "embedding_shape": list(embeddings.shape),
        "explained_variance_ratio_sum": float(
            reducer.explained_variance_ratio_.sum()
        ),
        "embedding_file": str(embedding_path),
        "id_file": str(id_path),
    }
    summary_path = args.output_dir / "kmer3_proxy_embedding_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
