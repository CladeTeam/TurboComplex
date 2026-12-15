#!/usr/bin/env python3
"""Build a fixed-coordinate protein atlas and sparse PPI overlay figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import textwrap
from collections import Counter, defaultdict
from pathlib import Path


import networkx as nx
import numpy as np
import umap
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


ROOT = Path("./ecoli-phage/neibu/protein_atlas")
SPECIES = ("BL21", "KP", "VP")
SPECIES_COLORS = {
    "BL21": "#1769AA",
    "KP": "#E07A1F",
    "VP": "#16866A",
}
CLUSTER_COLORS = [
    "#1769AA",
    "#E07A1F",
    "#16866A",
    "#BC3C64",
    "#7B5BB5",
    "#B69B18",
    "#397A8A",
    "#D5523C",
    "#568C3B",
    "#8B6E55",
    "#4B4B9E",
    "#A74E91",
]
LIGHT_GRAY = "#D4D8DA"
DARK_GRAY = "#555B60"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=ROOT / "data/unique_sequences.csv",
    )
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
    parser.add_argument(
        "--ppi-edges",
        type=Path,
        default=ROOT / "analysis/ppi_same_strain_mutual_top10_edges.csv",
    )
    parser.add_argument(
        "--ppi-metrics",
        type=Path,
        default=ROOT / "analysis/ppi_same_strain_mutual_top10_node_metrics.csv",
    )
    parser.add_argument("--analysis-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--name", default="esm2")
    parser.add_argument("--embedding-label", default="ESM2-650M")
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--umap-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, object]]:
    numeric_fields = {
        "length",
        "member_count",
        "species_count",
        "strain_count",
        "defense_selected",
    }
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = dict(raw)
            for field in numeric_fields:
                row[field] = int(raw[field] or 0)
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def read_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def align_embeddings(
    rows: list[dict[str, object]], embedding_path: Path, id_path: Path
) -> np.ndarray:
    embeddings = np.load(embedding_path, mmap_mode="r")
    embedding_ids = read_ids(id_path)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(embedding_ids):
        raise ValueError(
            f"Embedding shape {embeddings.shape} does not match "
            f"{len(embedding_ids)} IDs"
        )
    if len(set(embedding_ids)) != len(embedding_ids):
        raise ValueError("Embedding IDs are not unique")
    id_to_index = {protein_id: index for index, protein_id in enumerate(embedding_ids)}
    missing = [
        str(row["representative_id"])
        for row in rows
        if str(row["representative_id"]) not in id_to_index
    ]
    if missing:
        raise ValueError(f"{len(missing)} manifest IDs lack embeddings: {missing[:5]}")
    order = [id_to_index[str(row["representative_id"])] for row in rows]
    return np.asarray(embeddings[order], dtype=np.float32)


def read_metrics(path: Path) -> dict[tuple[str, str], dict[str, float]]:
    metrics: dict[tuple[str, str], dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            metrics[(row["species"], row["representative_id"])] = {
                "ppi_degree": float(row["ppi_degree"]),
                "ppi_weighted_degree": float(row["ppi_weighted_degree"]),
                "ppi_max_probability": float(row["ppi_max_probability"]),
            }
    return metrics


def read_edges(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "species": raw["species"],
                    "id_1": raw["id_1"],
                    "id_2": raw["id_2"],
                    "probability": float(raw["probability"]),
                    "supporting_original_edges": int(
                        raw["supporting_original_edges"]
                    ),
                }
            )
    return rows


def add_graph_communities(
    rows: list[dict[str, object]], edges: list[dict[str, object]], seed: int
) -> dict[str, dict[str, int]]:
    by_species: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        species = str(row["species_membership"])
        by_species[species].append(str(row["representative_id"]))

    communities: dict[str, dict[str, int]] = {}
    for species in SPECIES:
        graph = nx.Graph()
        graph.add_nodes_from(by_species[species])
        for edge in edges:
            if edge["species"] != species:
                continue
            graph.add_edge(
                str(edge["id_1"]),
                str(edge["id_2"]),
                probability=float(edge["probability"]),
            )
        groups = nx.community.louvain_communities(
            graph,
            weight="probability",
            resolution=1.0,
            seed=seed,
        )
        groups = sorted(groups, key=lambda group: (-len(group), min(group)))
        communities[species] = {
            protein_id: community
            for community, group in enumerate(groups)
            for protein_id in group
        }
    return communities


def display_label(row: dict[str, object]) -> str:
    for field in ("preferred_name", "defense_annotation", "description"):
        value = str(row.get(field, "")).strip()
        if not value:
            continue
        value = value.split(";")[0].split("[")[0].strip()
        if value:
            return value[:55]
    return str(row["representative_id"])


def point_sizes(rows: list[dict[str, object]]) -> np.ndarray:
    counts = np.asarray([int(row["member_count"]) for row in rows], dtype=float)
    return 4.0 + 2.2 * np.log2(np.maximum(counts, 1.0))


def family_name(row: dict[str, object]) -> str:
    label = display_label(row)
    lowered = label.lower()
    keywords = (
        ("crispr", "CRISPR/Cas"),
        ("cas", "CRISPR/Cas"),
        ("helicase", "Helicase"),
        ("nuclease", "Nuclease"),
        ("rnase", "RNase"),
        ("restriction", "Restriction"),
        ("methyl", "Methylase"),
        ("toxin", "Toxin-antitoxin"),
        ("antitoxin", "Toxin-antitoxin"),
        ("recombin", "Recombination"),
        ("transpos", "Transposition"),
        ("abortive", "Abortive infection"),
    )
    for keyword, family in keywords:
        if keyword in lowered:
            return family
    return label


def defense_annotation_mask(rows: list[dict[str, object]]) -> np.ndarray:
    keyword_pattern = (
        "crispr",
        "cas",
        "rnase",
        "nuclease",
        "helicase",
        "restriction",
        "methyl",
        "toxin",
        "antitoxin",
        "recombin",
        "transpos",
        "abortive",
    )
    mask: list[bool] = []
    for row in rows:
        text = " ".join(
            str(row.get(field, ""))
            for field in (
                "description",
                "preferred_name",
                "defense_annotation",
                "pfams",
            )
        ).lower()
        mask.append(any(keyword in text for keyword in keyword_pattern))
    return np.asarray(mask, dtype=bool)


def choose_zoom_bounds(
    rows: list[dict[str, object]], coordinates: np.ndarray
) -> tuple[tuple[float, float, float, float], np.ndarray]:
    annotated_mask = defense_annotation_mask(rows)
    annotated_indices = np.flatnonzero(annotated_mask)
    if len(annotated_indices) < 10:
        annotated_indices = np.arange(len(rows))
    local_size = min(80, len(annotated_indices))
    annotated_coordinates = coordinates[annotated_indices]
    neighbors = NearestNeighbors(n_neighbors=local_size).fit(annotated_coordinates)
    distances, indices = neighbors.kneighbors(annotated_coordinates)
    anchor = int(np.argmin(distances[:, -1]))
    local_annotated_indices = annotated_indices[indices[anchor]]
    selected = coordinates[local_annotated_indices]
    x_pad = max(float(np.ptp(selected[:, 0])) * 0.18, 0.35)
    y_pad = max(float(np.ptp(selected[:, 1])) * 0.18, 0.35)
    bounds = (
        float(selected[:, 0].min() - x_pad),
        float(selected[:, 0].max() + x_pad),
        float(selected[:, 1].min() - y_pad),
        float(selected[:, 1].max() + y_pad),
    )
    inside = (
        (coordinates[:, 0] >= bounds[0])
        & (coordinates[:, 0] <= bounds[1])
        & (coordinates[:, 1] >= bounds[2])
        & (coordinates[:, 1] <= bounds[3])
    )
    return bounds, inside


def write_nodes(
    path: Path,
    rows: list[dict[str, object]],
    coordinates: np.ndarray,
    cluster_labels: np.ndarray,
) -> None:
    fields = [
        "representative_id",
        "species",
        "length",
        "member_count",
        "strain_count",
        "umap_1",
        "umap_2",
        "embedding_cluster",
        "ppi_degree",
        "ppi_weighted_degree",
        "ppi_max_probability",
        "ppi_community",
        "defense_selected",
        "description",
        "preferred_name",
        "defense_annotation",
        "cog_category",
        "pfams",
        "member_ids",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "representative_id": row["representative_id"],
                    "species": row["species_membership"],
                    "length": row["length"],
                    "member_count": row["member_count"],
                    "strain_count": row["strain_count"],
                    "umap_1": f"{coordinates[index, 0]:.8g}",
                    "umap_2": f"{coordinates[index, 1]:.8g}",
                    "embedding_cluster": int(cluster_labels[index]),
                    "ppi_degree": int(row["ppi_degree"]),
                    "ppi_weighted_degree": f"{float(row['ppi_weighted_degree']):.8g}",
                    "ppi_max_probability": f"{float(row['ppi_max_probability']):.8g}",
                    "ppi_community": int(row["ppi_community"]),
                    "defense_selected": row["defense_selected"],
                    "description": row["description"],
                    "preferred_name": row["preferred_name"],
                    "defense_annotation": row["defense_annotation"],
                    "cog_category": row["cog_category"],
                    "pfams": row["pfams"],
                    "member_ids": row["member_ids"],
                }
            )


def main() -> None:
    args = parse_args()
    args.analysis_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(args.manifest_csv)
    embeddings = align_embeddings(rows, args.embedding_npy, args.embedding_ids)
    normalized = normalize(embeddings, norm="l2").astype(np.float32)
    pca_components = min(
        args.pca_components,
        normalized.shape[0] - 1,
        normalized.shape[1],
    )
    pca = PCA(
        n_components=pca_components,
        svd_solver="randomized",
        random_state=args.seed,
    )
    pca_coordinates = pca.fit_transform(normalized).astype(np.float32)
    np.save(args.analysis_dir / f"atlas_pca_{args.name}.npy", pca_coordinates)

    reducer = umap.UMAP(
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        n_components=2,
        metric="cosine",
        random_state=args.seed,
        low_memory=True,
        n_jobs=1,
        verbose=True,
    )
    coordinates = reducer.fit_transform(pca_coordinates).astype(np.float32)
    np.save(args.analysis_dir / f"atlas_umap_{args.name}.npy", coordinates)

    min_cluster_size = max(12, int(round(len(rows) * 0.004)))
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=5,
        cluster_selection_method="eom",
        n_jobs=-1,
    )
    cluster_labels = clusterer.fit_predict(pca_coordinates)

    edges = read_edges(args.ppi_edges)
    metrics = read_metrics(args.ppi_metrics)
    communities = add_graph_communities(rows, edges, args.seed)
    for row in rows:
        species = str(row["species_membership"])
        protein_id = str(row["representative_id"])
        metric = metrics.get(
            (species, protein_id),
            {
                "ppi_degree": 0.0,
                "ppi_weighted_degree": 0.0,
                "ppi_max_probability": 0.0,
            },
        )
        row.update(metric)
        row["ppi_community"] = communities[species][protein_id]

    node_path = args.analysis_dir / f"atlas_nodes_{args.name}.csv"
    write_nodes(node_path, rows, coordinates, cluster_labels)

    cluster_counts = Counter(int(value) for value in cluster_labels)
    summary = {
        "name": args.name,
        "embedding_label": args.embedding_label,
        "manifest": str(args.manifest_csv),
        "embedding_file": str(args.embedding_npy),
        "protein_count_exact_unique": len(rows),
        "embedding_shape": list(embeddings.shape),
        "pca_shape": list(pca_coordinates.shape),
        "pca_explained_variance_ratio_sum": float(
            pca.explained_variance_ratio_.sum()
        ),
        "umap": {
            "n_neighbors": args.umap_neighbors,
            "min_dist": args.umap_min_dist,
            "metric": "cosine on PCA coordinates",
            "seed": args.seed,
        },
        "hdbscan": {
            "min_cluster_size": min_cluster_size,
            "min_samples": 5,
            "cluster_count_excluding_noise": len(
                [cluster for cluster in cluster_counts if cluster >= 0]
            ),
            "noise_points": cluster_counts.get(-1, 0),
        },
        "ppi_sparse_edges": len(edges),
        "node_file": str(node_path),
    }
    summary_path = args.analysis_dir / f"atlas_summary_{args.name}.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
