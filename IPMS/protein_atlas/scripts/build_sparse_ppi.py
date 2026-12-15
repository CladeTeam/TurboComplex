#!/usr/bin/env python3
"""Filter predicted PPIs to same-strain mutual top-k edges and collapse duplicates."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
from collections import defaultdict
from pathlib import Path


ECOLI_ROOT = Path("./IPMS")
ATLAS_ROOT = ECOLI_ROOT / "protein_atlas"
PREDICTIONS = {
    "BL21": ECOLI_ROOT / "internal_pairs/bl21_4261_internal_saprot_pred.csv",
    "KP": ECOLI_ROOT / "internal_pairs/kp_defense_2559_internal_saprot_pred.csv",
    "VP": ECOLI_ROOT / "internal_pairs/vp_defense_1053_internal_saprot_pred.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping-csv",
        type=Path,
        default=ATLAS_ROOT / "data/protein_to_exact_representative.csv",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=ATLAS_ROOT / "analysis")
    return parser.parse_args()


def strain_from_id(protein_id: str) -> str:
    parts = protein_id.split("|")
    if parts[0] == "BL21" and len(parts) == 2:
        return "BL21"
    if parts[0] in {"KP", "VP"} and len(parts) >= 3:
        return parts[1]
    raise ValueError(f"Unexpected protein ID: {protein_id}")


def update_heap(
    heap: list[tuple[float, str]], probability: float, partner: str, top_k: int
) -> None:
    candidate = (probability, partner)
    if len(heap) < top_k:
        heapq.heappush(heap, candidate)
    elif candidate > heap[0]:
        heapq.heapreplace(heap, candidate)


def load_mapping(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            row["protein_id"]: row["exact_representative_id"]
            for row in csv.DictReader(handle)
        }


def main() -> None:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protein_to_rep = load_mapping(args.mapping_csv)

    collapsed_edges: dict[tuple[str, str, str], dict[str, object]] = {}
    summaries: dict[str, dict[str, int]] = {}

    for species, prediction_path in PREDICTIONS.items():
        heaps: dict[str, list[tuple[float, str]]] = defaultdict(list)
        total_rows = same_strain_rows = cross_strain_rows = 0
        with prediction_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                total_rows += 1
                left = row["id_1"]
                right = row["id_2"]
                if species != "BL21" and strain_from_id(left) != strain_from_id(right):
                    cross_strain_rows += 1
                    continue
                same_strain_rows += 1
                probability = float(row["prob"])
                update_heap(heaps[left], probability, right, args.top_k)
                update_heap(heaps[right], probability, left, args.top_k)

        top_partners = {
            protein_id: {partner for _, partner in heap}
            for protein_id, heap in heaps.items()
        }
        mutual_original_edges = 0
        for left, heap in heaps.items():
            for probability, right in heap:
                if left >= right or left not in top_partners.get(right, set()):
                    continue
                mutual_original_edges += 1
                left_rep = protein_to_rep[left]
                right_rep = protein_to_rep[right]
                if left_rep == right_rep:
                    continue
                rep_left, rep_right = sorted((left_rep, right_rep))
                key = (species, rep_left, rep_right)
                existing = collapsed_edges.get(key)
                if existing is None:
                    collapsed_edges[key] = {
                        "species": species,
                        "id_1": rep_left,
                        "id_2": rep_right,
                        "probability": probability,
                        "supporting_original_edges": 1,
                    }
                else:
                    existing["probability"] = max(
                        float(existing["probability"]), probability
                    )
                    existing["supporting_original_edges"] = (
                        int(existing["supporting_original_edges"]) + 1
                    )

        summaries[species] = {
            "all_prediction_rows": total_rows,
            "same_strain_rows": same_strain_rows,
            "excluded_cross_strain_rows": cross_strain_rows,
            "proteins_with_same_strain_candidates": len(heaps),
            "mutual_top_k_original_edges": mutual_original_edges,
        }
        print(species, summaries[species], flush=True)

    edge_rows = sorted(
        collapsed_edges.values(),
        key=lambda row: (
            str(row["species"]),
            str(row["id_1"]),
            str(row["id_2"]),
        ),
    )
    edge_path = args.output_dir / f"ppi_same_strain_mutual_top{args.top_k}_edges.csv"
    with edge_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "species",
            "id_1",
            "id_2",
            "probability",
            "supporting_original_edges",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(edge_rows)

    metrics: dict[tuple[str, str], dict[str, object]] = {}
    for row in edge_rows:
        species = str(row["species"])
        probability = float(row["probability"])
        for protein_id in (str(row["id_1"]), str(row["id_2"])):
            key = (species, protein_id)
            metric = metrics.setdefault(
                key,
                {
                    "species": species,
                    "representative_id": protein_id,
                    "ppi_degree": 0,
                    "ppi_weighted_degree": 0.0,
                    "ppi_max_probability": 0.0,
                },
            )
            metric["ppi_degree"] = int(metric["ppi_degree"]) + 1
            metric["ppi_weighted_degree"] = (
                float(metric["ppi_weighted_degree"]) + probability
            )
            metric["ppi_max_probability"] = max(
                float(metric["ppi_max_probability"]), probability
            )

    metric_rows = sorted(metrics.values(), key=lambda row: str(row["representative_id"]))
    metric_path = args.output_dir / f"ppi_same_strain_mutual_top{args.top_k}_node_metrics.csv"
    with metric_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "species",
            "representative_id",
            "ppi_degree",
            "ppi_weighted_degree",
            "ppi_max_probability",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(metric_rows)

    summary = {
        "top_k": args.top_k,
        "filter": "BL21 all edges; KP/VP same-strain only; mutual top-k per protein",
        "species": summaries,
        "collapsed_exact_sequence_edges": len(edge_rows),
        "nodes_with_retained_edges": len(metric_rows),
        "edge_file": str(edge_path),
        "node_metric_file": str(metric_path),
    }
    (args.output_dir / "ppi_sparse_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
