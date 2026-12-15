#!/usr/bin/env python3
"""Build nonredundant undirected BL21 internal protein-pair CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_INPUT_FASTA = Path(
    "./ecoli-phage/new_data/ppi_pairs/"
    "bl21_expression_phage_filtered_pairs/bl21_mean_ge_1000.faa"
)
DEFAULT_OUTPUT_CSV = Path(
    "./ecoli-phage/new_data/ppi_pairs/"
    "bl21_expression_phage_filtered_pairs/bl21_mean_ge_1000_internal_pairs_undirected.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fasta", type=Path, default=DEFAULT_INPUT_FASTA)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args()


def read_fasta(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    header: str | None = None
    seq_parts: list[str] = []

    def emit() -> None:
        if header is None:
            return
        records.append(
            {
                "id": header.split()[0],
                "seq": "".join(seq_parts),
            }
        )

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                emit()
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line)
    emit()
    return records


def main() -> None:
    args = parse_args()
    records = read_fasta(args.input_fasta)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    pair_count = 0
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id_1", "id_2", "seq_1", "seq_2"])
        for i, left in enumerate(records):
            for right in records[i + 1 :]:
                writer.writerow([left["id"], right["id"], left["seq"], right["seq"]])
                pair_count += 1

    summary = {
        "input_fasta": str(args.input_fasta),
        "output_csv": str(args.output_csv),
        "protein_count": len(records),
        "pairing_rule": "undirected combinations without self-pairs; only i<j is written",
        "pair_count": pair_count,
        "header": ["id_1", "id_2", "seq_1", "seq_2"],
    }
    summary_path = args.output_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
