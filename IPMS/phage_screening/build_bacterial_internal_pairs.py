#!/usr/bin/env python3
"""Build undirected internal protein-pair CSVs for BL21, KP, and VP."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterator

import openpyxl


ROOT = Path("./IPMS")
DEFAULT_BL21_FASTA = ROOT / "article_2/WT_defense.faa"
DEFAULT_KP_FASTA_DIR = ROOT / "new_data/kp_all_seq"
DEFAULT_KP_ANNOTATION_DIR = ROOT / "new_data/kp-zhushi"
DEFAULT_VP_FASTA_DIR = ROOT / "new_data/vp_all_seq"
DEFAULT_VP_ANNOTATION_DIR = ROOT / "new_data/vp-zhushi"
DEFAULT_OUTPUT_DIR = ROOT / "internal_pairs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bl21-fasta", type=Path, default=DEFAULT_BL21_FASTA)
    parser.add_argument("--kp-fasta-dir", type=Path, default=DEFAULT_KP_FASTA_DIR)
    parser.add_argument(
        "--kp-annotation-dir", type=Path, default=DEFAULT_KP_ANNOTATION_DIR
    )
    parser.add_argument("--vp-fasta-dir", type=Path, default=DEFAULT_VP_FASTA_DIR)
    parser.add_argument(
        "--vp-annotation-dir", type=Path, default=DEFAULT_VP_ANNOTATION_DIR
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    header: str | None = None
    sequence_parts: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header.split()[0], "".join(sequence_parts)
                header = line[1:].strip()
                sequence_parts = []
            else:
                sequence_parts.append(line)

    if header is not None:
        yield header.split()[0], "".join(sequence_parts)


def is_defense_flag(value: object) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip() == "1"


def has_defense_annotation(value: object) -> bool:
    return value is not None and str(value).strip() not in {"", "-"}


def get_cell(row: tuple[object, ...], index: int) -> object:
    return row[index] if index < len(row) else None


def load_defense_ids(path: Path) -> set[str]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        # Many source workbooks incorrectly declare their used range as A1.
        sheet.reset_dimensions()
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            return set()

        columns = {
            str(value).strip(): index
            for index, value in enumerate(header)
            if value is not None
        }
        if "Geneid" not in columns:
            raise ValueError(f"Missing Geneid column: {path}")
        if "if_defense" not in columns and "defense" not in columns:
            raise ValueError(f"Missing if_defense/defense columns: {path}")

        selected: set[str] = set()
        for row in rows:
            gene_id = get_cell(row, columns["Geneid"])
            if gene_id is None:
                continue
            flag = (
                get_cell(row, columns["if_defense"])
                if "if_defense" in columns
                else None
            )
            annotation = (
                get_cell(row, columns["defense"])
                if "defense" in columns
                else None
            )
            if is_defense_flag(flag) or has_defense_annotation(annotation):
                selected.add(str(gene_id).strip())
        return selected
    finally:
        workbook.close()


def load_bl21_records(path: Path) -> list[tuple[str, str]]:
    records = [(f"BL21|{record_id}", sequence) for record_id, sequence in iter_fasta(path)]
    validate_records(records, "BL21")
    return records


def load_defense_records(
    species: str, fasta_dir: Path, annotation_dir: Path
) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    annotation_files = sorted(annotation_dir.glob("*.xlsx"))
    if not annotation_files:
        raise ValueError(f"No annotation workbooks found: {annotation_dir}")

    for annotation_path in annotation_files:
        strain = annotation_path.stem
        fasta_path = fasta_dir / f"{strain}.faa"
        if not fasta_path.is_file():
            raise FileNotFoundError(f"Missing FASTA for {annotation_path.name}: {fasta_path}")

        defense_ids = load_defense_ids(annotation_path)
        found_ids: set[str] = set()
        for record_id, sequence in iter_fasta(fasta_path):
            if record_id in defense_ids:
                records.append((f"{species}|{strain}|{record_id}", sequence))
                found_ids.add(record_id)

        missing_ids = defense_ids - found_ids
        if missing_ids:
            examples = ", ".join(sorted(missing_ids)[:5])
            raise ValueError(
                f"{annotation_path.name}: {len(missing_ids)} defense IDs are absent "
                f"from {fasta_path.name}; examples: {examples}"
            )

    validate_records(records, species)
    return records


def validate_records(records: list[tuple[str, str]], dataset: str) -> None:
    ids = [record_id for record_id, _ in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate composite protein IDs found in {dataset}")
    if any(not sequence for _, sequence in records):
        raise ValueError(f"Empty protein sequence found in {dataset}")


def write_pairs(path: Path, records: list[tuple[str, str]]) -> int:
    expected_count = math.comb(len(records), 2)
    temporary_path = path.with_name(path.name + ".tmp")
    written = 0

    with temporary_path.open("w", encoding="utf-8", newline="", buffering=8 * 1024 * 1024) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id_1", "id_2", "seq_1", "seq_2"])
        for left_index, (left_id, left_sequence) in enumerate(records[:-1]):
            writer.writerows(
                (left_id, right_id, left_sequence, right_sequence)
                for right_id, right_sequence in records[left_index + 1 :]
            )
            written += len(records) - left_index - 1

    if written != expected_count:
        raise RuntimeError(f"Pair count mismatch for {path}: {written} != {expected_count}")
    temporary_path.replace(path)
    return written


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        (
            "BL21",
            load_bl21_records(args.bl21_fasta),
            args.output_dir / "bl21_4261_internal_pairs_undirected.csv",
            4261,
        ),
        (
            "KP defense",
            load_defense_records("KP", args.kp_fasta_dir, args.kp_annotation_dir),
            args.output_dir / "kp_defense_2559_internal_pairs_undirected.csv",
            2559,
        ),
        (
            "VP defense",
            load_defense_records("VP", args.vp_fasta_dir, args.vp_annotation_dir),
            args.output_dir / "vp_defense_1053_internal_pairs_undirected.csv",
            1053,
        ),
    ]

    for name, records, _, expected_proteins in datasets:
        if len(records) != expected_proteins:
            raise ValueError(
                f"{name} protein count mismatch: {len(records)} != {expected_proteins}"
            )

    for name, records, output_path, _ in datasets:
        pair_count = write_pairs(output_path, records)
        print(
            f"{name}: proteins={len(records)}, pairs={pair_count}, "
            f"output={output_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
