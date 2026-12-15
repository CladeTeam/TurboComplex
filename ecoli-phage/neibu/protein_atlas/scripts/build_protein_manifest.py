#!/usr/bin/env python3
"""Build the unified BL21/KP/VP protein manifest used by the atlas pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import openpyxl


ECOLI_ROOT = Path("./ecoli-phage")
DEFAULT_OUTPUT_DIR = ECOLI_ROOT / "neibu/protein_atlas/data"

ANNOTATION_FIELDS = (
    "Description",
    "Preferred_name",
    "COG_category",
    "PFAMs",
    "eggNOG_OGs",
    "GOs",
    "KEGG_ko",
    "KEGG_Pathway",
    "defense",
    "defense_name",
    "if_defense",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text in {"", "-", "None", "nan"}:
        return ""
    return " ".join(text.split())


def iter_fasta(path: Path) -> Iterator[tuple[str, str, str]]:
    header: str | None = None
    sequence_parts: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header.split()[0], header, "".join(sequence_parts).rstrip("*")
                header = line[1:].strip()
                sequence_parts = []
            else:
                sequence_parts.append(line)
    if header is not None:
        yield header.split()[0], header, "".join(sequence_parts).rstrip("*")


def is_defense_flag(value: object) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)):
        return value == 1
    return clean_text(value) == "1"


def has_annotation(value: object) -> bool:
    return bool(clean_text(value))


def get_cell(row: tuple[object, ...], columns: dict[str, int], name: str) -> object:
    index = columns.get(name)
    if index is None or index >= len(row):
        return None
    return row[index]


def load_annotation_rows(path: Path) -> dict[str, dict[str, str]]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        # Most source files incorrectly declare their used range as A1.
        sheet.reset_dimensions()
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            return {}
        columns = {
            clean_text(value): index
            for index, value in enumerate(header)
            if clean_text(value)
        }
        if "Geneid" not in columns:
            raise ValueError(f"Missing Geneid column in {path}")

        annotations: dict[str, dict[str, str]] = {}
        for row in rows:
            gene_id = clean_text(get_cell(row, columns, "Geneid"))
            if not gene_id:
                continue
            values = {
                field: clean_text(get_cell(row, columns, field))
                for field in ANNOTATION_FIELDS
            }
            selected = (
                is_defense_flag(get_cell(row, columns, "if_defense"))
                or has_annotation(get_cell(row, columns, "defense"))
                or has_annotation(get_cell(row, columns, "defense_name"))
            )
            if selected:
                values["defense_selected"] = "1"
                annotations[gene_id] = values
        return annotations
    finally:
        workbook.close()


def base_record(
    protein_id: str,
    raw_id: str,
    species: str,
    organism: str,
    strain: str,
    scope: str,
    sequence: str,
) -> dict[str, str]:
    return {
        "protein_id": protein_id,
        "raw_id": raw_id,
        "species": species,
        "organism": organism,
        "strain": strain,
        "source_scope": scope,
        "sequence": sequence,
        "length": str(len(sequence)),
        "description": "",
        "preferred_name": "",
        "cog_category": "",
        "pfams": "",
        "eggnog_ogs": "",
        "gos": "",
        "kegg_ko": "",
        "kegg_pathway": "",
        "defense_annotation": "",
        "defense_selected": "0",
    }


def load_bl21_records() -> list[dict[str, str]]:
    reference_by_sequence: dict[str, str] = {}
    reference_path = ECOLI_ROOT / "article_2/BL21_protein.faa"
    for _, header, sequence in iter_fasta(reference_path):
        reference_by_sequence[sequence] = header

    records: list[dict[str, str]] = []
    source_path = ECOLI_ROOT / "article_2/WT_defense.faa"
    for raw_id, _, sequence in iter_fasta(source_path):
        record = base_record(
            protein_id=f"BL21|{raw_id}",
            raw_id=raw_id,
            species="BL21",
            organism="Escherichia coli",
            strain="BL21",
            scope="complete_proteome",
            sequence=sequence,
        )
        reference_header = reference_by_sequence.get(sequence, "")
        if reference_header:
            accession, _, description = reference_header.partition(" ")
            record["preferred_name"] = accession
            record["description"] = description
        records.append(record)
    return records


def load_defense_records(
    species: str,
    organism: str,
    fasta_dir: Path,
    annotation_dir: Path,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for annotation_path in sorted(annotation_dir.glob("*.xlsx")):
        strain = annotation_path.stem
        fasta_path = fasta_dir / f"{strain}.faa"
        if not fasta_path.is_file():
            raise FileNotFoundError(f"Missing FASTA for {annotation_path}: {fasta_path}")

        annotations = load_annotation_rows(annotation_path)
        found: set[str] = set()
        for raw_id, _, sequence in iter_fasta(fasta_path):
            annotation = annotations.get(raw_id)
            if annotation is None:
                continue
            record = base_record(
                protein_id=f"{species}|{strain}|{raw_id}",
                raw_id=raw_id,
                species=species,
                organism=organism,
                strain=strain,
                scope="defense_selected",
                sequence=sequence,
            )
            record.update(
                {
                    "description": annotation["Description"],
                    "preferred_name": annotation["Preferred_name"],
                    "cog_category": annotation["COG_category"],
                    "pfams": annotation["PFAMs"],
                    "eggnog_ogs": annotation["eggNOG_OGs"],
                    "gos": annotation["GOs"],
                    "kegg_ko": annotation["KEGG_ko"],
                    "kegg_pathway": annotation["KEGG_Pathway"],
                    "defense_annotation": (
                        annotation["defense"] or annotation["defense_name"]
                    ),
                    "defense_selected": "1",
                }
            )
            records.append(record)
            found.add(raw_id)

        missing = set(annotations) - found
        if missing:
            examples = ", ".join(sorted(missing)[:5])
            raise ValueError(
                f"{annotation_path.name}: {len(missing)} selected IDs absent from "
                f"{fasta_path.name}; examples: {examples}"
            )
    return records


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_fasta(path: Path, rows: list[dict[str, str]], id_field: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(f">{row[id_field]}\n")
            sequence = row["sequence"]
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")


def joined_unique(values: list[str], limit: int | None = None) -> str:
    unique = sorted({value for value in values if value})
    if limit is not None:
        unique = unique[:limit]
    return ";".join(unique)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_bl21_records()
    records.extend(
        load_defense_records(
            species="KP",
            organism="Klebsiella pneumoniae",
            fasta_dir=ECOLI_ROOT / "new_data/kp_all_seq",
            annotation_dir=ECOLI_ROOT / "new_data/kp-zhushi",
        )
    )
    records.extend(
        load_defense_records(
            species="VP",
            organism="Vibrio parahaemolyticus",
            fasta_dir=ECOLI_ROOT / "new_data/vp_all_seq",
            annotation_dir=ECOLI_ROOT / "new_data/vp-zhushi",
        )
    )

    expected = {"BL21": 4261, "KP": 2559, "VP": 1053}
    observed: dict[str, int] = defaultdict(int)
    for record in records:
        observed[record["species"]] += 1
    if dict(observed) != expected:
        raise ValueError(f"Protein count mismatch: observed={dict(observed)} expected={expected}")

    by_md5: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        digest = hashlib.md5(record["sequence"].encode("ascii")).hexdigest()
        record["sequence_md5"] = digest
        by_md5[digest].append(record)

    unique_rows: list[dict[str, str]] = []
    for digest, members in by_md5.items():
        representative = min(members, key=lambda row: row["protein_id"])
        representative_id = representative["protein_id"]
        for member in members:
            member["exact_representative_id"] = representative_id
        species = sorted({member["species"] for member in members})
        strains = sorted({f"{member['species']}:{member['strain']}" for member in members})
        unique_rows.append(
            {
                "representative_id": representative_id,
                "sequence_md5": digest,
                "sequence": representative["sequence"],
                "length": representative["length"],
                "member_count": str(len(members)),
                "species_count": str(len(species)),
                "strain_count": str(len(strains)),
                "species_membership": ";".join(species),
                "strain_membership": ";".join(strains),
                "member_ids": ";".join(sorted(member["protein_id"] for member in members)),
                "description": joined_unique(
                    [member["description"] for member in members], limit=10
                ),
                "preferred_name": joined_unique(
                    [member["preferred_name"] for member in members], limit=10
                ),
                "cog_category": joined_unique(
                    [member["cog_category"] for member in members]
                ),
                "pfams": joined_unique([member["pfams"] for member in members]),
                "defense_annotation": joined_unique(
                    [member["defense_annotation"] for member in members], limit=10
                ),
                "defense_selected": str(
                    int(any(member["defense_selected"] == "1" for member in members))
                ),
            }
        )
    unique_rows.sort(key=lambda row: row["representative_id"])

    protein_fields = list(records[0])
    write_csv(args.output_dir / "all_proteins.csv", records, protein_fields)
    write_fasta(args.output_dir / "all_proteins.faa", records, "protein_id")

    unique_fields = list(unique_rows[0])
    write_csv(args.output_dir / "unique_sequences.csv", unique_rows, unique_fields)
    write_fasta(
        args.output_dir / "unique_sequences.faa",
        unique_rows,
        "representative_id",
    )

    mapping_rows = [
        {
            "protein_id": record["protein_id"],
            "exact_representative_id": record["exact_representative_id"],
            "sequence_md5": record["sequence_md5"],
        }
        for record in records
    ]
    write_csv(
        args.output_dir / "protein_to_exact_representative.csv",
        mapping_rows,
        list(mapping_rows[0]),
    )

    summary = {
        "protein_count": len(records),
        "protein_count_by_species": dict(observed),
        "exact_unique_sequence_count": len(unique_rows),
        "collapsed_duplicate_records": len(records) - len(unique_rows),
        "mixed_species_exact_sequences": sum(
            int(row["species_count"]) > 1 for row in unique_rows
        ),
        "bl21_with_reference_annotation": sum(
            record["species"] == "BL21" and bool(record["description"])
            for record in records
        ),
        "files": {
            "all_proteins": str(args.output_dir / "all_proteins.csv"),
            "unique_sequences": str(args.output_dir / "unique_sequences.csv"),
            "mapping": str(args.output_dir / "protein_to_exact_representative.csv"),
        },
    }
    (args.output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
