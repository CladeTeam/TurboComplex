#!/usr/bin/env python3
"""Prepare prob=1 defense-phage PPI inputs for phage annotation and Sankey plotting."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from openpyxl import load_workbook


COG_LABELS = {
    "A": "RNA processing and modification",
    "B": "Chromatin structure and dynamics",
    "C": "Energy production and conversion",
    "D": "Cell cycle control, cell division, chromosome partitioning",
    "E": "Amino acid transport and metabolism",
    "F": "Nucleotide transport and metabolism",
    "G": "Carbohydrate transport and metabolism",
    "H": "Coenzyme transport and metabolism",
    "I": "Lipid transport and metabolism",
    "J": "Translation, ribosomal structure and biogenesis",
    "K": "Transcription",
    "L": "Replication, recombination and repair",
    "M": "Cell wall/membrane/envelope biogenesis",
    "N": "Cell motility",
    "O": "Posttranslational modification, protein turnover, chaperones",
    "P": "Inorganic ion transport and metabolism",
    "Q": "Secondary metabolites biosynthesis, transport and catabolism",
    "R": "General function prediction only",
    "S": "Function unknown",
    "T": "Signal transduction mechanisms",
    "U": "Intracellular trafficking, secretion, and vesicular transport",
    "V": "Defense mechanisms",
    "W": "Extracellular structures",
    "X": "Mobilome: prophages, transposons",
    "Y": "Nuclear structure",
    "Z": "Cytoskeleton",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Filter prob=1 PPI pairs, pull bacterial COG annotations, and extract phage targets."
    )
    p.add_argument("--pred-csv", required=True, help="Input PPI CSV with source names")
    p.add_argument("--kp-annotation-dir", required=True, help="kp annotation XLSX directory")
    p.add_argument("--vp-annotation-dir", required=True, help="vp annotation XLSX directory")
    p.add_argument("--kp-phage-protein-dir", required=True, help="kp phage protein FASTA directory")
    p.add_argument("--vp-phage-protein-dir", required=True, help="vp phage protein FASTA directory")
    p.add_argument("--kp-phage-contig-dir", required=True, help="kp phage contig FASTA directory")
    p.add_argument("--vp-phage-contig-dir", required=True, help="vp phage contig FASTA directory")
    p.add_argument(
        "--extra-annotation-csv",
        action="append",
        default=[],
        help=(
            "Optional CSV with extra bacterial annotations to merge in. "
            "Expected columns include sample_name,id_1,COG_category,Description,Preferred_name,PFAMs,if_defense,defense"
        ),
    )
    p.add_argument("--output-dir", required=True, help="Output directory")
    p.add_argument(
        "--prob-value",
        default="1.000000",
        help="Exact prob value to retain from the prediction CSV",
    )
    return p.parse_args()


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "none":
        return ""
    return text


def split_names(text: str) -> List[str]:
    return [part for part in (normalize_text(x) for x in text.split(";")) if part]


def phage_id_candidates(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    candidates: List[str] = []
    for value in (text, text.split()[0], text.split("|")[-1]):
        value = normalize_text(value)
        if value and value not in candidates:
            candidates.append(value)
    return candidates


def iter_fasta(path: Path) -> Iterable[Tuple[List[str], str, str]]:
    header: Optional[str] = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    token = header.split()[0]
                    yield phage_id_candidates(token), token, "".join(seq_parts)
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        if header is not None:
            token = header.split()[0]
            yield phage_id_candidates(token), token, "".join(seq_parts)


def format_cog_label(raw: str) -> str:
    raw = normalize_text(raw)
    letters = [ch for ch in raw if ch.isalpha()]
    if not letters:
        return "Unannotated / no COG"
    return " / ".join(f"{ch}: {COG_LABELS.get(ch, ch)}" for ch in letters)


def join_unique(values: Iterable[str]) -> str:
    uniq = sorted({v for v in (normalize_text(x) for x in values) if v and v != "-"})
    return ";".join(uniq)


def build_file_index(paths: List[Path], suffix: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for directory in paths:
        for path in sorted(directory.glob(f"*{suffix}")):
            out[path.stem] = path
    return out


def load_annotation_subset(path: Path, needed_ids: Set[str]) -> Dict[str, Dict[str, str]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    ws.reset_dimensions()
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    if header is None:
        return {}

    col_idx = {normalize_text(name): i for i, name in enumerate(header) if name is not None}
    gene_col = col_idx.get("Geneid")
    if gene_col is None:
        raise ValueError(f"Geneid column not found in {path}")

    wanted = {
        "COG_category",
        "Description",
        "Preferred_name",
        "PFAMs",
        "if_defense",
        "defense",
    }
    out: Dict[str, Dict[str, str]] = {}
    for row in rows:
        gene_id = normalize_text(row[gene_col] if gene_col < len(row) else "")
        if not gene_id or gene_id not in needed_ids:
            continue
        record: Dict[str, str] = {"Geneid": gene_id}
        for key in wanted:
            idx = col_idx.get(key)
            record[key] = normalize_text(row[idx] if idx is not None and idx < len(row) else "")
        out[gene_id] = record
        if len(out) == len(needed_ids):
            break
    return out


def write_csv(path: Path, header: List[str], rows: Iterable[List[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def load_extra_annotation_csvs(paths: List[str]) -> Dict[Tuple[str, str], Dict[str, str]]:
    out: Dict[Tuple[str, str], Dict[str, str]] = {}
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                sample_name = normalize_text(row.get("sample_name", ""))
                gene_id = normalize_text(row.get("id_1", row.get("Geneid", "")))
                if not sample_name or not gene_id:
                    continue
                cog_category = normalize_text(row.get("COG_category", row.get("COG_category_raw", "")))
                out[(sample_name, gene_id)] = {
                    "Geneid": gene_id,
                    "COG_category": cog_category,
                    "Description": normalize_text(row.get("Description", "")),
                    "Preferred_name": normalize_text(row.get("Preferred_name", "")),
                    "PFAMs": normalize_text(row.get("PFAMs", "")),
                    "if_defense": normalize_text(row.get("if_defense", "")),
                    "defense": normalize_text(row.get("defense", "")),
                }
    return out


def main() -> int:
    args = parse_args()

    pred_csv = Path(args.pred_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filtered_pairs_csv = output_dir / "prob1_pairs.csv"
    unique_bacteria_csv = output_dir / "unique_prob1_bacteria_targets.csv"
    sample_bacteria_csv = output_dir / "sample_specific_bacteria_annotations.csv"
    unique_phage_csv = output_dir / "unique_prob1_phage_targets.csv"
    unique_phage_faa = output_dir / "unique_prob1_phage_targets.faa"
    selected_phage_manifest = output_dir / "selected_prob1_phage_genomes.tsv"
    summary_json = output_dir / "prepare_summary.json"

    ann_index = build_file_index(
        [Path(args.kp_annotation_dir), Path(args.vp_annotation_dir)],
        ".xlsx",
    )
    phage_protein_index = build_file_index(
        [Path(args.kp_phage_protein_dir), Path(args.vp_phage_protein_dir)],
        ".faa",
    )
    phage_contig_index = build_file_index(
        [Path(args.kp_phage_contig_dir), Path(args.vp_phage_contig_dir)],
        ".fasta",
    )
    extra_annotations = load_extra_annotation_csvs(args.extra_annotation_csv)

    relevant_bacteria: Dict[str, Set[str]] = defaultdict(set)
    relevant_phage: Dict[str, Set[str]] = defaultdict(set)
    unique_bacteria_keys: Dict[Tuple[str, str], None] = {}
    unique_phage_keys: Dict[Tuple[str, str], None] = {}

    prob1_pairs = 0
    with pred_csv.open("r", encoding="utf-8", newline="") as in_f, filtered_pairs_csv.open(
        "w", encoding="utf-8", newline=""
    ) as out_f:
        reader = csv.DictReader(in_f)
        writer = csv.writer(out_f)
        writer.writerow(["id_1", "id_2", "bacteria_names", "phage_names", "prob"])

        for row in reader:
            if row["prob"] != args.prob_value:
                continue

            id_1 = row["id_1"]
            id_2 = row["id_2"]
            bacteria_names = normalize_text(row["bacteria_names"])
            phage_names = normalize_text(row["phage_names"])

            writer.writerow([id_1, id_2, bacteria_names, phage_names, row["prob"]])
            prob1_pairs += 1

            unique_bacteria_keys[(id_1, bacteria_names)] = None
            unique_phage_keys[(id_2, phage_names)] = None

            for name in split_names(bacteria_names):
                relevant_bacteria[name].add(id_1)
            for name in split_names(phage_names):
                relevant_phage[name].add(id_2)

    sample_annotations: Dict[Tuple[str, str], Dict[str, str]] = {}
    missing_annotation_files: List[str] = []
    sample_rows: List[List[object]] = []
    for sample_name in sorted(relevant_bacteria):
        ann_path = ann_index.get(sample_name)
        if ann_path is None and not any(key[0] == sample_name for key in extra_annotations):
            missing_annotation_files.append(sample_name)
            continue
        subset = load_annotation_subset(ann_path, relevant_bacteria[sample_name]) if ann_path is not None else {}
        for gene_id in sorted(relevant_bacteria[sample_name]):
            record = subset.get(gene_id) or extra_annotations.get((sample_name, gene_id)) or {
                "Geneid": gene_id,
                "COG_category": "",
                "Description": "",
                "Preferred_name": "",
                "PFAMs": "",
                "if_defense": "",
                "defense": "",
            }
            sample_annotations[(sample_name, gene_id)] = record
            sample_rows.append(
                [
                    sample_name,
                    gene_id,
                    record["COG_category"],
                    format_cog_label(record["COG_category"]),
                    record["Description"],
                    record["Preferred_name"],
                    record["PFAMs"],
                    record["if_defense"],
                    record["defense"],
                ]
            )

    if not ann_index:
        raise RuntimeError(
            "No bacterial annotation XLSX files were indexed. "
            f"Please check --kp-annotation-dir={args.kp_annotation_dir} "
            f"and --vp-annotation-dir={args.vp_annotation_dir}"
        )

    if not sample_rows:
        raise RuntimeError(
            "No bacterial annotation rows were matched for the selected prob=1 targets. "
            "This usually means the annotation directories were not read correctly, "
            "or the sample names in the PPI table do not match the XLSX file stems."
        )

    write_csv(
        sample_bacteria_csv,
        [
            "sample_name",
            "id_1",
            "COG_category",
            "COG_label",
            "Description",
            "Preferred_name",
            "PFAMs",
            "if_defense",
            "defense",
        ],
        sample_rows,
    )

    unique_bacteria_rows: List[List[object]] = []
    for id_1, bacteria_names in sorted(unique_bacteria_keys):
        records = [
            sample_annotations.get((sample_name, id_1))
            for sample_name in split_names(bacteria_names)
            if (sample_name, id_1) in sample_annotations
        ]
        cog_raw = join_unique(record["COG_category"] for record in records if record)
        cog_labels = join_unique(format_cog_label(record["COG_category"]) for record in records if record)
        descriptions = join_unique(record["Description"] for record in records if record)
        preferred_names = join_unique(record["Preferred_name"] for record in records if record)
        pfams = join_unique(record["PFAMs"] for record in records if record)
        defense_hits = join_unique(record["defense"] for record in records if record)
        if_defense_values = join_unique(record["if_defense"] for record in records if record)
        unique_bacteria_rows.append(
            [
                id_1,
                bacteria_names,
                len(split_names(bacteria_names)),
                cog_raw,
                cog_labels or "Unannotated / no COG",
                descriptions,
                preferred_names,
                pfams,
                if_defense_values,
                defense_hits,
            ]
        )

    write_csv(
        unique_bacteria_csv,
        [
            "id_1",
            "bacteria_names",
            "matched_sample_count",
            "COG_category_raw",
            "COG_label",
            "Description",
            "Preferred_name",
            "PFAMs",
            "if_defense",
            "defense",
        ],
        unique_bacteria_rows,
    )

    phage_records: Dict[Tuple[str, str], Dict[str, object]] = {}
    missing_phage_protein_files: List[str] = []
    missing_phage_contig_files: List[str] = []
    for phage_name in sorted(relevant_phage):
        protein_path = phage_protein_index.get(phage_name)
        if protein_path is None:
            missing_phage_protein_files.append(phage_name)
            continue
        needed_ids = relevant_phage[phage_name]
        for candidate_ids, header_token, seq in iter_fasta(protein_path):
            matched_id: Optional[str] = None
            for candidate_id in candidate_ids:
                if candidate_id in needed_ids:
                    matched_id = candidate_id
                    break
            if matched_id is None:
                continue
            phage_records[(phage_name, matched_id)] = {
                "header_token": header_token,
                "sequence": seq,
                "length": len(seq),
                "protein_path": str(protein_path),
                "contig_path": str(phage_contig_index.get(phage_name, "")),
            }

    phage_manifest_rows: List[List[object]] = []
    for phage_name in sorted(relevant_phage):
        contig_path = phage_contig_index.get(phage_name)
        if contig_path is None:
            missing_phage_contig_files.append(phage_name)
        phage_manifest_rows.append(
            [
                phage_name,
                str(contig_path or ""),
                str(phage_protein_index.get(phage_name, "") or ""),
                len(relevant_phage[phage_name]),
            ]
        )

    write_csv(
        selected_phage_manifest,
        ["phage_name", "contig_path", "protein_path", "selected_prob1_protein_count"],
        phage_manifest_rows,
    )

    unique_phage_rows: List[List[object]] = []
    with unique_phage_faa.open("w", encoding="utf-8") as faa_handle:
        for id_2, phage_names in sorted(unique_phage_keys):
            records = [
                phage_records.get((phage_name, id_2))
                for phage_name in split_names(phage_names)
                if (phage_name, id_2) in phage_records
            ]
            matched = [record for record in records if record]
            seqs = {record["sequence"] for record in matched}
            sequence = next(iter(seqs)) if seqs else ""
            headers = join_unique(record["header_token"] for record in matched)
            protein_paths = join_unique(record["protein_path"] for record in matched)
            contig_paths = join_unique(record["contig_path"] for record in matched)
            length = len(sequence) if sequence else 0
            unique_phage_rows.append(
                [
                    id_2,
                    phage_names,
                    len(split_names(phage_names)),
                    len(matched),
                    length,
                    headers,
                    protein_paths,
                    contig_paths,
                    sequence,
                ]
            )
            if sequence:
                faa_handle.write(f">{phage_names}|{id_2}\n")
                for start in range(0, len(sequence), 80):
                    faa_handle.write(sequence[start : start + 80] + "\n")

    write_csv(
        unique_phage_csv,
        [
            "id_2",
            "phage_names",
            "source_phage_count",
            "matched_phage_count",
            "sequence_length",
            "header_tokens",
            "protein_paths",
            "contig_paths",
            "sequence",
        ],
        unique_phage_rows,
    )

    missing_phage_records = []
    for id_2, phage_names in sorted(unique_phage_keys):
        for phage_name in split_names(phage_names):
            if (phage_name, id_2) not in phage_records:
                missing_phage_records.append(f"{phage_name}|{id_2}")

    summary = {
        "input_pred_csv": str(pred_csv),
        "output_dir": str(output_dir),
        "kp_annotation_dir": str(args.kp_annotation_dir),
        "vp_annotation_dir": str(args.vp_annotation_dir),
        "extra_annotation_csvs": args.extra_annotation_csv,
        "indexed_annotation_file_count": len(ann_index),
        "prob_value": args.prob_value,
        "prob1_pair_count": prob1_pairs,
        "unique_bacteria_key_count": len(unique_bacteria_keys),
        "unique_phage_key_count": len(unique_phage_keys),
        "selected_bacteria_sample_count": len(relevant_bacteria),
        "selected_phage_name_count": len(relevant_phage),
        "sample_specific_annotation_row_count": len(sample_rows),
        "missing_annotation_files": missing_annotation_files,
        "missing_phage_protein_files": missing_phage_protein_files,
        "missing_phage_contig_files": missing_phage_contig_files,
        "missing_phage_record_count": len(missing_phage_records),
        "missing_phage_record_examples": missing_phage_records[:20],
        "outputs": {
            "prob1_pairs_csv": str(filtered_pairs_csv),
            "sample_specific_bacteria_annotations_csv": str(sample_bacteria_csv),
            "unique_prob1_bacteria_targets_csv": str(unique_bacteria_csv),
            "unique_prob1_phage_targets_csv": str(unique_phage_csv),
            "unique_prob1_phage_targets_faa": str(unique_phage_faa),
            "selected_prob1_phage_genomes_tsv": str(selected_phage_manifest),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
