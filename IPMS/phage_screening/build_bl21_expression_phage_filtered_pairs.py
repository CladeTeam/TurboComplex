#!/usr/bin/env python3
"""Build BL21-vs-phage protein pairs after expression and phage QC filters."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook


PROJECT_DIR = Path("./IPMS")
BL21_FASTA = PROJECT_DIR / "article_2/WT_defense.faa"
EXPRESSION_XLSX = PROJECT_DIR / "mass_spectrometry/WT_expression.xlsx"
KP_PHAGE_FASTA_DIR = PROJECT_DIR / "new_data/kp_phage_protein"
VP_PHAGE_FASTA_DIR = PROJECT_DIR / "new_data/vp_phage_protein"
KP_PHAGE_ANNOTATION_DIR = PROJECT_DIR / "new_data/kp_phage_zhushi"
VP_PHAGE_ANNOTATION_DIR = PROJECT_DIR / "new_data/vp_phage_zhushi"
OUTPUT_DIR = PROJECT_DIR / "new_data/ppi_pairs/bl21_expression_phage_filtered_pairs"

DEFAULT_CUTOFFS = [0, 1, 5, 10, 50, 100, 500, 1000, 2500]
DEFAULT_PRIMARY_CUTOFF = 1000.0

HYDROPHOBIC_AA = set("AILMFWVY")
KD_SCALE = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}

# Inclusion and exclusion terms are derived from the local B2H selection rationale.
# Web-only DeepTMHMM/TMHMM/Phobius/SignalP checks are intentionally not run here.
PHAGE_INCLUDE_TERMS = [
    "anti-restriction",
    "crispr",
    "super_infection",
    "sir2",
    "methylase",
    "methyltransferase",
    "dna_methylase",
    "n6_mtase",
    "dam",
    "transferase",
    "dna-associated",
    "integration",
    "integrase",
    "recombination",
    "annealing",
    "transcriptional_regulator",
    "transcriptional_repressor",
    "transcriptional_activator",
    "rna-associated",
    "rna_pol_inhib",
    "antitermination",
    "antiterm",
    "helicase",
    "primase",
    "polymerase",
    "ligase",
    "replication_initiation",
    "nucleotide_metabolism",
]

PHAGE_EXCLUDE_TERMS = [
    "tail",
    "capsid",
    "portal",
    "terminase",
    "baseplate",
    "adsorption",
    "ejection",
    "connector",
    "head-tail",
    "head_tail",
    "packaging_assembly",
    "major_tail",
    "minor_tail",
    "tail_appendage",
    "tail_sheath",
    "virion structural",
    "viral_capsid",
    "tube",
    "lysis",
    "holin",
    "spanin",
    "endolysin",
    "lysozyme",
    "peptidoglycan",
    "transglycosylase",
    "amidase",
    "cell_wall_depolymerase",
    "membrane",
    "transmembrane",
    "signal peptide",
    "signal_peptide",
    "lipoprotein",
    "secretion",
    "secreted",
    "nuclease",
    "endonuclease",
    "exonuclease",
    "dnase",
    "rnase",
    "hnh",
    "toxin",
]


@dataclass
class FastaRecord:
    source_name: str
    raw_id: str
    core_id: str
    named_id: str
    sequence: str
    full_header: str


@dataclass
class SequenceQc:
    length: int
    starts_with_m: bool
    internal_stop: bool
    terminal_stop: bool
    x_count: int
    hydrophobic_fraction: float
    max_hydrophobic_run: int
    max_kd19: float
    nterm_max_hydrophobic_run_30aa: int
    tm_like_warning: bool
    signal_peptide_like_warning: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bl21-fasta", type=Path, default=BL21_FASTA)
    parser.add_argument("--expression-xlsx", type=Path, default=EXPRESSION_XLSX)
    parser.add_argument("--kp-phage-fasta-dir", type=Path, default=KP_PHAGE_FASTA_DIR)
    parser.add_argument("--vp-phage-fasta-dir", type=Path, default=VP_PHAGE_FASTA_DIR)
    parser.add_argument("--kp-phage-annotation-dir", type=Path, default=KP_PHAGE_ANNOTATION_DIR)
    parser.add_argument("--vp-phage-annotation-dir", type=Path, default=VP_PHAGE_ANNOTATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--expression-cutoff", type=float, default=DEFAULT_PRIMARY_CUTOFF)
    parser.add_argument(
        "--cutoffs",
        type=float,
        nargs="+",
        default=DEFAULT_CUTOFFS,
        help="Expression mean cutoffs to summarize.",
    )
    parser.add_argument(
        "--skip-pair-csv",
        action="store_true",
        help="Write only QC/summary outputs, not the all-vs-all pair CSV.",
    )
    return parser.parse_args()


def normalize(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "na", "none", "-"}:
        return ""
    return text


def iter_fasta(path: Path, source_name: str | None = None) -> Iterable[FastaRecord]:
    header: str | None = None
    seq_parts: list[str] = []
    source = source_name or path.stem

    def emit() -> FastaRecord | None:
        if header is None:
            return None
        raw_id = header.split()[0]
        core_id = raw_id.split("|")[-1]
        return FastaRecord(
            source_name=source,
            raw_id=raw_id,
            core_id=core_id,
            named_id=f"{source}|{core_id}",
            sequence="".join(seq_parts),
            full_header=header,
        )

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                record = emit()
                if record is not None:
                    yield record
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line)

    record = emit()
    if record is not None:
        yield record


def read_fasta_dir(directory: Path) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    for path in sorted(directory.glob("*.faa")):
        records.extend(iter_fasta(path, source_name=path.stem))
    return records


def clean_for_qc(sequence: str) -> str:
    return sequence[:-1] if sequence.endswith("*") else sequence


def sequence_qc(sequence: str) -> SequenceQc:
    clean = clean_for_qc(sequence)
    length = len(clean)
    max_run = 0
    current = 0
    hydrophobic_count = 0
    for aa in clean:
        if aa in HYDROPHOBIC_AA:
            hydrophobic_count += 1
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0

    max_kd19 = 0.0
    if length >= 19:
        for start in range(length - 18):
            window = clean[start : start + 19]
            value = sum(KD_SCALE.get(aa, 0.0) for aa in window) / 19.0
            max_kd19 = max(max_kd19, value)

    nterm_run = 0
    current = 0
    for aa in clean[:30]:
        if aa in HYDROPHOBIC_AA:
            current += 1
            nterm_run = max(nterm_run, current)
        else:
            current = 0

    tm_like = max_run >= 18 or max_kd19 >= 1.6
    signal_like = nterm_run >= 8
    return SequenceQc(
        length=length,
        starts_with_m=clean.startswith("M"),
        internal_stop="*" in clean,
        terminal_stop=sequence.endswith("*"),
        x_count=clean.upper().count("X"),
        hydrophobic_fraction=round(hydrophobic_count / length, 4) if length else 0.0,
        max_hydrophobic_run=max_run,
        max_kd19=round(max_kd19, 3),
        nterm_max_hydrophobic_run_30aa=nterm_run,
        tm_like_warning=tm_like,
        signal_peptide_like_warning=signal_like,
    )


def load_expression_means(path: Path) -> tuple[dict[str, dict[str, object]], list[str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook.active
    header = [cell.value for cell in next(worksheet.iter_rows(min_row=1, max_row=1))]
    sample_columns = [str(name) for name in header[1:]]
    expression: dict[str, dict[str, object]] = {}
    for row in worksheet.iter_rows(min_row=2, values_only=True):
        gene_id = str(row[0])
        values = [float(value or 0) for value in row[1:]]
        expression[gene_id] = {
            "expression_mean": sum(values) / len(values) if values else 0.0,
            "expression_max": max(values) if values else 0.0,
            "expression_present_columns": sum(1 for value in values if value > 0),
            "expression_values": values,
        }
    return expression, sample_columns


def bl21_expression_id(record_id: str, expression: dict[str, dict[str, object]]) -> str | None:
    if record_id in expression:
        return record_id
    if record_id.startswith("defense_"):
        candidate = record_id[len("defense_") :]
        if candidate in expression:
            return candidate
    return None


def load_annotations(annotation_dirs: Iterable[Path]) -> dict[tuple[str, str], dict[str, str]]:
    annotations: dict[tuple[str, str], dict[str, str]] = {}
    for directory in annotation_dirs:
        for path in sorted(directory.glob("*.anno.txt")):
            phage_name = path.name[: -len(".anno.txt")]
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if not reader.fieldnames or "Geneid" not in reader.fieldnames:
                    raise ValueError(f"Unexpected annotation format: {path}")
                for row in reader:
                    gene_id = normalize(row.get("Geneid"))
                    if not gene_id:
                        continue
                    core_id = gene_id.split("|")[-1]
                    annotations[(phage_name, core_id)] = dict(row)
    return annotations


def annotation_text(row: dict[str, str]) -> str:
    fields = ["empathi", "Description", "PFAMs", "Preferred_name"]
    return "|".join(normalize(row.get(field, "")) for field in fields).lower()


def phage_filter_result(record: FastaRecord, annotation: dict[str, str] | None) -> dict[str, object]:
    qc = sequence_qc(record.sequence)
    if annotation is None:
        text = ""
        include_hits: list[str] = []
        exclude_hits: list[str] = []
    else:
        text = annotation_text(annotation)
        include_hits = [term for term in PHAGE_INCLUDE_TERMS if term in text]
        exclude_hits = [term for term in PHAGE_EXCLUDE_TERMS if term in text]

    reasons: list[str] = []
    if annotation is None:
        reasons.append("missing_annotation")
    if not include_hits:
        reasons.append("no_intracellular_or_antidefense_evidence")
    if exclude_hits:
        reasons.append("excluded_function:" + "|".join(exclude_hits))
    if qc.length < 30:
        reasons.append("too_short_lt_30aa")
    if not qc.starts_with_m:
        reasons.append("does_not_start_with_M")
    if qc.internal_stop:
        reasons.append("internal_stop")
    if qc.tm_like_warning:
        reasons.append("local_TM_like_warning")
    if qc.signal_peptide_like_warning:
        reasons.append("local_signal_peptide_like_warning")

    passed = not reasons
    return {
        "passed_phage_filter": passed,
        "filter_reason": "" if passed else ";".join(reasons),
        "include_hits": "|".join(include_hits),
        "exclude_hits": "|".join(exclude_hits),
        "empathi": normalize(annotation.get("empathi")) if annotation else "",
        "description": normalize(annotation.get("Description")) if annotation else "",
        "pfams": normalize(annotation.get("PFAMs")) if annotation else "",
        "preferred_name": normalize(annotation.get("Preferred_name")) if annotation else "",
        "length_aa": qc.length,
        "starts_with_M": qc.starts_with_m,
        "internal_stop": qc.internal_stop,
        "terminal_stop_in_input": qc.terminal_stop,
        "ambiguous_X_count": qc.x_count,
        "hydrophobic_fraction": qc.hydrophobic_fraction,
        "max_hydrophobic_run": qc.max_hydrophobic_run,
        "max_kd19": qc.max_kd19,
        "nterm_max_hydrophobic_run_30aa": qc.nterm_max_hydrophobic_run_30aa,
        "tm_like_warning": qc.tm_like_warning,
        "signal_peptide_like_warning": qc.signal_peptide_like_warning,
    }


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def write_fasta(path: Path, records: Iterable[FastaRecord]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f">{record.named_id}\n")
            seq = record.sequence
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")
            count += 1
    return count


def cutoff_label(cutoff: float) -> str:
    return str(int(cutoff)) if float(cutoff).is_integer() else str(cutoff).replace(".", "p")


def build_pair_csv(
    path: Path,
    bl21_records: list[FastaRecord],
    phage_records: list[FastaRecord],
) -> int:
    pair_count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id_1", "id_2", "seq_1", "seq_2"])
        for bl21 in bl21_records:
            for phage in phage_records:
                writer.writerow([bl21.named_id, phage.named_id, bl21.sequence, phage.sequence])
                pair_count += 1
    return pair_count


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    expression, sample_columns = load_expression_means(args.expression_xlsx)
    bl21_records = list(iter_fasta(args.bl21_fasta, source_name="BL21"))
    phage_records = read_fasta_dir(args.kp_phage_fasta_dir) + read_fasta_dir(args.vp_phage_fasta_dir)
    annotations = load_annotations([args.kp_phage_annotation_dir, args.vp_phage_annotation_dir])

    cutoffs = sorted(set(float(value) for value in args.cutoffs + [args.expression_cutoff]))
    bl21_qc_rows: list[dict[str, object]] = []
    for record in bl21_records:
        qc = sequence_qc(record.sequence)
        expression_id = bl21_expression_id(record.core_id, expression)
        expr = expression.get(expression_id) if expression_id is not None else None
        mean_value = "" if expr is None else float(expr["expression_mean"])
        row: dict[str, object] = {
            "bacteria_name": record.source_name,
            "bacteria_id": record.core_id,
            "expression_geneid": expression_id or "",
            "named_id": record.named_id,
            "raw_fasta_id": record.raw_id,
            "length_aa": qc.length,
            "starts_with_M": qc.starts_with_m,
            "internal_stop": qc.internal_stop,
            "terminal_stop_in_input": qc.terminal_stop,
            "expression_mean": mean_value,
            "expression_max": "" if expr is None else float(expr["expression_max"]),
            "expression_present_columns": "" if expr is None else int(expr["expression_present_columns"]),
            "expression_missing": expr is None,
        }
        for cutoff in cutoffs:
            label = cutoff_label(cutoff)
            row[f"pass_mean_ge_{label}"] = expr is not None and float(expr["expression_mean"]) >= cutoff
        bl21_qc_rows.append(row)

    bl21_fieldnames = [
        "bacteria_name",
        "bacteria_id",
        "expression_geneid",
        "named_id",
        "raw_fasta_id",
        "length_aa",
        "starts_with_M",
        "internal_stop",
        "terminal_stop_in_input",
        "expression_mean",
        "expression_max",
        "expression_present_columns",
        "expression_missing",
        *[f"pass_mean_ge_{cutoff_label(cutoff)}" for cutoff in cutoffs],
    ]
    write_csv(output_dir / "bl21_expression_qc.csv", bl21_fieldnames, bl21_qc_rows)

    phage_qc_rows: list[dict[str, object]] = []
    passed_phage_records: list[FastaRecord] = []
    for record in phage_records:
        annotation = annotations.get((record.source_name, record.core_id))
        result = phage_filter_result(record, annotation)
        row = {
            "phage_name": record.source_name,
            "phage_id": record.core_id,
            "named_id": record.named_id,
            "raw_fasta_id": record.raw_id,
            **result,
        }
        phage_qc_rows.append(row)
        if result["passed_phage_filter"]:
            passed_phage_records.append(record)

    phage_fieldnames = [
        "phage_name",
        "phage_id",
        "named_id",
        "raw_fasta_id",
        "passed_phage_filter",
        "filter_reason",
        "include_hits",
        "exclude_hits",
        "empathi",
        "description",
        "pfams",
        "preferred_name",
        "length_aa",
        "starts_with_M",
        "internal_stop",
        "terminal_stop_in_input",
        "ambiguous_X_count",
        "hydrophobic_fraction",
        "max_hydrophobic_run",
        "max_kd19",
        "nterm_max_hydrophobic_run_30aa",
        "tm_like_warning",
        "signal_peptide_like_warning",
    ]
    write_csv(output_dir / "phage_filter_qc.csv", phage_fieldnames, phage_qc_rows)
    write_fasta(output_dir / "phage_filtered_records.faa", passed_phage_records)

    cutoff_rows: list[dict[str, object]] = []
    high_expression_by_cutoff: dict[float, list[FastaRecord]] = {}
    for cutoff in cutoffs:
        retained = [
            record
            for record in bl21_records
            if (expression_id := bl21_expression_id(record.core_id, expression)) is not None
            and float(expression[expression_id]["expression_mean"]) >= cutoff
        ]
        high_expression_by_cutoff[cutoff] = retained
        matched_expression_count = sum(
            1 for record in bl21_records if bl21_expression_id(record.core_id, expression) is not None
        )
        cutoff_rows.append(
            {
                "expression_mean_cutoff": cutoff,
                "bl21_total_fasta_records": len(bl21_records),
                "bl21_expression_table_records": len(expression),
                "bl21_missing_expression_records": len(bl21_records) - matched_expression_count,
                "bl21_retained_records": len(retained),
                "phage_total_records": len(phage_records),
                "phage_retained_records": len(passed_phage_records),
                "pair_count_if_used": len(retained) * len(passed_phage_records),
            }
        )

    cutoff_fieldnames = [
        "expression_mean_cutoff",
        "bl21_total_fasta_records",
        "bl21_expression_table_records",
        "bl21_missing_expression_records",
        "bl21_retained_records",
        "phage_total_records",
        "phage_retained_records",
        "pair_count_if_used",
    ]
    write_csv(output_dir / "pair_count_by_expression_cutoff.csv", cutoff_fieldnames, cutoff_rows)

    primary_cutoff = float(args.expression_cutoff)
    primary_bl21 = high_expression_by_cutoff[primary_cutoff]
    primary_label = cutoff_label(primary_cutoff)
    bl21_fasta_path = output_dir / f"bl21_mean_ge_{primary_label}.faa"
    write_fasta(bl21_fasta_path, primary_bl21)

    pair_csv_path = output_dir / f"bl21_mean_ge_{primary_label}_phage_filtered_pairs.csv"
    pair_count = 0
    if not args.skip_pair_csv:
        pair_count = build_pair_csv(pair_csv_path, primary_bl21, passed_phage_records)

    summary = {
        "bl21_fasta": str(args.bl21_fasta),
        "expression_xlsx": str(args.expression_xlsx),
        "expression_sample_columns": sample_columns,
        "expression_mean_definition": "mean of all numeric sample columns in each row",
        "expression_cutoff_used_for_pair_csv": primary_cutoff,
        "phage_fasta_dirs": [str(args.kp_phage_fasta_dir), str(args.vp_phage_fasta_dir)],
        "phage_annotation_dirs": [
            str(args.kp_phage_annotation_dir),
            str(args.vp_phage_annotation_dir),
        ],
        "phage_name_source": "FASTA file stem, not the prefix inside the FASTA header",
        "local_phage_filter": {
            "include_terms": PHAGE_INCLUDE_TERMS,
            "exclude_terms": PHAGE_EXCLUDE_TERMS,
            "sequence_qc": {
                "minimum_length_aa": 30,
                "must_start_with_M": True,
                "exclude_internal_stop": True,
                "tm_like_warning": "max hydrophobic run >=18 or max 19-aa Kyte-Doolittle mean >=1.6",
                "signal_peptide_like_warning": "N-terminal 30 aa hydrophobic run >=8",
            },
            "external_web_checks_skipped": ["DeepTMHMM", "TMHMM", "Phobius", "SignalP6.0"],
        },
        "counts": {
            "bl21_total_fasta_records": len(bl21_records),
            "bl21_expression_table_records": len(expression),
            "bl21_missing_expression_records": len(bl21_records) - sum(
                1
                for record in bl21_records
                if bl21_expression_id(record.core_id, expression) is not None
            ),
            "bl21_retained_for_primary_cutoff": len(primary_bl21),
            "phage_total_records": len(phage_records),
            "phage_retained_records": len(passed_phage_records),
            "pair_count_written": pair_count,
        },
        "outputs": {
            "pair_csv": str(pair_csv_path) if not args.skip_pair_csv else "",
            "bl21_expression_qc": str(output_dir / "bl21_expression_qc.csv"),
            "phage_filter_qc": str(output_dir / "phage_filter_qc.csv"),
            "pair_count_by_expression_cutoff": str(
                output_dir / "pair_count_by_expression_cutoff.csv"
            ),
            "bl21_retained_fasta": str(bl21_fasta_path),
            "phage_retained_fasta": str(output_dir / "phage_filtered_records.faa"),
        },
    }
    (output_dir / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    if not args.skip_pair_csv:
        print(f"pair_csv\t{pair_csv_path}")


if __name__ == "__main__":
    main()
