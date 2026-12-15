#!/usr/bin/env python3
"""Merge phage annotations into prepared prob=1 inputs and build Sankey edge tables."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge prepared prob=1 inputs with phage annotations and write Sankey outputs."
    )
    p.add_argument("--prepared-dir", required=True, help="Output directory from prepare_prob1_sankey_inputs.py")
    p.add_argument(
        "--phage-annotation-root",
        required=True,
        help="Directory containing per-phage Pharokka outputs",
    )
    p.add_argument("--output-dir", default="", help="Output directory (default: <prepared-dir>/sankey_outputs)")
    p.add_argument(
        "--top-edges",
        type=int,
        default=80,
        help="Number of highest-weight edges to keep in the HTML Sankey",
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


def iter_fasta(path: Path) -> Iterable[Tuple[str, str, str]]:
    header: Optional[str] = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    token = header.split()[0]
                    yield token.split("|")[-1], token, "".join(seq_parts)
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        if header is not None:
            token = header.split()[0]
            yield token.split("|")[-1], token, "".join(seq_parts)


def parse_gff_attributes(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for chunk in text.split(";"):
        if "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        out[key] = value
    return out


def find_pharokka_files(phage_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    gff = None
    faa = None
    for path in sorted(phage_dir.rglob("*")):
        if path.suffix == ".gff" and gff is None:
            gff = path
        elif path.suffix == ".faa" and faa is None:
            faa = path
    return gff, faa


def load_sequence_to_function(phage_annotation_root: Path, phage_names: List[str]) -> Dict[str, str]:
    seq_to_function: Dict[str, str] = {}
    for phage_name in phage_names:
        phage_dir = phage_annotation_root / phage_name
        if not phage_dir.exists():
            continue
        gff_path, faa_path = find_pharokka_files(phage_dir)
        if gff_path is None or faa_path is None:
            continue

        feature_to_function: Dict[str, str] = {}
        with gff_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 9 or parts[2] != "CDS":
                    continue
                attrs = parse_gff_attributes(parts[8])
                function_text = (
                    attrs.get("product")
                    or attrs.get("function")
                    or attrs.get("phrog")
                    or attrs.get("Name")
                    or attrs.get("note")
                    or ""
                )
                for key in ("ID", "protein_id", "locus_tag", "Name"):
                    value = normalize_text(attrs.get(key, ""))
                    if value:
                        feature_to_function[value] = function_text

        for rec_id, header_token, seq in iter_fasta(faa_path):
            product = ""
            for candidate in (rec_id, header_token, header_token.split("|")[-1]):
                product = feature_to_function.get(candidate, "")
                if product:
                    break
            if not product:
                product = "hypothetical protein"
            old = seq_to_function.get(seq, "")
            if not old or old == "hypothetical protein":
                seq_to_function[seq] = product

    return seq_to_function


def bucketize_function(function_text: str) -> str:
    text = normalize_text(function_text).lower()
    if not text:
        return "Unannotated phage function"
    if any(token in text for token in ("hypothetical", "unknown", "uncharacterized")):
        return "Hypothetical protein"
    if any(
        token in text
        for token in ("tail fiber", "tail spike", "baseplate", "tape measure", "tail tube", "tail sheath", "tail ")
    ):
        return "Tail / adsorption"
    if any(token in text for token in ("capsid", "portal", "head protein", "scaffold", "prohead", "virion morphogenesis")):
        return "Head / capsid"
    if any(token in text for token in ("terminase", "packaging", "portal-associated packaging")):
        return "DNA packaging"
    if any(token in text for token in ("holin", "lysin", "endolysin", "spanin", "amidase", "muramidase")):
        return "Lysis"
    if any(token in text for token in ("integrase", "recombinase", "excisionase", "transposase", "resolvase")):
        return "Integration / recombination"
    if any(
        token in text
        for token in (
            "polymerase",
            "helicase",
            "primase",
            "ligase",
            "nuclease",
            "exonuclease",
            "endonuclease",
            "ssb",
            "replication",
        )
    ):
        return "Replication / DNA metabolism"
    if any(token in text for token in ("repressor", "regulator", "transcription", "sigma", "antiterminator")):
        return "Transcription / regulation"
    if any(token in text for token in ("methyltransferase", "anti-crispr", "anti defense", "restriction")):
        return "Defense countermeasure"
    if any(token in text for token in ("assembly", "neck", "collar", "structural protein")):
        return "Virion assembly / structure"
    return "Other annotated function"


def write_counter_tsv(path: Path, counter: Counter, source_label: str, target_label: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([source_label, target_label, "count"])
        for (left, right), count in counter.most_common():
            writer.writerow([left, right, count])


def main() -> int:
    args = parse_args()

    prepared_dir = Path(args.prepared_dir)
    phage_annotation_root = Path(args.phage_annotation_root)
    output_dir = Path(args.output_dir) if args.output_dir else prepared_dir / "sankey_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs_csv = prepared_dir / "prob1_pairs.csv"
    unique_bacteria_csv = prepared_dir / "unique_prob1_bacteria_targets.csv"
    sample_bacteria_csv = prepared_dir / "sample_specific_bacteria_annotations.csv"
    unique_phage_csv = prepared_dir / "unique_prob1_phage_targets.csv"
    phage_manifest = prepared_dir / "selected_prob1_phage_genomes.tsv"

    phage_names: List[str] = []
    with phage_manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=",")
        for row in reader:
            phage_name = normalize_text(row["phage_name"])
            if phage_name:
                phage_names.append(phage_name)

    seq_to_function = load_sequence_to_function(phage_annotation_root, phage_names)

    bacteria_agg: Dict[Tuple[str, str], str] = {}
    with unique_bacteria_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            bacteria_agg[(row["id_1"], row["bacteria_names"])] = normalize_text(row["COG_label"]) or "Unannotated / no COG"

    bacteria_by_sample: Dict[Tuple[str, str], str] = {}
    with sample_bacteria_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            bacteria_by_sample[(row["sample_name"], row["id_1"])] = normalize_text(row["COG_label"]) or "Unannotated / no COG"

    phage_key_to_bucket: Dict[Tuple[str, str], str] = {}
    phage_key_to_function: Dict[Tuple[str, str], str] = {}
    annotated_phage_rows: List[List[str]] = []
    with unique_phage_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sequence = row["sequence"]
            function_text = seq_to_function.get(sequence, "hypothetical protein")
            bucket = bucketize_function(function_text)
            key = (row["id_2"], row["phage_names"])
            phage_key_to_function[key] = function_text
            phage_key_to_bucket[key] = bucket
            annotated_phage_rows.append(
                [
                    row["id_2"],
                    row["phage_names"],
                    function_text,
                    bucket,
                    row["sequence_length"],
                    row["header_tokens"],
                ]
            )

    annotated_phage_csv = output_dir / "unique_prob1_phage_targets_annotated.csv"
    with annotated_phage_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["id_2", "phage_names", "phage_function_raw", "phage_function_bucket", "sequence_length", "header_tokens"]
        )
        writer.writerows(annotated_phage_rows)

    collapsed_edges: Counter = Counter()
    expanded_edges: Counter = Counter()
    raw_function_edges: Counter = Counter()
    with pairs_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["id_1"], row["bacteria_names"])
            phage_key = (row["id_2"], row["phage_names"])

            left_collapsed = bacteria_agg.get(key, "Unannotated / no COG")
            right_bucket = phage_key_to_bucket.get(phage_key, "Hypothetical protein")
            right_raw = phage_key_to_function.get(phage_key, "hypothetical protein")

            collapsed_edges[(left_collapsed, right_bucket)] += 1
            raw_function_edges[(left_collapsed, right_raw)] += 1

            for sample_name in split_names(row["bacteria_names"]):
                left_expanded = bacteria_by_sample.get((sample_name, row["id_1"]), "Unannotated / no COG")
                for phage_name in split_names(row["phage_names"]):
                    expanded_edges[(left_expanded, right_bucket)] += 1

    collapsed_tsv = output_dir / "sankey_edges_collapsed.tsv"
    expanded_tsv = output_dir / "sankey_edges_expanded.tsv"
    raw_function_tsv = output_dir / "sankey_edges_raw_function.tsv"
    write_counter_tsv(collapsed_tsv, collapsed_edges, "bacteria_cog", "phage_function_bucket")
    write_counter_tsv(expanded_tsv, expanded_edges, "bacteria_cog", "phage_function_bucket")
    write_counter_tsv(raw_function_tsv, raw_function_edges, "bacteria_cog", "phage_function_raw")

    top_edges = [(left, right, count) for (left, right), count in expanded_edges.most_common(args.top_edges)]


    summary = {
        "prepared_dir": str(prepared_dir),
        "phage_annotation_root": str(phage_annotation_root),
        "annotated_unique_phage_target_count": len(annotated_phage_rows),
        "collapsed_edge_count": len(collapsed_edges),
        "expanded_edge_count": len(expanded_edges),
        "raw_function_edge_count": len(raw_function_edges),
        "outputs": {
            "annotated_phage_targets_csv": str(annotated_phage_csv),
            "collapsed_edges_tsv": str(collapsed_tsv),
            "expanded_edges_tsv": str(expanded_tsv),
            "raw_function_edges_tsv": str(raw_function_tsv),

        },
    }
    (output_dir / "merge_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
