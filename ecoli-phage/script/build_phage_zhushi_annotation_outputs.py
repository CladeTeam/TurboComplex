#!/usr/bin/env python3
"""Use precomputed phage annotation tables to rebuild Sankey and phage-function comparison outputs."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


UNKNOWN_COG = "Unannotated / no COG"

COG_LABELS = {
    "A": "A: RNA processing and modification",
    "B": "B: Chromatin structure and dynamics",
    "C": "C: Energy production and conversion",
    "D": "D: Cell cycle control, cell division, chromosome partitioning",
    "E": "E: Amino acid transport and metabolism",
    "F": "F: Nucleotide transport and metabolism",
    "G": "G: Carbohydrate transport and metabolism",
    "H": "H: Coenzyme transport and metabolism",
    "I": "I: Lipid transport and metabolism",
    "J": "J: Translation, ribosomal structure and biogenesis",
    "K": "K: Transcription",
    "L": "L: Replication, recombination and repair",
    "M": "M: Cell wall/membrane/envelope biogenesis",
    "N": "N: Cell motility",
    "O": "O: Posttranslational modification, protein turnover, chaperones",
    "P": "P: Inorganic ion transport and metabolism",
    "Q": "Q: Secondary metabolites biosynthesis, transport and catabolism",
    "R": "R: General function prediction only",
    "S": "S: Function unknown",
    "T": "T: Signal transduction mechanisms",
    "U": "U: Intracellular trafficking, secretion, and vesicular transport",
    "V": "V: Defense mechanisms",
    "W": "W: Extracellular structures",
    "Y": "Y: Nuclear structure",
    "Z": "Z: Cytoskeleton",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", required=True, help="Prepared prob=1 Sankey directory")
    parser.add_argument("--kp-phage-annotation-dir", required=True, help="Directory with KP phage *.anno.txt files")
    parser.add_argument("--vp-phage-annotation-dir", required=True, help="Directory with VP phage *.anno.txt files")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--top-edges", type=int, default=80, help="Top Sankey edges shown in HTML")
    return parser.parse_args()


def normalize(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"none", "na", "-"}:
        return ""
    return text


def raw_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def split_names(value: str) -> List[str]:
    return [part for part in (normalize(part) for part in value.split(";")) if part]


def split_cog_terms(raw: str, label: str) -> List[Tuple[str, str]]:
    raw = normalize(raw)
    label = normalize(label)
    if not raw:
        return [("UNANNOTATED", UNKNOWN_COG)]
    codes = re.findall(r"[A-Z]", raw)
    if not codes:
        return [(label.split(":", 1)[0] if label else "UNANNOTATED", label or UNKNOWN_COG)]
    terms: List[Tuple[str, str]] = []
    seen = set()
    for code in codes:
        if code in seen:
            continue
        seen.add(code)
        terms.append((code, COG_LABELS.get(code, f"{code}: COG category")))
    return terms


def empathi_terms(value: str) -> List[str]:
    value = raw_text(value)
    if not value or value.lower() in {"na", "-", "unknown", "none"}:
        return ["unknown"]
    terms = [part.strip() for part in value.split("|") if part.strip()]
    return terms or ["unknown"]


def phage_function_bucket(empathi: str, description: str, pfams: str) -> str:
    terms = set(empathi_terms(empathi))
    lowered = {term.lower() for term in terms}
    if lowered == {"unknown"}:
        return "unknown"

    def has(*items: str) -> bool:
        return any(item.lower() in lowered for item in items)

    if has("tail", "tail_appendage", "minor_tail", "major_tail", "tail_sheath", "baseplate", "adsorption-related"):
        return "tail / adsorption"
    if has("capsid", "major_capsid", "minor_capsid"):
        return "capsid / head"
    if has("connector", "head-tail_joining", "portal"):
        return "connector / portal"
    if has("packaging_assembly", "terminase"):
        return "packaging / terminase"
    if has("lysis", "holin", "spanin", "endolysin", "lysis_inhibitor", "cell_wall_depolymerase"):
        return "lysis"
    if has("anti-restriction", "super_infection", "crispr", "toxin", "sir2"):
        return "anti-defense / host takeover"
    if has(
        "dna-associated",
        "nuclease",
        "integration",
        "dna_polymerase",
        "nucleotide_metabolism",
        "helicase",
        "primase",
        "annealing",
        "replication_initiation",
    ):
        return "DNA replication / recombination"
    if has("rna-associated", "transcriptional_regulator", "transcriptional_repressor", "transcriptional_activator"):
        return "RNA / transcription regulation"
    if has("phosphorylation", "transferase", "reductase"):
        return "enzyme / metabolism"
    if has("pvp", "ejection"):
        return "virion structural protein"

    desc = normalize(description)
    pfam = normalize(pfams)
    if desc:
        return desc
    if pfam:
        return pfam
    return "|".join(empathi_terms(empathi))


def read_annotation_tables(paths: Sequence[Path]) -> Tuple[List[Dict[str, str]], Dict[Tuple[str, str], Dict[str, str]]]:
    rows: List[Dict[str, str]] = []
    by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
    for directory in paths:
        for path in sorted(directory.glob("*.anno.txt")):
            phage_name = path.name[: -len(".anno.txt")]
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                required = {"Geneid", "Length", "COG_category", "Description", "PFAMs", "empathi"}
                if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
                    raise ValueError(f"Unexpected annotation table format: {path}")
                for row in reader:
                    geneid = raw_text(row.get("Geneid", ""))
                    if not geneid:
                        continue
                    core_id = geneid.split("|")[-1]
                    enriched = dict(row)
                    enriched["phage_name"] = phage_name
                    enriched["core_id"] = core_id
                    enriched["empathi_terms"] = "|".join(empathi_terms(row.get("empathi", "")))
                    enriched["phage_function_bucket"] = phage_function_bucket(
                        row.get("empathi", ""),
                        row.get("Description", ""),
                        row.get("PFAMs", ""),
                    )
                    rows.append(enriched)
                    for key in {geneid, core_id}:
                        by_key[(phage_name, key)] = enriched
    return rows, by_key


def resolve_annotation(
    id_2: str,
    phage_names: str,
    annotation_by_key: Dict[Tuple[str, str], Dict[str, str]],
) -> Tuple[Optional[Dict[str, str]], str]:
    id_2 = raw_text(id_2)
    core_id = id_2.split("|")[-1]
    for phage_name in split_names(phage_names):
        for key in (id_2, core_id):
            row = annotation_by_key.get((phage_name, key))
            if row is not None:
                return row, f"{phage_name}:{key}"
    return None, ""


def main() -> int:
    args = parse_args()
    prepared_dir = Path(args.prepared_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prob1_pairs_csv = prepared_dir / "prob1_pairs.csv"
    bacteria_csv = prepared_dir / "unique_prob1_bacteria_targets.csv"
    phage_targets_csv = prepared_dir / "unique_prob1_phage_targets.csv"
    for path in (prob1_pairs_csv, bacteria_csv, phage_targets_csv):
        if not path.exists():
            raise FileNotFoundError(path)

    annotation_rows, annotation_by_key = read_annotation_tables(
        [Path(args.kp_phage_annotation_dir), Path(args.vp_phage_annotation_dir)]
    )

    all_rows_out: List[List[object]] = []
    all_counter: Counter = Counter()
    for row in annotation_rows:
        bucket = row["phage_function_bucket"]
        all_counter[bucket] += 1
        all_rows_out.append(
            [
                row["core_id"],
                row["Geneid"],
                row["phage_name"],
                row.get("Length", ""),
                row.get("COG_category", ""),
                row.get("Description", ""),
                row.get("Preferred_name", ""),
                row.get("PFAMs", ""),
                row.get("empathi", ""),
                row.get("empathi_terms", ""),
                bucket,
            ]
        )

    all_annotated_csv = output_dir / "all_phage_proteins_zhushi_annotated.csv"
    write_csv(
        all_annotated_csv,
        [
            "protein_id",
            "header",
            "phage_name",
            "sequence_length",
            "phage_COG_category",
            "phage_description",
            "phage_preferred_name",
            "phage_PFAMs",
            "phage_empathi_raw",
            "phage_empathi_terms",
            "phage_function_bucket",
        ],
        all_rows_out,
    )

    filtered_rows = read_csv_rows(phage_targets_csv)
    filtered_out: List[List[object]] = []
    filtered_counter: Counter = Counter()
    missing_filtered: List[Dict[str, str]] = []
    phage_bucket_by_pair: Dict[Tuple[str, str], str] = {}
    for target in filtered_rows:
        ann, matched_key = resolve_annotation(target["id_2"], target["phage_names"], annotation_by_key)
        if ann is None:
            missing_filtered.append(target)
            bucket = "unknown"
            ann = {}
        else:
            bucket = ann["phage_function_bucket"]
        filtered_counter[bucket] += 1
        phage_bucket_by_pair[(target["id_2"], target["phage_names"])] = bucket
        filtered_out.append(
            [
                target["id_2"],
                target["phage_names"],
                target.get("sequence_key", ""),
                target.get("sequence_length", ann.get("Length", "")),
                "zhushi",
                ann.get("empathi", "unknown"),
                bucket,
                "",
                "",
                "",
                target.get("header_tokens", ""),
                matched_key,
                ann.get("Geneid", ""),
                ann.get("COG_category", ""),
                ann.get("Description", ""),
                ann.get("Preferred_name", ""),
                ann.get("PFAMs", ""),
                ann.get("empathi_terms", "unknown"),
            ]
        )

    filtered_annotated_csv = output_dir / "unique_prob1_phage_targets_zhushi_annotated.csv"
    write_csv(
        filtered_annotated_csv,
        [
            "id_2",
            "phage_names",
            "sequence_key",
            "sequence_length",
            "phrog",
            "phage_function_raw",
            "phage_function_bucket",
            "phrog_color",
            "bitscore",
            "evalue",
            "header_tokens",
            "matched_annotation_key",
            "matched_geneid",
            "phage_COG_category",
            "phage_description",
            "phage_preferred_name",
            "phage_PFAMs",
            "phage_empathi_terms",
        ],
        filtered_out,
    )

    bacteria_rows = read_csv_rows(bacteria_csv)
    bacteria_by_pair = {
        (row["id_1"], row["bacteria_names"]): row
        for row in bacteria_rows
    }

    collapsed_edges: Counter = Counter()
    split_cog_edges: Counter = Counter()
    missing_bacteria = Counter()
    missing_phage = Counter()
    total_pairs = 0
    mapped_pairs = 0
    with prob1_pairs_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total_pairs += 1
            bacteria_key = (row["id_1"], row["bacteria_names"])
            phage_key = (row["id_2"], row["phage_names"])
            bacteria = bacteria_by_pair.get(bacteria_key)
            bucket = phage_bucket_by_pair.get(phage_key)
            if bacteria is None:
                missing_bacteria[bacteria_key] += 1
                continue
            if bucket is None:
                missing_phage[phage_key] += 1
                continue
            mapped_pairs += 1
            cog_label = normalize(bacteria.get("COG_label", "")) or UNKNOWN_COG
            collapsed_edges[(cog_label, bucket)] += 1
            for _, split_label in split_cog_terms(bacteria.get("COG_category_raw", ""), cog_label):
                split_cog_edges[(split_label, bucket)] += 1

    sankey_collapsed_tsv = output_dir / "sankey_edges_collapsed.tsv"
    write_csv(
        sankey_collapsed_tsv,
        ["bacteria_cog", "phage_function_bucket", "count"],
        [[left, right, count] for (left, right), count in collapsed_edges.most_common()],
    )
    sankey_split_tsv = output_dir / "sankey_edges_cog_terms.tsv"
    write_csv(
        sankey_split_tsv,
        ["bacteria_cog_term", "phage_function_bucket", "count"],
        [[left, right, count] for (left, right), count in split_cog_edges.most_common()],
    )

    all_total = sum(all_counter.values())
    filtered_total = sum(filtered_counter.values())
    comparison_rows = []
    for category in sorted(set(all_counter) | set(filtered_counter), key=lambda cat: (-all_counter.get(cat, 0), cat)):
        filtered_count = filtered_counter.get(category, 0)
        all_count = all_counter.get(category, 0)
        filtered_fraction = filtered_count / filtered_total if filtered_total else 0.0
        all_fraction = all_count / all_total if all_total else 0.0
        enrichment = filtered_fraction / all_fraction if all_fraction else ""
        comparison_rows.append(
            [
                category,
                filtered_count,
                f"{filtered_fraction:.8f}",
                all_count,
                f"{all_fraction:.8f}",
                "" if not all_count else f"{filtered_count / all_count:.8f}",
                "" if enrichment == "" else f"{enrichment:.8f}",
            ]
        )
    comparison_csv = output_dir / "filtered_vs_all_phage_function_comparison.csv"
    write_csv(
        comparison_csv,
        [
            "phage_function_bucket",
            "filtered_count",
            "filtered_fraction",
            "all_count",
            "all_fraction",
            "filtered_count_div_all_count",
            "fraction_enrichment_filtered_over_all",
        ],
        comparison_rows,
    )

    summary = {
        "prepared_dir": str(prepared_dir),
        "kp_phage_annotation_dir": str(Path(args.kp_phage_annotation_dir)),
        "vp_phage_annotation_dir": str(Path(args.vp_phage_annotation_dir)),
        "annotation_row_count": len(annotation_rows),
        "all_phage_total_rows": all_total,
        "filtered_total_rows": filtered_total,
        "missing_filtered_annotation_rows": len(missing_filtered),
        "prob1_pair_rows": total_pairs,
        "mapped_prob1_pair_rows": mapped_pairs,
        "missing_bacteria_pair_keys": len(missing_bacteria),
        "missing_phage_pair_keys": len(missing_phage),
        "all_top_categories": all_counter.most_common(20),
        "filtered_top_categories": filtered_counter.most_common(20),
        "outputs": {
            "all_annotated_csv": str(all_annotated_csv),
            "filtered_annotated_csv": str(filtered_annotated_csv),
            "comparison_csv": str(comparison_csv),

            "sankey_collapsed_tsv": str(sankey_collapsed_tsv),
            "sankey_split_cog_tsv": str(sankey_split_tsv),


        },
    }
    (output_dir / "zhushi_annotation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
