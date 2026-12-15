#!/usr/bin/env python3
"""Annotate BL21 defense proteins by homology transfer from kp/vp annotated proteins."""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from openpyxl import load_workbook


DEFAULT_VENDOR = Path("./.pip-pharokka")
try:
    import pyhmmer
except ImportError as exc:
    if DEFAULT_VENDOR.exists():
        sys.path.insert(0, str(DEFAULT_VENDOR))
        try:
            import pyhmmer
        except ImportError:
            raise SystemExit(
                "pyhmmer is not available in the current Python environment or the fallback vendor path "
                f"{DEFAULT_VENDOR}"
            ) from exc
    else:
        raise SystemExit("pyhmmer is not available in the current Python environment.") from exc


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


@dataclass
class Hit:
    query: str
    target: str
    bitscore: float
    evalue: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bl21-faa", required=True, help="BL21 defense protein FASTA")
    p.add_argument("--kp-all-seq-dir", required=True, help="kp bacterial protein FASTA directory")
    p.add_argument("--vp-all-seq-dir", required=True, help="vp bacterial protein FASTA directory")
    p.add_argument("--kp-annotation-dir", required=True, help="kp bacterial annotation XLSX directory")
    p.add_argument("--vp-annotation-dir", required=True, help="vp bacterial annotation XLSX directory")
    p.add_argument("--output-csv", required=True, help="Output CSV path")
    p.add_argument("--query-prefix", default="defense_", help="Only annotate BL21 headers starting with this prefix")
    p.add_argument("--sample-name", default="BL21", help="Sample name to write in output CSV")
    p.add_argument("--threads", type=int, default=16, help="Threads for phmmer")
    p.add_argument("--evalue", type=float, default=1e-5, help="Inclusion E-value")
    return p.parse_args()


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "none":
        return ""
    return text


def format_cog_label(raw: str) -> str:
    letters = [ch for ch in normalize_text(raw) if ch.isalpha()]
    if not letters:
        return "Unannotated / no COG"
    return " / ".join(f"{ch}: {COG_LABELS.get(ch, ch)}" for ch in letters)


def iter_fasta(path: Path) -> Iterable[Tuple[str, str, str]]:
    header: Optional[str] = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    token = header.split()[0]
                    yield token, header, "".join(seq_parts)
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        if header is not None:
            token = header.split()[0]
            yield token, header, "".join(seq_parts)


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


def build_target_fasta(seq_dirs: List[Path], out_fasta: Path) -> int:
    count = 0
    with out_fasta.open("w", encoding="utf-8") as out:
        for seq_dir in seq_dirs:
            for faa in sorted(seq_dir.glob("*.faa")):
                sample = faa.stem
                for token, _header, seq in iter_fasta(faa):
                    if not seq:
                        continue
                    out.write(f">{sample}|{token}\n{seq}\n")
                    count += 1
    return count


def collect_queries(path: Path, query_prefix: str) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for token, header, seq in iter_fasta(path):
        if not token.startswith(query_prefix):
            continue
        out[token] = {"header": header, "sequence": seq, "length": str(len(seq))}
    return out


def run_phmmer(query_fasta: Path, target_fasta: Path, threads: int, evalue: float) -> Dict[str, Hit]:
    alphabet = pyhmmer.easel.Alphabet.amino()
    best_hits: Dict[str, Hit] = {}
    ambiguous_queries: Set[str] = set()
    with pyhmmer.easel.SequenceFile(str(query_fasta), digital=True, alphabet=alphabet) as queries:
        with pyhmmer.easel.SequenceFile(str(target_fasta), digital=True, alphabet=alphabet) as targets:
            for hits in pyhmmer.hmmer.phmmer(queries, targets, cpus=int(threads), E=float(evalue)):
                query = hits.query.name.decode() if isinstance(hits.query.name, bytes) else str(hits.query.name)
                for hit in hits:
                    if not hit.included:
                        continue
                    target = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
                    current = Hit(query=query, target=target, bitscore=float(hit.score), evalue=float(hit.evalue))
                    previous = best_hits.get(query)
                    if previous is None or current.bitscore > previous.bitscore:
                        best_hits[query] = current
                        ambiguous_queries.discard(query)
                    elif current.bitscore == previous.bitscore and current.target != previous.target:
                        ambiguous_queries.add(query)
    for query in ambiguous_queries:
        best_hits.pop(query, None)
    return best_hits


def main() -> int:
    args = parse_args()

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    query_fasta = out_csv.with_suffix(".queries.faa")
    target_fasta = out_csv.with_suffix(".targets.faa")

    queries = collect_queries(Path(args.bl21_faa), args.query_prefix)
    if not queries:
        raise RuntimeError(f"No BL21 query sequences found in {args.bl21_faa} with prefix {args.query_prefix}")

    with query_fasta.open("w", encoding="utf-8") as out:
        for query_id, record in sorted(queries.items()):
            out.write(f">{query_id}\n{record['sequence']}\n")

    target_count = build_target_fasta(
        [Path(args.kp_all_seq_dir), Path(args.vp_all_seq_dir)],
        target_fasta,
    )
    if target_count == 0:
        raise RuntimeError("No kp/vp bacterial target proteins were written to the search database")

    best_hits = run_phmmer(query_fasta, target_fasta, args.threads, args.evalue)

    needed_by_sample: Dict[str, Set[str]] = {}
    for hit in best_hits.values():
        sample_name, gene_id = hit.target.split("|", 1)
        needed_by_sample.setdefault(sample_name, set()).add(gene_id)

    ann_index = build_file_index(
        [Path(args.kp_annotation_dir), Path(args.vp_annotation_dir)],
        ".xlsx",
    )
    annotations: Dict[Tuple[str, str], Dict[str, str]] = {}
    for sample_name, gene_ids in sorted(needed_by_sample.items()):
        ann_path = ann_index.get(sample_name)
        if ann_path is None:
            continue
        subset = load_annotation_subset(ann_path, gene_ids)
        for gene_id, record in subset.items():
            annotations[(sample_name, gene_id)] = record

    rows: List[List[object]] = []
    for query_id, record in sorted(queries.items()):
        hit = best_hits.get(query_id)
        hit_sample = ""
        hit_gene_id = ""
        bitscore = ""
        evalue = ""
        ann = {
            "COG_category": "",
            "Description": "",
            "Preferred_name": "",
            "PFAMs": "",
            "if_defense": "",
            "defense": "",
        }
        if hit is not None:
            hit_sample, hit_gene_id = hit.target.split("|", 1)
            bitscore = hit.bitscore
            evalue = hit.evalue
            ann = annotations.get((hit_sample, hit_gene_id), ann)

        rows.append(
            [
                args.sample_name,
                query_id,
                format_cog_label(ann["COG_category"]),
                ann["COG_category"],
                ann["Description"],
                ann["Preferred_name"],
                ann["PFAMs"],
                ann["if_defense"],
                ann["defense"],
                hit_sample,
                hit_gene_id,
                bitscore,
                evalue,
                record["length"],
                record["header"],
            ]
        )

    write_csv(
        out_csv,
        [
            "sample_name",
            "id_1",
            "COG_label",
            "COG_category",
            "Description",
            "Preferred_name",
            "PFAMs",
            "if_defense",
            "defense",
            "best_hit_sample",
            "best_hit_geneid",
            "bitscore",
            "evalue",
            "query_length",
            "query_header",
        ],
        rows,
    )

    matched = sum(1 for row in rows if row[9])
    print(
        f"Wrote {len(rows)} BL21 annotations to {out_csv} "
        f"(matched {matched}, unmatched {len(rows) - matched})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
