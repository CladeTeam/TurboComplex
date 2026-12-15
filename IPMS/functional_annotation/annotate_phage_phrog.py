#!/usr/bin/env python3
"""Annotate filtered prob=1 phage proteins with PHROGs and build Sankey outputs."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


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
        raise SystemExit(
            "pyhmmer is not available in the current Python environment."
        ) from exc


@dataclass
class Hit:
    query: str
    phrog: str
    bitscore: float
    evalue: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Annotate prepared prob=1 phage targets with PHROGs and build Sankey outputs."
    )
    p.add_argument("--prepared-dir", required=True, help="Output directory from prepare_prob1_sankey_inputs.py")
    p.add_argument(
        "--db-dir",
        required=True,
        help="Directory containing PHROG resources such as all_phrogs.h3m or FAA_phrog plus phrog_annot_v4.tsv",
    )
    p.add_argument("--output-dir", default="", help="Output directory (default: <prepared-dir>/phrog_outputs)")
    p.add_argument("--threads", type=int, default=10, help="Threads for pyhmmer search")
    p.add_argument("--evalue", type=float, default=1e-5, help="Inclusion E-value for hmmscan/phmmer")
    p.add_argument("--top-edges", type=int, default=80, help="Top edges kept in Sankey HTML")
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


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, header: List[str], rows: Iterable[List[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def write_counter_tsv(path: Path, counter: Counter, source_label: str, target_label: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([source_label, target_label, "count"])
        for (left, right), count in counter.most_common():
            writer.writerow([left, right, count])


def sanitize_bucket(value: str) -> str:
    value = normalize_text(value)
    return value or "unknown function"


def sanitize_annot(value: str) -> str:
    value = normalize_text(value)
    return value or "hypothetical protein"


def load_phrog_metadata(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = list(reader)

    if not rows:
        raise ValueError(f"No PHROG annotation rows found in {path}")

    metadata: Dict[str, Dict[str, str]] = {}
    for row in rows:
        phrog = normalize_text(row.get("phrog", ""))
        if not phrog:
            continue
        metadata[phrog] = {
            "annot": sanitize_annot(row.get("annot", "")),
            "category": sanitize_bucket(row.get("category", "")),
            "color": normalize_text(row.get("color", "")),
        }
    return metadata


def write_unique_sequence_fasta(rows: List[Dict[str, str]], fasta_path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    seq_to_name: Dict[str, str] = {}
    name_to_seq: Dict[str, str] = {}
    with fasta_path.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows, start=1):
            seq = normalize_text(row.get("sequence", ""))
            if not seq or seq in seq_to_name:
                continue
            seq_name = f"seq_{idx:05d}_{hashlib.sha1(seq.encode('utf-8')).hexdigest()[:12]}"
            seq_to_name[seq] = seq_name
            name_to_seq[seq_name] = seq
            handle.write(f">{seq_name}\n{seq}\n")
    return seq_to_name, name_to_seq


def decode_name(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def extract_phrog_id(text: str) -> str:
    token = normalize_text(text).split()[0]
    match = re.search(r"phrog[_-]?(\d+)", token, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return token


def resolve_sequence_db(db_dir: Path, output_dir: Path) -> Optional[Path]:
    for candidate in (
        db_dir / "FAA_phrog.faa",
        db_dir / "FAA_phrog.fa",
        db_dir / "FAA_phrog",
    ):
        if candidate.is_file():
            return candidate

    faa_files = sorted(db_dir.rglob("*.faa")) + sorted(db_dir.rglob("*.fa")) + sorted(db_dir.rglob("*.fasta"))
    faa_files = [path for path in faa_files if path.name != "unique_prob1_phage_targets.faa"]
    if not faa_files:
        return None

    combined = output_dir / "phrog_sequence_db.faa"
    with combined.open("w", encoding="utf-8") as out_handle:
        for path in faa_files:
            text = path.read_text(encoding="utf-8", errors="replace")
            out_handle.write(text)
            if text and not text.endswith("\n"):
                out_handle.write("\n")
    return combined


def run_pyhmmer(unique_fasta: Path, db_dir: Path, output_dir: Path, threads: int, evalue: float) -> Tuple[Dict[str, Hit], int, str]:
    hmm_path = db_dir / "all_phrogs.h3m"
    best_hits: Dict[str, Hit] = {}
    ambiguous_queries = set()
    scanned_queries = 0

    alphabet = pyhmmer.easel.Alphabet.amino()

    if hmm_path.exists():
        method = "hmmscan"
        with pyhmmer.plan7.HMMFile(str(hmm_path), alphabet=alphabet) as hmms:
            with pyhmmer.easel.SequenceFile(str(unique_fasta), digital=True, alphabet=alphabet) as seqs:
                for hits in pyhmmer.hmmer.hmmscan(seqs, hmms, cpus=int(threads), E=float(evalue)):
                    query = decode_name(hits.query.name)
                    scanned_queries += 1
                    for hit in hits:
                        if not hit.included:
                            continue
                        current = Hit(
                            query=query,
                            phrog=decode_name(hit.name).replace("phrog_", ""),
                            bitscore=float(hit.score),
                            evalue=float(hit.evalue),
                        )
                        previous = best_hits.get(query)
                        if previous is None or current.bitscore > previous.bitscore:
                            best_hits[query] = current
                            ambiguous_queries.discard(query)
                        elif current.bitscore == previous.bitscore and current.phrog != previous.phrog:
                            ambiguous_queries.add(query)
    else:
        sequence_db = resolve_sequence_db(db_dir, output_dir)
        if sequence_db is None:
            raise FileNotFoundError(
                f"Could not find all_phrogs.h3m or a PHROG protein FASTA under {db_dir}"
            )
        method = "phmmer"
        with pyhmmer.easel.SequenceFile(str(unique_fasta), digital=True, alphabet=alphabet) as queries:
            with pyhmmer.easel.SequenceFile(str(sequence_db), digital=True, alphabet=alphabet) as targets:
                for hits in pyhmmer.hmmer.phmmer(queries, targets, cpus=int(threads), E=float(evalue)):
                    query = decode_name(hits.query.name)
                    scanned_queries += 1
                    for hit in hits:
                        if not hit.included:
                            continue
                        current = Hit(
                            query=query,
                            phrog=extract_phrog_id(decode_name(hit.name)),
                            bitscore=float(hit.score),
                            evalue=float(hit.evalue),
                        )
                        previous = best_hits.get(query)
                        if previous is None or current.bitscore > previous.bitscore:
                            best_hits[query] = current
                            ambiguous_queries.discard(query)
                        elif current.bitscore == previous.bitscore and current.phrog != previous.phrog:
                            ambiguous_queries.add(query)

    for query in ambiguous_queries:
        best_hits.pop(query, None)

    return best_hits, scanned_queries, method


def build_phage_annotation_rows(
    phage_rows: List[Dict[str, str]],
    seq_to_name: Dict[str, str],
    best_hits: Dict[str, Hit],
    phrog_metadata: Dict[str, Dict[str, str]],
) -> Tuple[List[List[object]], Dict[Tuple[str, str], Dict[str, str]], Counter]:
    annotated_rows: List[List[object]] = []
    phage_key_to_annotation: Dict[Tuple[str, str], Dict[str, str]] = {}
    category_counter: Counter = Counter()

    for row in phage_rows:
        seq = normalize_text(row.get("sequence", ""))
        seq_name = seq_to_name.get(seq, "")
        hit = best_hits.get(seq_name)
        if hit is None:
            phrog = "No_PHROG"
            annot = "hypothetical protein"
            category = "unknown function"
            color = ""
            bitscore = ""
            evalue = ""
        else:
            phrog = hit.phrog
            meta = phrog_metadata.get(phrog, {})
            annot = sanitize_annot(meta.get("annot", ""))
            category = sanitize_bucket(meta.get("category", ""))
            color = normalize_text(meta.get("color", ""))
            bitscore = hit.bitscore
            evalue = hit.evalue

        key = (normalize_text(row["id_2"]), normalize_text(row["phage_names"]))
        phage_key_to_annotation[key] = {
            "phrog": phrog,
            "phage_function_raw": annot,
            "phage_function_bucket": category,
        }
        category_counter[category] += 1

        annotated_rows.append(
            [
                row["id_2"],
                row["phage_names"],
                seq_name,
                len(seq),
                phrog,
                annot,
                category,
                color,
                bitscore,
                evalue,
                row.get("header_tokens", ""),
            ]
        )

    return annotated_rows, phage_key_to_annotation, category_counter


def main() -> int:
    args = parse_args()

    prepared_dir = Path(args.prepared_dir)
    db_dir = Path(args.db_dir)
    output_dir = Path(args.output_dir) if args.output_dir else prepared_dir / "phrog_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    phage_csv = prepared_dir / "unique_prob1_phage_targets.csv"
    unique_bacteria_csv = prepared_dir / "unique_prob1_bacteria_targets.csv"
    sample_bacteria_csv = prepared_dir / "sample_specific_bacteria_annotations.csv"
    pairs_csv = prepared_dir / "prob1_pairs.csv"

    phrog_annot_path = db_dir / "phrog_annot_v4.tsv"
    if not phrog_annot_path.exists():
        raise FileNotFoundError(f"Missing PHROG annotation file: {phrog_annot_path}")

    phage_rows = read_csv_rows(phage_csv)
    unique_sequence_fasta = output_dir / "prob1_unique_sequences_for_phrog.faa"
    seq_to_name, name_to_seq = write_unique_sequence_fasta(phage_rows, unique_sequence_fasta)

    phrog_metadata = load_phrog_metadata(phrog_annot_path)
    best_hits, scanned_queries, search_method = run_pyhmmer(
        unique_sequence_fasta, db_dir, output_dir, args.threads, args.evalue
    )

    annotated_phage_rows, phage_key_to_annotation, phage_category_counter = build_phage_annotation_rows(
        phage_rows, seq_to_name, best_hits, phrog_metadata
    )

    annotated_phage_csv = output_dir / "unique_prob1_phage_targets_phrog_annotated.csv"
    write_csv(
        annotated_phage_csv,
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
        ],
        annotated_phage_rows,
    )

    sequence_hits_csv = output_dir / "unique_sequence_phrog_hits.csv"
    write_csv(
        sequence_hits_csv,
        ["sequence_key", "sequence_sha1", "phrog", "phage_function_raw", "phage_function_bucket", "bitscore", "evalue"],
        [
            [
                seq_name,
                hashlib.sha1(name_to_seq[seq_name].encode("utf-8")).hexdigest(),
                best_hits[seq_name].phrog if seq_name in best_hits else "No_PHROG",
                phrog_metadata.get(best_hits[seq_name].phrog, {}).get("annot", "hypothetical protein")
                if seq_name in best_hits
                else "hypothetical protein",
                phrog_metadata.get(best_hits[seq_name].phrog, {}).get("category", "unknown function")
                if seq_name in best_hits
                else "unknown function",
                best_hits[seq_name].bitscore if seq_name in best_hits else "",
                best_hits[seq_name].evalue if seq_name in best_hits else "",
            ]
            for seq_name in sorted(name_to_seq)
        ],
    )

    bacteria_agg: Dict[Tuple[str, str], str] = {}
    for row in read_csv_rows(unique_bacteria_csv):
        bacteria_agg[(normalize_text(row["id_1"]), normalize_text(row["bacteria_names"]))] = (
            normalize_text(row.get("COG_label", "")) or "Unannotated / no COG"
        )

    bacteria_by_sample: Dict[Tuple[str, str], str] = {}
    for row in read_csv_rows(sample_bacteria_csv):
        bacteria_by_sample[(normalize_text(row["sample_name"]), normalize_text(row["id_1"]))] = (
            normalize_text(row.get("COG_label", "")) or "Unannotated / no COG"
        )

    collapsed_edges: Counter = Counter()
    expanded_edges: Counter = Counter()
    raw_function_edges: Counter = Counter()
    phrog_edges: Counter = Counter()
    with pairs_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            bacteria_key = (normalize_text(row["id_1"]), normalize_text(row["bacteria_names"]))
            phage_key = (normalize_text(row["id_2"]), normalize_text(row["phage_names"]))
            annotation = phage_key_to_annotation.get(
                phage_key,
                {
                    "phrog": "No_PHROG",
                    "phage_function_raw": "hypothetical protein",
                    "phage_function_bucket": "unknown function",
                },
            )

            left_collapsed = bacteria_agg.get(bacteria_key, "Unannotated / no COG")
            right_bucket = annotation["phage_function_bucket"]
            right_raw = annotation["phage_function_raw"]
            right_phrog = annotation["phrog"]

            collapsed_edges[(left_collapsed, right_bucket)] += 1
            raw_function_edges[(left_collapsed, right_raw)] += 1
            phrog_edges[(left_collapsed, right_phrog)] += 1

            for sample_name in split_names(row["bacteria_names"]):
                left_expanded = bacteria_by_sample.get(
                    (sample_name, normalize_text(row["id_1"])),
                    "Unannotated / no COG",
                )
                expanded_edges[(left_expanded, right_bucket)] += 1

    collapsed_tsv = output_dir / "sankey_edges_collapsed.tsv"
    expanded_tsv = output_dir / "sankey_edges_expanded.tsv"
    raw_function_tsv = output_dir / "sankey_edges_raw_function.tsv"
    phrog_tsv = output_dir / "sankey_edges_phrog.tsv"
    write_counter_tsv(collapsed_tsv, collapsed_edges, "bacteria_cog", "phage_function_bucket")
    write_counter_tsv(expanded_tsv, expanded_edges, "bacteria_cog", "phage_function_bucket")
    write_counter_tsv(raw_function_tsv, raw_function_edges, "bacteria_cog", "phage_function_raw")
    write_counter_tsv(phrog_tsv, phrog_edges, "bacteria_cog", "phrog")

    top_collapsed = [(left, right, count) for (left, right), count in collapsed_edges.most_common(args.top_edges)]


    summary = {
        "prepared_dir": str(prepared_dir),
        "db_dir": str(db_dir),
        "threads": args.threads,
        "evalue": args.evalue,
        "search_method": search_method,
        "unique_phage_target_rows": len(phage_rows),
        "unique_sequence_count": len(name_to_seq),
        "scanned_query_count": scanned_queries,
        "annotated_sequence_count": len(best_hits),
        "unannotated_sequence_count": len(name_to_seq) - len(best_hits),
        "annotated_phage_target_rows": len(annotated_phage_rows),
        "phage_function_bucket_top10": phage_category_counter.most_common(10),
        "collapsed_edge_count": len(collapsed_edges),
        "expanded_edge_count": len(expanded_edges),
        "raw_function_edge_count": len(raw_function_edges),
        "phrog_edge_count": len(phrog_edges),
        "outputs": {
            "unique_sequence_fasta": str(unique_sequence_fasta),
            "sequence_hits_csv": str(sequence_hits_csv),
            "annotated_phage_csv": str(annotated_phage_csv),
            "collapsed_edges_tsv": str(collapsed_tsv),
            "expanded_edges_tsv": str(expanded_tsv),
            "raw_function_edges_tsv": str(raw_function_tsv),
            "phrog_edges_tsv": str(phrog_tsv),

        },
    }
    (output_dir / "phrog_annotation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
