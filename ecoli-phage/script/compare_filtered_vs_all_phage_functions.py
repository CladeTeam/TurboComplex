#!/usr/bin/env python3
"""Annotate all phage proteins with PHROG and compare function proportions with the PPI-filtered set."""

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
        raise SystemExit("pyhmmer is not available in the current Python environment.") from exc


@dataclass
class Hit:
    query: str
    phrog: str
    bitscore: float
    evalue: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--filtered-annotated-csv", required=True, help="Filtered PHROG-annotated CSV from the Sankey workflow")
    p.add_argument("--all-phage-faa", required=True, help="Combined FASTA of all phage proteins")
    p.add_argument("--db-dir", required=True, help="Directory containing PHROG resources such as FAA_phrog.faa and phrog_annot_v4.tsv")
    p.add_argument("--output-dir", required=True, help="Output directory")
    p.add_argument("--threads", type=int, default=16, help="Threads for pyhmmer search")
    p.add_argument("--evalue", type=float, default=1e-5, help="Inclusion E-value for hmmscan/phmmer")
    p.add_argument("--top-categories", type=int, default=12, help="How many categories to show in the summary preview")
    return p.parse_args()


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "none":
        return ""
    return text


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, header: List[str], rows: Iterable[List[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def sanitize_bucket(value: str) -> str:
    value = normalize_text(value)
    return value or "unknown function"


def sanitize_annot(value: str) -> str:
    value = normalize_text(value)
    return value or "hypothetical protein"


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


def extract_phrog_id(text: str) -> str:
    token = normalize_text(text).split()[0]
    match = re.search(r"phrog[_-]?(\d+)", token, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return token


def decode_name(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    return str(value)


def resolve_sequence_db(db_dir: Path, output_dir: Path) -> Optional[Path]:
    for candidate in (db_dir / "FAA_phrog.faa", db_dir / "FAA_phrog.fa", db_dir / "FAA_phrog"):
        if candidate.is_file():
            return candidate

    faa_files = sorted(db_dir.rglob("*.faa")) + sorted(db_dir.rglob("*.fa")) + sorted(db_dir.rglob("*.fasta"))
    faa_files = [path for path in faa_files if path.name != "all_phage_unique_sequences_for_phrog.faa"]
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
            raise FileNotFoundError(f"Could not find all_phrogs.h3m or a PHROG protein FASTA under {db_dir}")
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


def main() -> int:
    args = parse_args()

    filtered_annotated_csv = Path(args.filtered_annotated_csv)
    all_phage_faa = Path(args.all_phage_faa)
    db_dir = Path(args.db_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    phrog_annot_path = db_dir / "phrog_annot_v4.tsv"
    if not phrog_annot_path.exists():
        raise FileNotFoundError(f"Missing PHROG annotation file: {phrog_annot_path}")

    filtered_rows = read_csv_rows(filtered_annotated_csv)
    filtered_counter: Counter = Counter(sanitize_bucket(row.get("phage_function_bucket", "")) for row in filtered_rows)
    filtered_total = sum(filtered_counter.values())

    all_rows: List[Dict[str, str]] = []
    for token, header, seq in iter_fasta(all_phage_faa):
        all_rows.append(
            {
                "protein_id": token,
                "header": header,
                "sequence_length": str(len(seq)),
                "sequence": seq,
            }
        )

    unique_sequence_fasta = output_dir / "all_phage_unique_sequences_for_phrog.faa"
    seq_to_name, name_to_seq = write_unique_sequence_fasta(all_rows, unique_sequence_fasta)
    phrog_metadata = load_phrog_metadata(phrog_annot_path)
    best_hits, scanned_queries, search_method = run_pyhmmer(
        unique_sequence_fasta, db_dir, output_dir, args.threads, args.evalue
    )

    all_counter: Counter = Counter()
    annotated_rows: List[List[object]] = []
    for row in all_rows:
        seq = row["sequence"]
        seq_name = seq_to_name.get(seq, "")
        hit = best_hits.get(seq_name)
        if hit is None:
            phrog = "No_PHROG"
            annot = "hypothetical protein"
            category = "unknown function"
            bitscore = ""
            evalue = ""
            color = ""
        else:
            phrog = hit.phrog
            meta = phrog_metadata.get(phrog, {})
            annot = sanitize_annot(meta.get("annot", ""))
            category = sanitize_bucket(meta.get("category", ""))
            bitscore = hit.bitscore
            evalue = hit.evalue
            color = normalize_text(meta.get("color", ""))

        all_counter[category] += 1
        annotated_rows.append(
            [
                row["protein_id"],
                row["header"],
                seq_name,
                row["sequence_length"],
                phrog,
                annot,
                category,
                color,
                bitscore,
                evalue,
            ]
        )

    all_total = sum(all_counter.values())

    annotated_all_csv = output_dir / "all_phage_proteins_phrog_annotated.csv"
    write_csv(
        annotated_all_csv,
        [
            "protein_id",
            "header",
            "sequence_key",
            "sequence_length",
            "phrog",
            "phage_function_raw",
            "phage_function_bucket",
            "phrog_color",
            "bitscore",
            "evalue",
        ],
        annotated_rows,
    )

    comparison_categories = sorted(set(filtered_counter) | set(all_counter), key=lambda x: (-all_counter.get(x, 0), x))
    comparison_rows: List[List[object]] = []
    for category in comparison_categories:
        filtered_count = filtered_counter.get(category, 0)
        all_count = all_counter.get(category, 0)
        filtered_fraction = filtered_count / filtered_total if filtered_total else 0.0
        all_fraction = all_count / all_total if all_total else 0.0
        filtered_vs_all_ratio = (filtered_count / all_count) if all_count else ""
        enrichment = (filtered_fraction / all_fraction) if all_fraction else ""
        comparison_rows.append(
            [
                category,
                filtered_count,
                f"{filtered_fraction:.8f}",
                all_count,
                f"{all_fraction:.8f}",
                "" if filtered_vs_all_ratio == "" else f"{filtered_vs_all_ratio:.8f}",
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
        "filtered_annotated_csv": str(filtered_annotated_csv),
        "all_phage_faa": str(all_phage_faa),
        "db_dir": str(db_dir),
        "threads": args.threads,
        "evalue": args.evalue,
        "search_method": search_method,
        "all_phage_total_rows": len(all_rows),
        "all_phage_unique_sequence_count": len(name_to_seq),
        "all_phage_scanned_query_count": scanned_queries,
        "all_phage_annotated_unique_sequence_count": len(best_hits),
        "all_phage_unannotated_unique_sequence_count": len(name_to_seq) - len(best_hits),
        "filtered_total_rows": filtered_total,
        "all_total_rows": all_total,
        "filtered_top_categories": filtered_counter.most_common(args.top_categories),
        "all_top_categories": all_counter.most_common(args.top_categories),
        "outputs": {
            "annotated_all_csv": str(annotated_all_csv),
            "comparison_csv": str(comparison_csv),

            "unique_sequence_fasta": str(unique_sequence_fasta),
        },
    }
    (output_dir / "all_vs_filtered_phage_function_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
