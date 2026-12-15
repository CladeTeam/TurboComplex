#!/usr/bin/env python3
import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class ProteinRecord:
    protein_id: str
    sequence: str


def read_fasta(path: str) -> Iterable[ProteinRecord]:
    seq_id: Optional[str] = None
    seq_chunks: List[str] = []
    with open(path, "r", encoding="utf-8", newline=None) as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    yield ProteinRecord(seq_id, "".join(seq_chunks))
                seq_id = line[1:].split()[0]
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if seq_id is not None:
            yield ProteinRecord(seq_id, "".join(seq_chunks))


def _pick_column(fieldnames: List[str], preferred: List[str]) -> Optional[str]:
    normalized = {name.strip().lower(): name for name in fieldnames}
    for want in preferred:
        hit = normalized.get(want.lower())
        if hit is not None:
            return hit
    return None


def read_candidate_csv(path: str) -> List[ProteinRecord]:
    records: List[ProteinRecord] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Candidate CSV has no header: {path}")

        id_col = _pick_column(reader.fieldnames, ["geneid", "id", "protein_id"])
        seq_col = _pick_column(reader.fieldnames, ["protein_sequence", "sequence", "seq"])
        if id_col is None or seq_col is None:
            raise ValueError(
                f"Candidate CSV header must include id+sequence columns. "
                f"Got: {reader.fieldnames}"
            )

        for row in reader:
            protein_id = (row.get(id_col) or "").strip()
            sequence = (row.get(seq_col) or "").strip()
            if not protein_id or not sequence:
                continue
            records.append(ProteinRecord(protein_id, sequence))
    return records


def write_pairs(
    target_records: List[ProteinRecord],
    candidate_records: List[ProteinRecord],
    output_path: str,
    log_every: int,
) -> None:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8", newline="") as out_handle:
        writer = csv.writer(out_handle, lineterminator="\n")
        writer.writerow(["id_1", "id_2", "seq_1", "seq_2"])

        total = 0
        for target in target_records:
            for cand in candidate_records:
                writer.writerow([target.protein_id, cand.protein_id, target.sequence, cand.sequence])
                total += 1
                if log_every > 0 and total % log_every == 0:
                    print(f"Wrote {total} pairs...", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pair a target protein FASTA with every candidate protein from a CSV, "
            "writing mint-style columns: id_1,id_2,seq_1,seq_2."
        )
    )
    parser.add_argument(
        "--candidates-csv",
        required=True,
        help="Candidate proteins CSV (must include an id column + sequence column).",
    )
    parser.add_argument(
        "--target-fasta",
        required=True,
        help="Target protein FASTA (one or more records).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="Log progress every N pairs (0 to disable).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    targets = list(read_fasta(args.target_fasta))
    if not targets:
        raise ValueError(f"No target records found in FASTA: {args.target_fasta}")
    candidates = read_candidate_csv(args.candidates_csv)
    if not candidates:
        raise ValueError(f"No candidate records found in CSV: {args.candidates_csv}")
    write_pairs(
        target_records=targets,
        candidate_records=candidates,
        output_path=args.output,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
