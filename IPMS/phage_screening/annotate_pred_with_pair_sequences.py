#!/usr/bin/env python3
"""Rebuild prediction result with bacteria/phage names using sequence-aware matching."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Iterable, List, Optional, Set, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Add bacteria/phage names to prediction CSV")
    p.add_argument("--pred-csv", required=True, help="Prediction CSV, usually pred_merged.csv")
    p.add_argument("--pair-csv", required=True, help="Pair CSV with id_1,id_2,seq_1,seq_2")
    p.add_argument("--output-csv", required=True, help="Output CSV path")
    p.add_argument("--defense-fasta", required=True, help="defense_proteins.faa")
    p.add_argument(
        "--bacteria-dir",
        action="append",
        required=True,
        help="Bacteria FASTA directory; repeat for multiple dirs",
    )
    p.add_argument(
        "--phage-dir",
        action="append",
        required=True,
        help="Phage FASTA directory; repeat for multiple dirs",
    )
    p.add_argument(
        "--defense-token",
        default="defense",
        help="If id_1 contains this token, bacteria name is forced to BL21",
    )
    p.add_argument("--bl21-name", default="BL21", help="Assigned bacteria name for defense ids")
    p.add_argument("--name-sep", default=";", help="Separator when multiple names exist")
    p.add_argument("--log-every", type=int, default=1_000_000, help="Progress interval")
    p.add_argument("--limit", type=int, default=0, help="Only write first N rows for testing")
    return p.parse_args()


def iter_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    rec_id: Optional[str] = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if rec_id is not None:
                    yield rec_id, "".join(seq_parts)
                rec_id = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        if rec_id is not None:
            yield rec_id, "".join(seq_parts)


def join_names(names: Set[str], sep: str) -> str:
    return sep.join(sorted(names)) if names else ""


def load_non_defense_ids(defense_fasta: Path, defense_token: str) -> Set[str]:
    out: Set[str] = set()
    for rec_id, _ in iter_fasta(defense_fasta):
        if defense_token and defense_token in rec_id:
            continue
        out.add(rec_id)
    return out


def load_bacteria_map(bacteria_dirs: List[Path], needed_ids: Set[str]) -> DefaultDict[Tuple[str, str], Set[str]]:
    id_seq_to_names: DefaultDict[Tuple[str, str], Set[str]] = defaultdict(set)
    for d in bacteria_dirs:
        for faa in sorted(d.glob("*.faa")):
            bac_name = faa.stem
            for rec_id, seq in iter_fasta(faa):
                if rec_id in needed_ids:
                    id_seq_to_names[(rec_id, seq)].add(bac_name)
    return id_seq_to_names


def load_phage_map(phage_dirs: List[Path]) -> DefaultDict[Tuple[str, str], Set[str]]:
    id_seq_to_names: DefaultDict[Tuple[str, str], Set[str]] = defaultdict(set)
    for d in phage_dirs:
        for faa in sorted(d.glob("*.faa")):
            phage_name = faa.stem
            for rec_id, seq in iter_fasta(faa):
                id_seq_to_names[(rec_id, seq)].add(phage_name)
    return id_seq_to_names


def next_pred_row(reader: csv.reader) -> Optional[List[str]]:
    for row in reader:
        if len(row) < 3:
            continue
        if row[0] == "id_1" and row[1] == "id_2":
            # Skip duplicated header-like rows inside data.
            continue
        return row
    return None


def main() -> int:
    args = parse_args()

    pred_csv = Path(args.pred_csv)
    pair_csv = Path(args.pair_csv)
    output_csv = Path(args.output_csv)
    defense_fasta = Path(args.defense_fasta)
    bacteria_dirs = [Path(p) for p in args.bacteria_dir]
    phage_dirs = [Path(p) for p in args.phage_dir]

    print("[1/4] collecting non-defense ids from defense FASTA...")
    non_defense_ids = load_non_defense_ids(defense_fasta, args.defense_token)
    print(f"  non-defense ids: {len(non_defense_ids)}")

    print("[2/4] building bacteria map with (id_1,seq_1) -> bacteria_names...")
    bac_map = load_bacteria_map(bacteria_dirs, non_defense_ids)
    print(f"  bacteria map keys: {len(bac_map)}")

    print("[3/4] building phage map with (id_2,seq_2) -> phage_names...")
    phage_map = load_phage_map(phage_dirs)
    print(f"  phage map keys: {len(phage_map)}")

    print("[4/4] aligning pred + pair and writing output...")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    id_mismatch = 0
    bac_missing = 0
    phage_missing = 0

    with pred_csv.open("r", encoding="utf-8", newline="") as pred_f, pair_csv.open(
        "r", encoding="utf-8", newline=""
    ) as pair_f, output_csv.open("w", encoding="utf-8", newline="") as out_f:
        pred_reader = csv.reader(pred_f)
        pair_reader = csv.reader(pair_f)
        writer = csv.writer(out_f)

        pred_header = next(pred_reader, None)
        pair_header = next(pair_reader, None)
        if pred_header is None or pair_header is None:
            raise ValueError("pred-csv or pair-csv is empty")

        writer.writerow(["id_1", "id_2", "bacteria_names", "phage_names", "prob"])

        for pair_row in pair_reader:
            if len(pair_row) < 4:
                continue

            pred_row = next_pred_row(pred_reader)
            if pred_row is None:
                raise ValueError("Prediction rows ended before pair rows")

            id1_p, id2_p, prob = pred_row[0], pred_row[1], pred_row[2]
            id1_q, id2_q, seq1, seq2 = pair_row[0], pair_row[1], pair_row[2], pair_row[3]

            if id1_p != id1_q or id2_p != id2_q:
                id_mismatch += 1
                id1, id2 = id1_q, id2_q
            else:
                id1, id2 = id1_p, id2_p

            if args.defense_token and args.defense_token in id1:
                bac_names = {args.bl21_name}
            else:
                bac_names = bac_map.get((id1, seq1), set())
                if not bac_names:
                    bac_missing += 1

            phage_names = phage_map.get((id2, seq2), set())
            if not phage_names:
                phage_missing += 1

            writer.writerow(
                [
                    id1,
                    id2,
                    join_names(bac_names, args.name_sep),
                    join_names(phage_names, args.name_sep),
                    prob,
                ]
            )

            written += 1
            if args.log_every > 0 and written % args.log_every == 0:
                print(f"  wrote {written} rows...")
            if args.limit > 0 and written >= args.limit:
                break

        if args.limit == 0:
            extra = 0
            while True:
                row = next_pred_row(pred_reader)
                if row is None:
                    break
                extra += 1
            if extra:
                print(f"  warning: {extra} extra rows remained in pred-csv")

    print("done")
    print(f"  output rows: {written}")
    print(f"  id mismatches: {id_mismatch}")
    print(f"  bacteria missing name rows: {bac_missing}")
    print(f"  phage missing name rows: {phage_missing}")
    print(f"  output: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
