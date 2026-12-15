#!/usr/bin/env python3
"""Annotate prediction CSV with bacteria/phage source names.

This script streams large CSVs and adds source-name columns derived from FASTA files.
It also skips duplicated header-like rows (e.g. id_1,id_2,1.000000).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Annotate prediction CSV with source names.")
    p.add_argument("--pred-csv", required=True, help="Input prediction CSV (id_1,id_2,prob)")
    p.add_argument("--output-csv", required=True, help="Annotated output CSV")
    p.add_argument("--defense-fasta", required=True, help="Defense proteins FASTA (for id_1 exact sequence matching)")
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
        "--default-bacteria-name",
        default="BL21",
        help="Fallback bacteria name when id_1 has no match",
    )
    p.add_argument(
        "--force-bacteria-name",
        default="",
        help="Use one fixed bacteria name for every id_1 (e.g. BL21)",
    )
    p.add_argument(
        "--name-sep",
        default=";",
        help="Separator when one id maps to multiple source names",
    )
    p.add_argument(
        "--log-every",
        type=int,
        default=1_000_000,
        help="Log progress every N output rows (0 disables)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only write first N data rows for testing (0 = all)",
    )
    return p.parse_args()


def iter_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    header: Optional[str] = None
    seq_parts: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_parts)
                header = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        if header is not None:
            yield header, "".join(seq_parts)


def collect_needed_ids(pred_csv: Path) -> Tuple[Set[str], Set[str]]:
    id1_set: Set[str] = set()
    id2_set: Set[str] = set()
    with pred_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            if row[0] == "id_1" and row[1] == "id_2":
                continue
            id1_set.add(row[0])
            id2_set.add(row[1])
    return id1_set, id2_set


def load_defense_sequences(defense_fasta: Path, needed_ids: Set[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rec_id, seq in iter_fasta(defense_fasta):
        if rec_id in needed_ids:
            out[rec_id] = seq
    return out


def map_bacteria_ids(
    bacteria_dirs: List[Path],
    needed_ids: Set[str],
    defense_seqs: Dict[str, str],
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    exact_map: Dict[str, Set[str]] = defaultdict(set)
    by_id_map: Dict[str, Set[str]] = defaultdict(set)

    for d in bacteria_dirs:
        for faa in sorted(d.glob("*.faa")):
            strain = faa.stem
            for rec_id, seq in iter_fasta(faa):
                if rec_id not in needed_ids:
                    continue
                by_id_map[rec_id].add(strain)
                defense_seq = defense_seqs.get(rec_id)
                if defense_seq is not None and seq == defense_seq:
                    exact_map[rec_id].add(strain)

    return exact_map, by_id_map


def map_phage_ids(phage_dirs: List[Path], needed_ids: Set[str]) -> Dict[str, Set[str]]:
    phage_map: Dict[str, Set[str]] = defaultdict(set)
    for d in phage_dirs:
        for faa in sorted(d.glob("*.faa")):
            phage = faa.stem
            for rec_id, _ in iter_fasta(faa):
                if rec_id in needed_ids:
                    phage_map[rec_id].add(phage)
    return phage_map


def join_names(names: Set[str], sep: str) -> str:
    if not names:
        return ""
    return sep.join(sorted(names))


def make_named_id(rec_id: str, names: Set[str], sep: str) -> str:
    if not names:
        return rec_id
    sorted_names = sorted(names)
    if len(sorted_names) == 1:
        return f"{sorted_names[0]}|{rec_id}"
    return sep.join(f"{name}|{rec_id}" for name in sorted_names)


def main() -> int:
    args = parse_args()

    pred_csv = Path(args.pred_csv)
    output_csv = Path(args.output_csv)
    defense_fasta = Path(args.defense_fasta)
    bacteria_dirs = [Path(p) for p in args.bacteria_dir]
    phage_dirs = [Path(p) for p in args.phage_dir]

    print("[1/5] collecting IDs from prediction CSV...")
    id1_set, id2_set = collect_needed_ids(pred_csv)
    print(f"  unique id_1: {len(id1_set)}")
    print(f"  unique id_2: {len(id2_set)}")

    print("[2/5] loading defense sequences for id_1 exact matching...")
    defense_seqs = load_defense_sequences(defense_fasta, id1_set)
    print(f"  loaded defense sequences: {len(defense_seqs)}")

    print("[3/5] mapping id_1 -> bacteria names...")
    id1_exact_map, id1_by_id_map = map_bacteria_ids(bacteria_dirs, id1_set, defense_seqs)
    print(
        "  id_1 exact matches: "
        f"{sum(1 for k in id1_set if id1_exact_map.get(k))} / {len(id1_set)}"
    )

    print("[4/5] mapping id_2 -> phage names...")
    id2_map = map_phage_ids(phage_dirs, id2_set)
    print(f"  id_2 matched: {sum(1 for k in id2_set if id2_map.get(k))} / {len(id2_set)}")

    print("[5/5] writing annotated CSV...")
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped_dup_header_rows = 0
    with pred_csv.open("r", encoding="utf-8", newline="") as in_f, output_csv.open(
        "w", encoding="utf-8", newline=""
    ) as out_f:
        reader = csv.reader(in_f)
        writer = csv.writer(out_f)

        header = next(reader, None)
        if header is None:
            raise ValueError("Input prediction CSV is empty")

        writer.writerow(
            [
                *header,
                "bacteria_names",
                "phage_names",
                "id_1_named",
                "id_2_named",
                "bacteria_match_mode",
                "phage_name_count",
            ]
        )

        for row in reader:
            if len(row) < 3:
                continue
            if row[0] == "id_1" and row[1] == "id_2":
                skipped_dup_header_rows += 1
                continue

            id1 = row[0]
            id2 = row[1]

            id1_names: Set[str]
            if args.force_bacteria_name:
                id1_names = {args.force_bacteria_name}
                id1_mode = "forced"
            elif id1_exact_map.get(id1):
                id1_names = id1_exact_map[id1]
                id1_mode = "exact_seq"
            elif id1_by_id_map.get(id1):
                id1_names = id1_by_id_map[id1]
                id1_mode = "id_only"
            elif args.default_bacteria_name:
                id1_names = {args.default_bacteria_name}
                id1_mode = "default"
            else:
                id1_names = set()
                id1_mode = "missing"

            id2_names = id2_map.get(id2, set())

            writer.writerow(
                [
                    *row,
                    join_names(id1_names, args.name_sep),
                    join_names(id2_names, args.name_sep),
                    make_named_id(id1, id1_names, args.name_sep),
                    make_named_id(id2, id2_names, args.name_sep),
                    id1_mode,
                    len(id2_names),
                ]
            )

            written += 1
            if args.log_every > 0 and written % args.log_every == 0:
                print(f"  wrote {written} rows...")
            if args.limit > 0 and written >= args.limit:
                break

    print(f"Done. wrote {written} rows -> {output_csv}")
    if skipped_dup_header_rows:
        print(f"Skipped duplicated header-like rows: {skipped_dup_header_rows}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
