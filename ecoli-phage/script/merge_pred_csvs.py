#!/usr/bin/env python3
"""Merge prediction CSV files into a single CSV.

Usage:
  python merge_pred_csvs.py \
    --input-dir /path/to/small_out \
    --output /path/to/merged.csv

Options:
  --pattern PATTERN   Glob pattern for input files (default: pred_*.csv)
  --no-header         Treat all files as headerless (default: False)
  --allow-mismatch    Allow differing headers and keep first header only (default: False)
"""

import argparse
import csv
import glob
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Merge prediction CSV files into one CSV.")
    p.add_argument("--input-dir", required=True, help="Directory containing CSV files")
    p.add_argument("--output", required=True, help="Output CSV file path")
    p.add_argument("--pattern", default="pred_*.csv", help="Glob pattern for input files")
    p.add_argument("--no-header", action="store_true", help="Treat all files as headerless")
    p.add_argument("--allow-mismatch", action="store_true", help="Allow header mismatches")
    return p.parse_args()


def main():
    args = parse_args()
    input_glob = os.path.join(args.input_dir, args.pattern)
    files = sorted(glob.glob(input_glob))
    if not files:
        print(f"No files matched: {input_glob}", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    header = None
    total_rows = 0

    with open(args.output, "w", newline="", encoding="utf-8") as out_f:
        writer = None
        for i, path in enumerate(files, 1):
            with open(path, "r", newline="", encoding="utf-8") as in_f:
                reader = csv.reader(in_f)
                try:
                    first_row = next(reader)
                except StopIteration:
                    # Empty file
                    continue

                row_count = 0
                if args.no_header:
                    if writer is None:
                        writer = csv.writer(out_f)
                    writer.writerow(first_row)
                    row_count = 1
                else:
                    if header is None:
                        header = first_row
                        writer = csv.writer(out_f)
                        writer.writerow(header)
                    else:
                        if first_row != header:
                            msg = (
                                f"Header mismatch in {path}\n"
                                f"Expected: {header}\n"
                                f"Found:    {first_row}"
                            )
                            if not args.allow_mismatch:
                                print(msg, file=sys.stderr)
                                return 2
                            # If allowed, skip this header and keep merging
                    # Proceed with remaining rows
                for row in reader:
                    writer.writerow(row)
                    row_count += 1

                total_rows += row_count
                print(f"Merged {row_count} rows from {path} ({i}/{len(files)})")

    print(f"Done. Wrote {total_rows} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
