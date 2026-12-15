#!/usr/bin/env python3
"""Sort a CSV by a numeric column (default: prob) in descending order.

This script uses an external sort to handle very large files.

Usage:
  python sort_csv_by_prob.py \
    --input /path/to/pred_merged.csv \
    --output /path/to/pred_sorted.csv

Options:
  --column NAME        Column name to sort by (default: prob)
  --chunksize N        Rows per chunk before sorting (default: 500000)
  --temp-dir DIR       Directory for temporary chunk files (default: system temp)
  --delimiter CHAR     CSV delimiter (default: ,)
  --bad-prob ACTION    What to do if prob parse fails: error|neginf (default: error)
"""

import argparse
import csv
import heapq
import os
import sys
import tempfile


def parse_args():
    p = argparse.ArgumentParser(description="Sort CSV by a numeric column in descending order.")
    p.add_argument("--input", required=True, help="Input CSV file path")
    p.add_argument("--output", required=True, help="Output CSV file path")
    p.add_argument("--column", default="prob", help="Column name to sort by")
    p.add_argument("--chunksize", type=int, default=500000, help="Rows per chunk")
    p.add_argument("--temp-dir", default=None, help="Temp directory for chunk files")
    p.add_argument("--delimiter", default=",", help="CSV delimiter")
    p.add_argument(
        "--bad-prob",
        choices=["error", "neginf"],
        default="error",
        help="How to handle non-numeric prob values",
    )
    return p.parse_args()


def parse_prob(value, on_error):
    try:
        return float(value)
    except Exception:
        if on_error == "neginf":
            return float("-inf")
        raise


def write_chunk(chunk_rows, temp_dir, delimiter):
    fd, path = tempfile.mkstemp(prefix="chunk_", suffix=".csv", dir=temp_dir)
    os.close(fd)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=delimiter)
        writer.writerows(chunk_rows)
    return path


def main():
    args = parse_args()

    if args.chunksize <= 0:
        print("--chunksize must be > 0", file=sys.stderr)
        return 2

    temp_dir = args.temp_dir or tempfile.mkdtemp(prefix="csv_sort_")
    created_temp_dir = args.temp_dir is None
    chunk_files = []

    try:
        with open(args.input, "r", newline="", encoding="utf-8") as in_f:
            reader = csv.reader(in_f, delimiter=args.delimiter)
            try:
                header = next(reader)
            except StopIteration:
                print("Input file is empty", file=sys.stderr)
                return 1

            try:
                col_idx = header.index(args.column)
            except ValueError:
                print(f"Column not found: {args.column}", file=sys.stderr)
                return 1

            chunk = []
            for row in reader:
                if not row:
                    continue
                prob_val = parse_prob(row[col_idx], args.bad_prob)
                # store as (prob, row) for sorting
                chunk.append((prob_val, row))
                if len(chunk) >= args.chunksize:
                    chunk.sort(key=lambda x: x[0], reverse=True)
                    chunk_rows = [r for _, r in chunk]
                    chunk_files.append(write_chunk(chunk_rows, temp_dir, args.delimiter))
                    chunk = []

            if chunk:
                chunk.sort(key=lambda x: x[0], reverse=True)
                chunk_rows = [r for _, r in chunk]
                chunk_files.append(write_chunk(chunk_rows, temp_dir, args.delimiter))

        # Merge sorted chunks (descending by prob)
        with open(args.output, "w", newline="", encoding="utf-8") as out_f:
            writer = csv.writer(out_f, delimiter=args.delimiter)
            writer.writerow(header)

            readers = []
            files = []
            for path in chunk_files:
                f = open(path, "r", newline="", encoding="utf-8")
                files.append(f)
                readers.append(csv.reader(f, delimiter=args.delimiter))

            heap = []
            for idx, r in enumerate(readers):
                try:
                    row = next(r)
                except StopIteration:
                    continue
                prob_val = parse_prob(row[col_idx], args.bad_prob)
                heapq.heappush(heap, (-prob_val, idx, row))

            while heap:
                neg_prob, idx, row = heapq.heappop(heap)
                writer.writerow(row)
                try:
                    next_row = next(readers[idx])
                except StopIteration:
                    continue
                prob_val = parse_prob(next_row[col_idx], args.bad_prob)
                heapq.heappush(heap, (-prob_val, idx, next_row))

            for f in files:
                f.close()

    finally:
        for path in chunk_files:
            try:
                os.remove(path)
            except OSError:
                pass
        if created_temp_dir:
            try:
                os.rmdir(temp_dir)
            except OSError:
                pass

    print(f"Done. Sorted by '{args.column}' (desc) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
