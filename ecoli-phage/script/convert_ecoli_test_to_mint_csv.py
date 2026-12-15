#!/usr/bin/env python3
import argparse
import csv
import os


def detect_delimiter(header_line):
    if "\t" in header_line:
        return "\t"
    if "," in header_line:
        return ","
    return "\t"


def main():
    parser = argparse.ArgumentParser(
        description="Convert ecoli-phage test TSV to mint_test_micro CSV format."
    )
    parser.add_argument(
        "--input",
        default="./ecoli-phage/splits_with_seq/test.tsv",
        help="Input TSV with A_rep, B_rep, A_seq, B_seq, label.",
    )
    parser.add_argument(
        "--output",
        default="./RoseTTAFold2-PPI/benchmarks/mint_test_micro.csv",
        help="Output CSV with pair, Protein_Sequence_1, Protein_Sequence_2, label.",
    )
    args = parser.parse_args()

    with open(args.input, "r", newline="") as fin, open(
        args.output, "w", newline=""
    ) as fout:
        header = fin.readline()
        if not header:
            raise ValueError(f"Empty file: {args.input}")
        delimiter = detect_delimiter(header)
        headers = [h.strip() for h in header.rstrip("\n").rstrip("\r").split(delimiter)]
        expected = ["A_rep", "B_rep", "A_seq", "B_seq", "label"]
        if headers != expected:
            raise ValueError(
                f"{args.input}: expected header {expected}, got {headers}"
            )

        writer = csv.writer(fout)
        writer.writerow(["pair", "Protein_Sequence_1", "Protein_Sequence_2", "label"])

        reader = csv.reader(fin, delimiter=delimiter)
        for row in reader:
            if not row:
                continue
            if len(row) != 5:
                raise ValueError(f"{args.input}: unexpected column count {len(row)}")
            a_rep, b_rep, a_seq, b_seq, label = [c.strip() for c in row]
            pair = f"{a_rep}_{b_rep}"
            writer.writerow([pair, a_seq, b_seq, label])

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
