import argparse
import os

import pandas as pd


def normalize_fasta_id(value, fallback):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return fallback
    return str(value).strip().replace(" ", "_")


def find_orf_indices(columns):
    indices = set()
    for col in columns:
        if col.startswith("ORF") and "_" in col:
            head = col.split("_", 1)[0]
            if head[3:].isdigit():
                indices.add(int(head[3:]))
    return sorted(indices)


def build_neg_mask(df, dna_col, prot_col):
    mask = pd.Series(False, index=df.index)
    if dna_col in df.columns:
        mask |= df[dna_col].fillna("").astype(str).str.startswith("-")
    if prot_col in df.columns:
        mask |= df[prot_col].fillna("").astype(str).str.startswith("-")
    return mask


def filter_negative_orfs(df):
    orf_indices = find_orf_indices(df.columns)
    for idx in orf_indices:
        range_col = f"ORF{idx}_Range"
        dna_col = f"ORF{idx}_DNA"
        prot_col = f"ORF{idx}_Prot"

        neg_mask = build_neg_mask(df, dna_col, prot_col)
        if neg_mask.any():
            for col in (range_col, dna_col, prot_col):
                if col in df.columns:
                    df.loc[neg_mask, col] = pd.NA
    return df


def drop_empty_orf_rows(df):
    orf_indices = find_orf_indices(df.columns)
    if not orf_indices:
        return df
    keep_mask = pd.Series(False, index=df.index)
    for idx in orf_indices:
        prot_col = f"ORF{idx}_Prot"
        if prot_col not in df.columns:
            continue
        series = df[prot_col].fillna("").astype(str).str.strip()
        keep_mask |= series.ne("") & ~series.str.startswith("-")
    return df.loc[keep_mask].copy()


def wrap_fasta_sequence(seq, width=60):
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def write_positive_fasta(df, output_path):
    orf_indices = find_orf_indices(df.columns)
    with open(output_path, "w") as handle:
        for row_idx, row in df.iterrows():
            record_id = normalize_fasta_id(row.get("id"), f"row_{row_idx + 1}")
            for idx in orf_indices:
                prot_col = f"ORF{idx}_Prot"
                range_col = f"ORF{idx}_Range"
                if prot_col not in df.columns:
                    continue
                prot = row.get(prot_col)
                if pd.isna(prot):
                    continue
                prot = str(prot).strip()
                if not prot or prot.startswith("-"):
                    continue
                if prot.startswith("+"):
                    prot = prot[1:]
                if not prot:
                    continue
                orf_range = row.get(range_col)
                range_str = ""
                if isinstance(orf_range, str) and orf_range.strip():
                    range_str = f"|range={orf_range.strip()}"
                header = f"{record_id}|orf={idx}{range_str}|strand=+"
                handle.write(f">{header}\n")
                handle.write(wrap_fasta_sequence(prot) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Filter ORF results, remove negative-strand ORFs."
    )
    parser.add_argument("input_csv", help="Input ORF CSV file")
    parser.add_argument(
        "-o",
        "--output",
        help="Output CSV file (default: <input>_positive.csv)",
    )
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep rows without any positive ORFs (default: drop them).",
    )
    parser.add_argument(
        "--fasta-out",
        help="Write positive-strand protein ORFs to FASTA.",
    )
    args = parser.parse_args()

    input_path = args.input_csv
    if not args.output:
        base, ext = os.path.splitext(input_path)
        args.output = f"{base}_positive{ext or '.csv'}"

    df = pd.read_csv(input_path)
    df = filter_negative_orfs(df)
    if not args.keep_empty:
        df = drop_empty_orf_rows(df)
    df.to_csv(args.output, index=False)
    print(f"已保存: {args.output}")
    if args.fasta_out:
        write_positive_fasta(df, args.fasta_out)
        print(f"已保存: {args.fasta_out}")


if __name__ == "__main__":
    main()
