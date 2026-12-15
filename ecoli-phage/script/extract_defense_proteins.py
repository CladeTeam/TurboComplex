import argparse
import os
import sys

import pandas as pd


def iter_fasta_records(path):
    header = None
    seq_chunks = []
    with open(path, "r") as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_chunks)
                header = line.rstrip("\n")
                seq_chunks = []
            else:
                seq_chunks.append(line.strip())
        if header is not None:
            yield header, "".join(seq_chunks)


def wrap_fasta_sequence(seq, width=60):
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def get_record_id(header_line):
    return header_line[1:].split()[0]


def load_defense_ids(annotation_path):
    try:
        df = pd.read_excel(
            annotation_path,
            usecols=["Geneid", "if_defense"],
            engine="openpyxl",
        )
    except Exception:
        try:
            df = pd.read_excel(annotation_path, engine="openpyxl")
        except Exception as exc:
            print(f"[警告] 读取注释失败: {annotation_path} ({exc})", file=sys.stderr)
            return set()

    df.columns = [str(col).strip() for col in df.columns]
    if "Geneid" not in df.columns:
        print(f"[警告] 缺少列 Geneid: {annotation_path}", file=sys.stderr)
        return set()

    if "if_defense" in df.columns:
        flags = pd.to_numeric(df["if_defense"], errors="coerce").fillna(0).astype(int)
        defense_ids = df.loc[flags.eq(1), "Geneid"].astype(str)
        return set(defense_ids.tolist())

    if "defense" in df.columns:
        defense_col = df["defense"].fillna("").astype(str).str.strip()
        defense_ids = df.loc[defense_col.ne("") & defense_col.ne("-"), "Geneid"]
        return set(defense_ids.astype(str).tolist())

    print(
        f"[警告] 缺少列 if_defense/defense: {annotation_path}",
        file=sys.stderr,
    )
    return set()


def write_records(records, handle):
    for header, seq in records:
        handle.write(f"{header}\n")
        handle.write(wrap_fasta_sequence(seq) + "\n")


def process_dataset(name, anno_dir, faa_dir, out_all, out_split=None):
    count = 0
    missing = 0

    for filename in sorted(os.listdir(anno_dir)):
        if not filename.lower().endswith(".xlsx"):
            continue
        stem = os.path.splitext(filename)[0]
        anno_path = os.path.join(anno_dir, filename)
        fasta_path = os.path.join(faa_dir, f"{stem}.faa")

        if not os.path.exists(fasta_path):
            missing += 1
            print(
                f"[警告] 缺少蛋白文件: {fasta_path}",
                file=sys.stderr,
            )
            continue

        defense_ids = load_defense_ids(anno_path)
        if not defense_ids:
            continue

        for header, seq in iter_fasta_records(fasta_path):
            if get_record_id(header) not in defense_ids:
                continue
            out_all.write(f"{header}\n")
            out_all.write(wrap_fasta_sequence(seq) + "\n")
            if out_split is not None:
                out_split.write(f"{header}\n")
                out_split.write(wrap_fasta_sequence(seq) + "\n")
            count += 1

    return count, missing


def main():
    parser = argparse.ArgumentParser(
        description="Extract defense proteins based on annotations."
    )
    parser.add_argument(
        "--kp-anno-dir",
        default="ecoli-phage/new_data/kp-注释",
        help="KP annotation directory (xlsx)",
    )
    parser.add_argument(
        "--kp-faa-dir",
        default="ecoli-phage/new_data/kp_all_seq",
        help="KP protein fasta directory (faa)",
    )
    parser.add_argument(
        "--vp-anno-dir",
        default="ecoli-phage/new_data/vp-注释",
        help="VP annotation directory (xlsx)",
    )
    parser.add_argument(
        "--vp-faa-dir",
        default="ecoli-phage/new_data/vp_all_seq",
        help="VP protein fasta directory (faa)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="ecoli-phage/new_data/defense_proteins.faa",
        help="Output combined defense fasta",
    )
    parser.add_argument(
        "--kp-output",
        help="Optional output fasta for KP defense proteins only",
    )
    parser.add_argument(
        "--vp-output",
        help="Optional output fasta for VP defense proteins only",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.output, "w") as out_all:
        kp_out = open(args.kp_output, "w") if args.kp_output else None
        vp_out = open(args.vp_output, "w") if args.vp_output else None
        try:
            kp_count, kp_missing = process_dataset(
                "kp",
                args.kp_anno_dir,
                args.kp_faa_dir,
                out_all,
                out_split=kp_out,
            )
            vp_count, vp_missing = process_dataset(
                "vp",
                args.vp_anno_dir,
                args.vp_faa_dir,
                out_all,
                out_split=vp_out,
            )
        finally:
            if kp_out:
                kp_out.close()
            if vp_out:
                vp_out.close()

    total = kp_count + vp_count
    print(f"KP defense proteins: {kp_count}")
    print(f"VP defense proteins: {vp_count}")
    print(f"Total defense proteins: {total}")
    if kp_missing or vp_missing:
        print(f"[警告] 缺失蛋白文件: kp={kp_missing}, vp={vp_missing}")


if __name__ == "__main__":
    main()
