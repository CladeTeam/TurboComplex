#!/usr/bin/env python3
import argparse
import pandas as pd
import re
from pathlib import Path

AA_OK = set(list("ACDEFGHIKLMNPQRSTVWYBXZUO"))  # 宽松点，保留 X 等
def clean_seq(s: str) -> str:
    s = str(s).strip().upper()
    s = re.sub(r"\s+", "", s)
    # 非法字符统一替换为 X，避免 tokenizer 报错
    return "".join([ch if ch in AA_OK else "X" for ch in s])

def map_label(x):
    if pd.isna(x):
        return None
    x = str(x).strip().lower()
    if x in ["positive", "pos", "1", "true", "yes"]:
        return 1
    if x in ["negative", "neg", "0", "false", "no"]:
        return 0
    raise ValueError(f"Unknown label value: {x}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True,
                    help="输出：包含 pair, query, text, y(0/1), protein_id_1, protein_id_2")
    ap.add_argument("--proteins_tsv", required=True,
                    help="输出：唯一蛋白表（protein_id, sequence），用于后续提 embedding")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    required = {"pair", "Protein_Sequence_1", "Protein_Sequence_2", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}. Expect: {sorted(required)}")

    df["y"] = df["label"].apply(map_label)
    df["query"] = df["Protein_Sequence_1"].apply(clean_seq)
    df["text"]  = df["Protein_Sequence_2"].apply(clean_seq)

    # 从 pair 拆 protein id（默认用第一个 '_' 分隔）
    split_ids = df["pair"].astype(str).str.split("_", n=1, expand=True)
    if split_ids.shape[1] != 2:
        raise ValueError("pair 列无法用 '_' 正常拆成两个 protein id，请检查 pair 格式。")
    df["protein_id_1"] = split_ids[0]
    df["protein_id_2"] = split_ids[1]

    out_cols = ["pair", "protein_id_1", "protein_id_2", "query", "text", "y"]
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df[out_cols].to_csv(args.out_csv, index=False)

    # 构建唯一蛋白表（同一 protein_id 多次出现时，检查序列是否一致）
    p1 = df[["protein_id_1", "query"]].rename(columns={"protein_id_1":"protein_id","query":"sequence"})
    p2 = df[["protein_id_2", "text"]].rename(columns={"protein_id_2":"protein_id","text":"sequence"})
    proteins = pd.concat([p1, p2], ignore_index=True)

    # 检测同一ID是否出现多条不同序列
    nunique = proteins.groupby("protein_id")["sequence"].nunique()
    bad = nunique[nunique > 1]
    if len(bad) > 0:
        # 不直接中断：先输出 warning，再取第一条
        print(f"[WARN] {len(bad)} 个 protein_id 对应多条不同序列（将保留第一条）。示例：")
        print(bad.head(10))

    proteins_unique = proteins.drop_duplicates(subset=["protein_id"], keep="first")
    Path(args.proteins_tsv).parent.mkdir(parents=True, exist_ok=True)
    proteins_unique.to_csv(args.proteins_tsv, sep="\t", index=False)

    print("Done.")
    print("Processed pairs:", len(df))
    print("Unique proteins:", len(proteins_unique))

if __name__ == "__main__":
    main()
