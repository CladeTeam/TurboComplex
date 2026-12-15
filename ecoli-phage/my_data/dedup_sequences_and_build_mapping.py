# #!/usr/bin/env python3
# """
# dedup_sequences_and_build_mapping.py

# 用法示例：
#     python dedup_sequences_and_build_mapping.py \
#         fasta1.fasta fasta2.fasta string_proteins.fasta \
#         --mapping-out seq_id_mapping.tsv \
#         --repseq-out rep_sequences.fasta
# """

# import argparse
# import csv
# import hashlib
# import os
# import re
# import sys


# def parse_fasta(path):
#     """简单 FASTA 解析器，逐条返回 (header, sequence)。"""
#     header = None
#     seq_lines = []
#     with open(path, encoding="utf-8") as fh:
#         for line in fh:
#             line = line.strip()
#             if not line:
#                 continue
#             if line.startswith(">"):
#                 if header is not None:
#                     yield header, "".join(seq_lines)
#                 header = line[1:].strip()
#                 seq_lines = []
#             else:
#                 seq_lines.append(line)
#     if header is not None:
#         yield header, "".join(seq_lines)


# def clean_seq(seq):
#     """只保留字母并大写，去掉空格、数字、* 等异常符号。"""
#     seq = re.sub(r"[^A-Za-z]", "", seq)
#     return seq.upper()


# def extract_original_id(header):
#     """
#     从 FASTA 头部字符串中抽取原始蛋白 ID。

#     默认策略：
#     - 取第一个空格之前的 token；
#     - 如果是 UniProt 风格 'sp|P0A7V8|xxx'，取中间的 accession 'P0A7V8'；
#     - 否则原样返回。
#     """
#     token = header.split()[0]
#     if "|" in token:
#         parts = token.split("|")
#         # UniProt 常见格式：db|ACCESSION|NAME
#         if len(parts) >= 2 and parts[1]:
#             return parts[1]
#     return token


# def main():
#     parser = argparse.ArgumentParser(
#         description="根据序列指纹(100%相同)生成 original_id -> rep_id 映射"
#     )
#     parser.add_argument(
#         "fastas", nargs="+", help="输入的 FASTA 文件路径，可以多个。"
#     )
#     parser.add_argument(
#         "--mapping-out",
#         required=True,
#         help="输出 TSV 映射文件路径：original_id -> rep_id",
#     )
#     parser.add_argument(
#         "--repseq-out",
#         required=False,
#         help="可选：输出代表序列 FASTA 文件（每个 rep_id 一条）。",
#     )
#     args = parser.parse_args()

#     # 序列 hash -> (rep_id, 序列)
#     seq_hash_to_rep = {}
#     # 原始 ID -> rep_id
#     original_to_rep = {}

#     rep_counter = 0

#     for path in args.fastas:
#         if not os.path.isfile(path):
#             print(f"WARNING: FASTA 文件不存在: {path}", file=sys.stderr)
#             continue

#         print(f"Processing FASTA: {path}", file=sys.stderr)
#         for header, seq_raw in parse_fasta(path):
#             seq = clean_seq(seq_raw)
#             if not seq:
#                 continue

#             original_id = extract_original_id(header)
#             # 你可以在这里加入 taxid 作为 key 的一部分：
#             # 例如 key = f"{taxid}:{md5(seq)}"，以避免跨物种合并。
#             h = hashlib.md5(seq.encode("utf-8")).hexdigest()

#             if h not in seq_hash_to_rep:
#                 rep_counter += 1
#                 rep_id = f"S{rep_counter:07d}"  # S0000001, S0000002, ...
#                 seq_hash_to_rep[h] = (rep_id, seq)
#             else:
#                 rep_id = seq_hash_to_rep[h][0]

#             # 记录 original_id -> rep_id 映射
#             if original_id in original_to_rep:
#                 if original_to_rep[original_id] != rep_id:
#                     # 同一个 original_id 对应到不同序列（不同 hash）
#                     print(
#                         f"WARNING: original_id {original_id} 映射到多个 rep_id："
#                         f"{original_to_rep[original_id]} vs {rep_id}",
#                         file=sys.stderr,
#                     )
#             else:
#                 original_to_rep[original_id] = rep_id

#     print(f"总共唯一序列数: {len(seq_hash_to_rep)}", file=sys.stderr)
#     print(f"总共原始 ID 数: {len(original_to_rep)}", file=sys.stderr)

#     # 写出 original_id -> rep_id 映射
#     with open(args.mapping_out, "w", newline="", encoding="utf-8") as out:
#         writer = csv.writer(out, delimiter="\t")
#         writer.writerow(["original_id", "rep_id"])
#         for original_id, rep_id in sorted(original_to_rep.items()):
#             writer.writerow([original_id, rep_id])

#     print(f"映射写入: {args.mapping_out}", file=sys.stderr)

#     # 可选：输出代表序列 FASTA
#     if args.repseq_out:
#         with open(args.repseq_out, "w", encoding="utf-8") as out_fa:
#             for h, (rep_id, seq) in seq_hash_to_rep.items():
#                 out_fa.write(f">{rep_id}\n")
#                 for i in range(0, len(seq), 60):
#                     out_fa.write(seq[i : i + 60] + "\n")
#         print(f"代表序列写入: {args.repseq_out}", file=sys.stderr)


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""
build_seq_rep_mapping.py

根据多个 FASTA 文件，按照“序列 100% 相同”生成：
  - original_id -> rep_id 映射（多对一）
  - 可选：每个 rep_id 对应的一条代表序列 FASTA

用法示例：
    python build_seq_rep_mapping.py \
        mitab1_proteins.fasta \
        mitab2_proteins.fasta \
        mitab3_proteins.fasta \
        mitab4_proteins.fasta \
        string_proteins.fasta \
        --mapping-out seq_id_mapping.tsv \
        --repseq-out rep_sequences.fasta
"""

import argparse
import csv
import hashlib
import os
import re
import sys


def parse_fasta(path):
    """简单 FASTA 解析器，逐条返回 (header, sequence)。"""
    header = None
    seq_lines = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_lines)
                header = line[1:].strip()
                seq_lines = []
            else:
                seq_lines.append(line)
    if header is not None:
        yield header, "".join(seq_lines)


def clean_seq(seq: str) -> str:
    """只保留字母并大写，去掉空格、数字、* 等异常字符。"""
    seq = re.sub(r"[^A-Za-z]", "", seq)
    return seq.upper()


def extract_original_id_from_header(header: str) -> str:
    """
    从 FASTA 头中抽取 original_id。
    默认策略：
      - 取第一个空格前的 token；
      - 如果 token 形如 'sp|P0AFN2|xxx'，取中间的 'P0AFN2'；
      - 否则原样返回。
    """
    token = header.split()[0]
    if "|" in token:
        parts = token.split("|")
        # UniProt 常见格式：db|ACCESSION|NAME
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return token


def main():
    parser = argparse.ArgumentParser(
        description="根据序列指纹(100%相同)生成 original_id -> rep_id 映射（多 ID 共享一个 rep_id）"
    )
    parser.add_argument(
        "fastas", nargs="+", help="输入的 FASTA 文件路径，可以多个。"
    )
    parser.add_argument(
        "--mapping-out",
        required=True,
        help="输出 TSV 映射文件路径：original_id -> rep_id",
    )
    parser.add_argument(
        "--repseq-out",
        required=False,
        help="可选：输出代表序列 FASTA 文件（每个 rep_id 一条）。",
    )
    args = parser.parse_args()

    # 序列指纹 -> rep_id
    seq_hash_to_rep = {}
    # rep_id -> 序列（为了可选输出代表序列）
    rep_to_seq = {}
    # original_id -> rep_id（允许多个 original_id 指向同一 rep_id）
    original_to_rep = {}

    rep_counter = 0

    for path in args.fastas:
        if not os.path.isfile(path):
            print(f"WARNING: FASTA 文件不存在: {path}", file=sys.stderr)
            continue

        print(f"Processing FASTA: {path}", file=sys.stderr)
        for header, seq_raw in parse_fasta(path):
            seq = clean_seq(seq_raw)
            if not seq:
                continue

            original_id = extract_original_id_from_header(header)
            seq_hash = hashlib.md5(seq.encode("utf-8")).hexdigest()

            # 1. 先确定这个序列用哪个 rep_id
            if seq_hash not in seq_hash_to_rep:
                rep_counter += 1
                rep_id = f"S{rep_counter:07d}"  # S0000001, S0000002, ...
                seq_hash_to_rep[seq_hash] = rep_id
                rep_to_seq[rep_id] = seq
            else:
                rep_id = seq_hash_to_rep[seq_hash]

            # 2. 再将 original_id -> rep_id 映射（允许多个 original_id 映射到同一个 rep_id）
            if original_id in original_to_rep:
                # 这里理论上如果同一个 original_id 对应不同序列，会出现冲突
                # 正常情况下不应该发生，发生时只提示一下
                if original_to_rep[original_id] != rep_id:
                    print(
                        f"WARNING: original_id {original_id} 对应多个不同序列："
                        f"{original_to_rep[original_id]} vs {rep_id}",
                        file=sys.stderr,
                    )
            else:
                original_to_rep[original_id] = rep_id

    print(f"唯一序列数(=rep_id数): {len(rep_to_seq)}", file=sys.stderr)
    print(f"original_id 总数: {len(original_to_rep)}", file=sys.stderr)

    # 写出 original_id -> rep_id 映射
    with open(args.mapping_out, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["original_id", "rep_id"])
        for original_id, rep_id in sorted(original_to_rep.items()):
            writer.writerow([original_id, rep_id])

    print(f"映射写入: {args.mapping_out}", file=sys.stderr)

    # 可选：输出每个 rep_id 的代表序列
    if args.repseq_out:
        with open(args.repseq_out, "w", encoding="utf-8") as out_fa:
            for rep_id, seq in rep_to_seq.items():
                out_fa.write(f">{rep_id}\n")
                for i in range(0, len(seq), 60):
                    out_fa.write(seq[i : i + 60] + "\n")
        print(f"代表序列写入: {args.repseq_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
