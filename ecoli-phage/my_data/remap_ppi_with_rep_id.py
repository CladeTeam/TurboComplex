# #!/usr/bin/env python3
# """
# remap_ppi_with_rep_id.py

# 用法示例：
#     # 对 MITAB 文件：用 A_uniprot 和 B_uniprot 做映射
#     python remap_ppi_with_rep_id.py \
#         --mapping seq_id_mapping.tsv \
#         --input mitab1_ppi.tsv \
#         --output mitab1_ppi_with_rep.tsv \
#         --colA A_uniprot \
#         --colB B_uniprot

#     # 对 STRING 文件：用 protein1 / protein2 做映射
#     python remap_ppi_with_rep_id.py \
#         --mapping seq_id_mapping.tsv \
#         --input string_ppi.tsv \
#         --output string_ppi_with_rep.tsv \
#         --colA protein1 \
#         --colB protein2
# """

# import argparse
# import csv
# import sys


# def main():
#     parser = argparse.ArgumentParser(
#         description="根据 original_id -> rep_id 映射，给 PPI 表增加 rep_id 列。"
#     )
#     parser.add_argument(
#         "--mapping",
#         required=True,
#         help="由前一个脚本生成的 seq_id_mapping.tsv 文件。",
#     )
#     parser.add_argument(
#         "--input", required=True, help="输入 PPI 表（制表符分隔 TSV）。"
#     )
#     parser.add_argument(
#         "--output", required=True, help="输出 PPI 表路径（TSV）。"
#     )
#     parser.add_argument(
#         "--colA",
#         required=True,
#         help="PPI 表中表示 interactor A 的蛋白 ID 列名（必须能在 mapping 中找到）。",
#     )
#     parser.add_argument(
#         "--colB",
#         required=True,
#         help="PPI 表中表示 interactor B 的蛋白 ID 列名。",
#     )
#     args = parser.parse_args()

#     # 读取 original_id -> rep_id 映射
#     mapping = {}
#     with open(args.mapping, encoding="utf-8") as f:
#         reader = csv.DictReader(f, delimiter="\t")
#         if "original_id" not in reader.fieldnames or "rep_id" not in reader.fieldnames:
#             raise RuntimeError(
#                 f"映射文件 {args.mapping} 必须包含 'original_id' 和 'rep_id' 两列。"
#             )
#         for row in reader:
#             mapping[row["original_id"]] = row["rep_id"]

#     print(f"加载映射条目数: {len(mapping)}", file=sys.stderr)

#     missing_ids = set()

#     with open(args.input, encoding="utf-8") as fin, open(
#         args.output, "w", newline="", encoding="utf-8"
#     ) as fout:
#         reader = csv.DictReader(fin, delimiter="\t")
#         if args.colA not in reader.fieldnames or args.colB not in reader.fieldnames:
#             raise RuntimeError(
#                 f"输入 PPI 表中找不到列: {args.colA} 或 {args.colB}。实际列名: {reader.fieldnames}"
#             )

#         # 新增 rep_id 列名
#         colA_rep = args.colA + "_rep"
#         colB_rep = args.colB + "_rep"

#         fieldnames = list(reader.fieldnames)
#         if colA_rep not in fieldnames:
#             fieldnames.append(colA_rep)
#         if colB_rep not in fieldnames:
#             fieldnames.append(colB_rep)

#         writer = csv.DictWriter(fout, fieldnames=fieldnames, delimiter="\t")
#         writer.writeheader()

#         row_count = 0
#         for row in reader:
#             row_count += 1
#             ida = row.get(args.colA, "").strip()
#             idb = row.get(args.colB, "").strip()

#             repA = mapping.get(ida, "")
#             repB = mapping.get(idb, "")

#             if ida and not repA:
#                 missing_ids.add(ida)
#             if idb and not repB:
#                 missing_ids.add(idb)

#             row[colA_rep] = repA
#             row[colB_rep] = repB

#             writer.writerow(row)

#     print(f"处理 PPI 行数: {row_count}", file=sys.stderr)
#     if missing_ids:
#         example = sorted(missing_ids)[:10]
#         print(
#             f"WARNING: 有 {len(missing_ids)} 个 ID 在映射中找不到，例如: {example}",
#             file=sys.stderr,
#         )
#     print(f"输出写入: {args.output}", file=sys.stderr)


# if __name__ == "__main__":
#     main()


# #!/usr/bin/env python3
# """
# remap_ppi_with_rep_id.py

# 根据 original_id -> rep_id 映射，为 MITAB/STRING PPI 表增加 rep_id 列。

# MITAB 情况下：
#   - 你给出的两种表头都用 “ID(s) interactor A/B” 列；
#   - 本脚本会自动把 'uniprotkb:P0AFN2' 解析成 'P0AFN2'，
#     把 'L7P7R7' 这种裸 ID 原样使用。

# 用法示例（你的两种 MITAB）：
#     python remap_ppi_with_rep_id.py \
#         --mapping seq_id_mapping.tsv \
#         --input mitab1.tsv \
#         --output mitab1_with_rep.tsv \
#         --colA "ID(s) interactor A" \
#         --colB "ID(s) interactor B"

#     python remap_ppi_with_rep_id.py \
#         --mapping seq_id_mapping.tsv \
#         --input mitab2.tsv \
#         --output mitab2_with_rep.tsv \
#         --colA "ID(s) interactor A" \
#         --colB "ID(s) interactor B"

# STRING（如果有）：
#     假设列名是 protein1 / protein2，对应 FASTA 头里的 original_id
#     python remap_ppi_with_rep_id.py \
#         --mapping seq_id_mapping.tsv \
#         --input string_ppi.tsv \
#         --output string_ppi_with_rep.tsv \
#         --colA protein1 \
#         --colB protein2
# """

# import argparse
# import csv
# import re
# import sys


# UNIPROT_ACC_RE = re.compile(r"^[A-Z0-9]{5,10}$")


# def looks_like_uniprot_acc(s: str) -> bool:
#     """非常宽松地判断是不是一个 UniProt accession 形式（长度 5-10，大写+数字）。"""
#     return bool(UNIPROT_ACC_RE.match(s))


# def parse_mitab_id_cell(cell: str) -> str:
#     """
#     从 MITAB 的 'ID(s) interactor A/B' 这样的单元格里，抽取映射用的 original_id。

#     支持的情况：
#       - 'L7P7R7'
#       - 'uniprotkb:P0AFN2'
#       - 'uniprotkb:P23855|intact:EBI-1134561|uniprotkb:P0AFN2'（取第一个 uniprotkb: 的 accession）
#     """
#     if not cell:
#         return ""

#     cell = cell.strip().strip('"')
#     if not cell or cell == "-":
#         return ""

#     # 多 ID 用 '|' 分隔（MITAB 规范）
#     tokens = cell.split("|")

#     # 先优先找 uniprotkb:
#     for tok in tokens:
#         tok = tok.strip().strip('"')
#         if not tok:
#             continue
#         # 去掉括号后面的注释，比如 'uniprotkb:P0AFN2(some text)'
#         tok_no_annot = tok.split("(")[0].strip()

#         if ":" in tok_no_annot:
#             db, acc = tok_no_annot.split(":", 1)
#             db = db.lower()
#             acc = acc.strip()
#             if db == "uniprotkb" and looks_like_uniprot_acc(acc):
#                 return acc

#     # 如果没有明确的 uniprotkb，再尝试把 token 当作裸 accession
#     for tok in tokens:
#         tok = tok.strip().strip('"')
#         if not tok:
#             continue
#         # 去掉括号说明
#         tok_no_annot = tok.split("(")[0].strip()
#         # 裸 ID 情况：例如 'L7P7R7'
#         if ":" not in tok_no_annot and looks_like_uniprot_acc(tok_no_annot):
#             return tok_no_annot

#     # 实在找不到，就返回第一个 token 的主体（可能不是 UniProt，用于 STRING 或其它自定义 ID）
#     first_tok = tokens[0].strip().strip('"')
#     first_tok = first_tok.split("(")[0].strip()
#     return first_tok


# def decide_id_from_cell(cell: str, column_name: str) -> str:
#     """
#     根据列名判断如何解析该单元格的 ID：
#       - 如果列名里带 'interactor'，按 MITAB 规则解析；
#       - 否则（例如 STRING 的 protein1/protein2），直接去掉空白返回。
#     """
#     if "interactor" in column_name.lower():
#         return parse_mitab_id_cell(cell)
#     else:
#         # 非 MITAB 列名，视为原始 ID，直接 strip 即可
#         return (cell or "").strip()


# def main():
#     parser = argparse.ArgumentParser(
#         description="根据 original_id -> rep_id 映射，为 PPI 表增加 rep_id 列"
#     )
#     parser.add_argument(
#         "--mapping",
#         required=True,
#         help="由 build_seq_rep_mapping.py 生成的 seq_id_mapping.tsv 文件。",
#     )
#     parser.add_argument(
#         "--input", required=True, help="输入 PPI 表（制表符分隔的 TSV）。"
#     )
#     parser.add_argument(
#         "--output", required=True, help="输出 PPI 表路径（TSV）。"
#     )
#     parser.add_argument(
#         "--colA",
#         required=True,
#         help="表示 interactor A 的蛋白 ID 列名（MITAB 可用 'ID(s) interactor A'）。",
#     )
#     parser.add_argument(
#         "--colB",
#         required=True,
#         help="表示 interactor B 的蛋白 ID 列名。",
#     )
#     args = parser.parse_args()

#     # 1. 加载 original_id -> rep_id 映射
#     mapping = {}
#     with open(args.mapping, encoding="utf-8") as f:
#         reader = csv.DictReader(f, delimiter="\t")
#         if "original_id" not in reader.fieldnames or "rep_id" not in reader.fieldnames:
#             raise RuntimeError(
#                 f"映射文件 {args.mapping} 必须包含 'original_id' 和 'rep_id' 两列。"
#             )
#         for row in reader:
#             oid = row["original_id"].strip()
#             rid = row["rep_id"].strip()
#             if oid:
#                 mapping[oid] = rid

#     print(f"加载映射条目数: {len(mapping)}", file=sys.stderr)

#     # 2. 处理 PPI 表
#     missing_ids = set()

#     with open(args.input, encoding="utf-8") as fin, open(
#         args.output, "w", newline="", encoding="utf-8"
#     ) as fout:
#         reader = csv.DictReader(fin, delimiter="\t")
#         # 注意：如果表头中有重复列名，DictReader 会保留最后一个同名列
#         if args.colA not in reader.fieldnames or args.colB not in reader.fieldnames:
#             raise RuntimeError(
#                 f"输入 PPI 表中找不到列: {args.colA} 或 {args.colB}。实际列名: {reader.fieldnames}"
#             )

#         colA_rep = args.colA + "_rep"
#         colB_rep = args.colB + "_rep"

#         fieldnames = list(reader.fieldnames)
#         if colA_rep not in fieldnames:
#             fieldnames.append(colA_rep)
#         if colB_rep not in fieldnames:
#             fieldnames.append(colB_rep)

#         writer = csv.DictWriter(fout, fieldnames=fieldnames, delimiter="\t")
#         writer.writeheader()

#         row_count = 0
#         for row in reader:
#             row_count += 1
#             rawA = row.get(args.colA, "")
#             rawB = row.get(args.colB, "")

#             # 根据列名自动选择解析方式（MITAB vs 普通 ID）
#             ida = decide_id_from_cell(rawA, args.colA)
#             idb = decide_id_from_cell(rawB, args.colB)

#             repA = mapping.get(ida, "")
#             repB = mapping.get(idb, "")

#             if ida and not repA:
#                 missing_ids.add(ida)
#             if idb and not repB:
#                 missing_ids.add(idb)

#             row[colA_rep] = repA
#             row[colB_rep] = repB

#             writer.writerow(row)

#     print(f"处理 PPI 行数: {row_count}", file=sys.stderr)
#     if missing_ids:
#         example = sorted(missing_ids)[:10]
#         print(
#             f"WARNING: 有 {len(missing_ids)} 个 ID 在映射中找不到，例如: {example}",
#             file=sys.stderr,
#         )
#     print(f"输出写入: {args.output}", file=sys.stderr)


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""
remap_ppi_with_rep_id_fixed.py

修复版本：支持重复列名的 MITAB 格式 PPI 表。

注意：你的表头有重复的列名，本脚本会：
1. 识别并处理重复列名
2. 默认使用第一对出现的 ID(s) interactor A/B（通常是主ID）
3. 可选地使用第二对（Alt IDs）
"""

import argparse
import csv
import re
import sys
from collections import defaultdict


UNIPROT_ACC_RE = re.compile(r"^[A-Z0-9]{5,10}$")


def looks_like_uniprot_acc(s: str) -> bool:
    """非常宽松地判断是不是一个 UniProt accession 形式（长度 5-10，大写+数字）。"""
    return bool(UNIPROT_ACC_RE.match(s))


def parse_mitab_id_cell(cell: str) -> str:
    """
    从 MITAB 的 'ID(s) interactor A/B' 这样的单元格里，抽取映射用的 original_id。

    支持的情况：
      - 'L7P7R7'
      - 'uniprotkb:P0AFN2'
      - 'uniprotkb:P23855|intact:EBI-1134561|uniprotkb:P0AFN2'（取第一个 uniprotkb: 的 accession）
    """
    if not cell:
        return ""

    cell = cell.strip().strip('"')
    if not cell or cell == "-":
        return ""

    # 多 ID 用 '|' 分隔（MITAB 规范）
    tokens = cell.split("|")

    # 先优先找 uniprotkb:
    for tok in tokens:
        tok = tok.strip().strip('"')
        if not tok:
            continue
        # 去掉括号后面的注释，比如 'uniprotkb:P0AFN2(some text)'
        tok_no_annot = tok.split("(")[0].strip()

        if ":" in tok_no_annot:
            db, acc = tok_no_annot.split(":", 1)
            db = db.lower()
            acc = acc.strip()
            if db == "uniprotkb" and looks_like_uniprot_acc(acc):
                return acc

    # 如果没有明确的 uniprotkb，再尝试把 token 当作裸 accession
    for tok in tokens:
        tok = tok.strip().strip('"')
        if not tok:
            continue
        # 去掉括号说明
        tok_no_annot = tok.split("(")[0].strip()
        # 裸 ID 情况：例如 'L7P7R7'
        if ":" not in tok_no_annot and looks_like_uniprot_acc(tok_no_annot):
            return tok_no_annot

    # 实在找不到，就返回第一个 token 的主体
    first_tok = tokens[0].strip().strip('"')
    first_tok = first_tok.split("(")[0].strip()
    return first_tok


def get_column_indices(headers):
    """
    处理重复列名，返回列名到索引列表的映射。
    例如：{
        'ID(s) interactor A': [0, 2],
        'ID(s) interactor B': [1, 3],
        ...
    }
    """
    col_indices = defaultdict(list)
    for idx, header in enumerate(headers):
        col_indices[header].append(idx)
    return col_indices


def main():
    parser = argparse.ArgumentParser(
        description="根据 original_id -> rep_id 映射，为 PPI 表增加 rep_id 列（支持重复列名）"
    )
    parser.add_argument(
        "--mapping",
        required=True,
        help="由 build_seq_rep_mapping.py 生成的 seq_id_mapping.tsv 文件。",
    )
    parser.add_argument(
        "--input", required=True, help="输入 PPI 表（制表符分隔的 TSV）。"
    )
    parser.add_argument(
        "--output", required=True, help="输出 PPI 表路径（TSV）。"
    )
    parser.add_argument(
        "--colA",
        required=True,
        help="表示 interactor A 的蛋白 ID 列名（MITAB 可用 'ID(s) interactor A'）。",
    )
    parser.add_argument(
        "--colB",
        required=True,
        help="表示 interactor B 的蛋白 ID 列名。",
    )
    parser.add_argument(
        "--use-first",
        action="store_true",
        default=True,
        help="使用第一对出现的列（默认）。如果有重复列名，第一对通常是主ID。",
    )
    parser.add_argument(
        "--use-second",
        action="store_true",
        help="使用第二对出现的列。如果有重复列名，第二对通常是备用ID。",
    )
    args = parser.parse_args()

    # 如果同时指定了 --use-first 和 --use-second，需要明确处理
    if args.use_second:
        args.use_first = False  # 优先使用第二对

    # 1. 加载 original_id -> rep_id 映射
    mapping = {}
    with open(args.mapping, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if "original_id" not in reader.fieldnames or "rep_id" not in reader.fieldnames:
            raise RuntimeError(
                f"映射文件 {args.mapping} 必须包含 'original_id' 和 'rep_id' 两列。"
            )
        for row in reader:
            oid = row["original_id"].strip()
            rid = row["rep_id"].strip()
            if oid:
                mapping[oid] = rid

    print(f"加载映射条目数: {len(mapping)}", file=sys.stderr)

    # 2. 处理 PPI 表
    missing_ids = set()

    with open(args.input, encoding="utf-8") as fin, open(
        args.output, "w", newline="", encoding="utf-8"
    ) as fout:
        # 首先读取第一行获取表头
        reader = csv.reader(fin, delimiter="\t")
        headers = next(reader)

        # 分析列名和索引
        col_indices = get_column_indices(headers)

        # 检查请求的列是否存在
        if args.colA not in col_indices:
            raise RuntimeError(
                f"输入 PPI 表中找不到列: {args.colA}。实际列名: {set(headers)}"
            )
        if args.colB not in col_indices:
            raise RuntimeError(
                f"输入 PPI 表中找不到列: {args.colB}。实际列名: {set(headers)}"
            )

        # 确定使用哪一对列
        colA_indices = col_indices[args.colA]
        colB_indices = col_indices[args.colB]

        if len(colA_indices) > 1 or len(colB_indices) > 1:
            print(f"注意：列名 '{args.colA}' 出现了 {len(colA_indices)} 次", file=sys.stderr)
            print(f"注意：列名 '{args.colB}' 出现了 {len(colB_indices)} 次", file=sys.stderr)

            if args.use_second and len(colA_indices) > 1 and len(colB_indices) > 1:
                colA_idx = colA_indices[1]  # 使用第二个
                colB_idx = colB_indices[1]  # 使用第二个
                print("使用第二对ID列（通常是备用ID）", file=sys.stderr)
            else:
                colA_idx = colA_indices[0]  # 使用第一个
                colB_idx = colB_indices[0]  # 使用第一个
                if not args.use_first:
                    print("使用第一对ID列（默认）", file=sys.stderr)
        else:
            colA_idx = colA_indices[0]
            colB_idx = colB_indices[0]

        print(f"使用列索引 - {args.colA}: {colA_idx}, {args.colB}: {colB_idx}", file=sys.stderr)

        # 准备输出
        colA_rep = args.colA + "_rep"
        colB_rep = args.colB + "_rep"

        # 写入表头
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow(headers + [colA_rep, colB_rep])

        row_count = 0
        for row in reader:
            row_count += 1

            # 确保行有足够的列
            if len(row) <= max(colA_idx, colB_idx):
                print(f"警告：第 {row_count} 行列数不足，跳过", file=sys.stderr)
                continue

            rawA = row[colA_idx]
            rawB = row[colB_idx]

            # 解析 ID（根据列名自动判断 MITAB 格式）
            if "interactor" in args.colA.lower():
                ida = parse_mitab_id_cell(rawA)
            else:
                ida = (rawA or "").strip()

            if "interactor" in args.colB.lower():
                idb = parse_mitab_id_cell(rawB)
            else:
                idb = (rawB or "").strip()

            repA = mapping.get(ida, "")
            repB = mapping.get(idb, "")

            if ida and not repA:
                missing_ids.add(ida)
            if idb and not repB:
                missing_ids.add(idb)

            # 写入新行（包括原始的重复列）
            writer.writerow(row + [repA, repB])

    print(f"处理 PPI 行数: {row_count}", file=sys.stderr)
    if missing_ids:
        example = sorted(missing_ids)[:10]
        print(
            f"WARNING: 有 {len(missing_ids)} 个 ID 在映射中找不到，例如: {example}",
            file=sys.stderr,
        )
    print(f"输出写入: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
