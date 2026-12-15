#!/usr/bin/env python3
"""
merge_representative_interactions.py

把多个已经带有 rep ID 的 PPI TSV 文件合并为一个
无向、去重的网络文件，只保留列：
  A_rep    B_rep    label    score

支持每个文件 rep 列名不一样的情况，例如：
  - MITAB:  ID(s) interactor A_rep / ID(s) interactor B_rep
  - STRING: protein1_rep / protein2_rep

用法示例：

    python merge_representative_interactions.py \
        --output merged_ppi.tsv \
        --arep-cols "ID(s) interactor A_rep,protein1_rep" \
        --brep-cols "ID(s) interactor B_rep,protein2_rep" \
        ./IPMS/rem_phage_ecoli_processed.tsv \
        ./IPMS/my_data/IntAct/rem_ecoli_ecoli_processed.tsv
"""

import argparse
import csv
import re
import sys
from typing import Dict, List, Tuple, Optional


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "合并多个带 rep ID 的 PPI 文件，生成无向去重网络 (A_rep,B_rep,label,score)，"
            "支持不同文件中 rep 列名不同。"
        )
    )
    p.add_argument(
        "--output",
        required=True,
        help="输出 TSV 文件路径（只包含 A_rep, B_rep, label, score 四列）。",
    )
    p.add_argument(
        "--arep-cols",
        required=True,
        help=(
            "候选的 A 端 rep 列名，逗号分隔。"
            "脚本会在每个文件的表头中按顺序查找第一个存在的列。"
            '例如："ID(s) interactor A_rep,protein1_rep,A_rep"'
        ),
    )
    p.add_argument(
        "--brep-cols",
        required=True,
        help=(
            "候选的 B 端 rep 列名，逗号分隔。"
            "脚本会在每个文件的表头中按顺序查找第一个存在的列。"
            '例如："ID(s) interactor B_rep,protein2_rep,B_rep"'
        ),
    )
    p.add_argument(
        "--score-cols",
        help=(
            "可选：按优先级顺序给出可能的得分列名，逗号分隔。"
            "例如：miscore,combined_score,score,\"Confidence value(s)\" "
            "默认使用：miscore,combined_score,score,Confidence value(s)"
        ),
    )
    p.add_argument(
        "inputs",
        nargs="+",
        help="待合并的 PPI TSV 文件路径（可以多个）。",
    )
    return p.parse_args()


NUM_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")

def extract_first_numeric(s: str) -> Optional[float]:
    """
    从字符串中提取第一个数字（整数或小数），例如：
      'intact-miscore:0.44'      -> 0.44
      '800|text'                 -> 800
      'a:0.3|b:0.2'              -> 0.3
    如果找不到数字，返回 None。
    """
    if not s:
        return None
    m = NUM_PATTERN.search(s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def detect_file_score_cols(
    header: List[str], score_candidates: List[str]
) -> Tuple[List[str], Dict[str, int]]:
    """
    在当前文件的列名中，按 score_candidates 的顺序寻找实际存在的得分列。
    返回：
      - file_score_cols: 实际存在的得分列名列表（已按优先级排序）
      - col_priority:    列名 -> 全局优先级索引（score_candidates 的下标）
    """
    file_score_cols: List[str] = []
    col_priority: Dict[str, int] = {}

    lower_to_real = {col.lower(): col for col in header}

    for idx, cand in enumerate(score_candidates):
        cand_lower = cand.lower()
        if cand_lower in lower_to_real:
            real_name = lower_to_real[cand_lower]
            file_score_cols.append(real_name)
            col_priority[real_name] = idx

    return file_score_cols, col_priority


def get_row_score(
    row: Dict[str, str],
    file_score_cols: List[str],
    col_priority: Dict[str, int],
) -> Tuple[Optional[float], Optional[int]]:
    """
    从一行中抽取得分：
      - 按 file_score_cols 顺序依次尝试；
      - 返回 (score数值, 优先级索引)；
      - 如果没有任何得分，返回 (None, None)。
    """
    for col in file_score_cols:
        val = (row.get(col, "") or "").strip()
        if not val or val == "-":
            continue
        score = extract_first_numeric(val)
        if score is not None:
            return score, col_priority[col]
    return None, None


def choose_rep_cols_for_file(
    header: List[str], arep_candidates: List[str], brep_candidates: List[str], path: str
) -> Tuple[str, str]:
    """
    在给定表头中，根据候选列表，为当前文件选择实际使用的 A_rep 列和 B_rep 列。
    匹配规则：大小写不敏感，按候选顺序选第一个存在的列。
    """
    lower_to_real = {col.lower(): col for col in header}

    def pick(candidates: List[str], side: str) -> str:
        for cand in candidates:
            key = cand.lower()
            if key in lower_to_real:
                return lower_to_real[key]
        raise RuntimeError(
            f"文件 {path} 中找不到任何候选的 {side} rep 列。"
            f" 候选列表: {candidates}；实际列名: {header}"
        )

    arep_col = pick(arep_candidates, "A")
    brep_col = pick(brep_candidates, "B")
    return arep_col, brep_col


def main():
    args = parse_args()

    # 解析候选 rep 列名
    arep_candidates = [x.strip() for x in args.arep_cols.split(",") if x.strip()]
    brep_candidates = [x.strip() for x in args.brep_cols.split(",") if x.strip()]

    print("A_rep 候选列名(按优先级顺序):", arep_candidates, file=sys.stderr)
    print("B_rep 候选列名(按优先级顺序):", brep_candidates, file=sys.stderr)

    # 得分列优先级（可以通过参数覆盖）
    if args.score_cols:
        score_candidates = [x.strip() for x in args.score_cols.split(",") if x.strip()]
    else:
        # 默认优先级：miscore > combined_score > score > Confidence value(s)
        score_candidates = ["miscore", "combined_score", "score", "Confidence value(s)"]

    print("得分列候选（优先级从高到低）:", score_candidates, file=sys.stderr)

    # key: (A_rep, B_rep)  (按字典序排序后的无向边)
    # value: dict(score=<float或None>, priority=<int或None>)
    edges: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}

    total_rows = 0
    used_rows = 0

    for path in args.inputs:
        print(f"Processing input: {path}", file=sys.stderr)
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            header = reader.fieldnames
            if header is None:
                raise RuntimeError(f"文件 {path} 似乎没有表头行。")

            # 为当前文件选出实际使用的 rep 列名
            arep_col, brep_col = choose_rep_cols_for_file(
                header, arep_candidates, brep_candidates, path
            )
            print(
                f"  使用 rep 列: A -> '{arep_col}', B -> '{brep_col}'",
                file=sys.stderr,
            )

            # 检测本文件中的 score 列
            file_score_cols, col_priority = detect_file_score_cols(
                header, score_candidates
            )
            if file_score_cols:
                print(
                    f"  检测到得分列: {file_score_cols} (按优先级排列)",
                    file=sys.stderr,
                )
            else:
                print(
                    "  WARNING: 此文件中未检测到任何候选得分列，将不从该文件读取 score。",
                    file=sys.stderr,
                )

            for row in reader:
                total_rows += 1
                a = (row.get(arep_col, "") or "").strip()
                b = (row.get(brep_col, "") or "").strip()

                # 去掉 rep 为空的行
                if not a or not b:
                    continue

                used_rows += 1

                # 无向边：排序
                if a <= b:
                    key = (a, b)
                else:
                    key = (b, a)

                score, prio = get_row_score(row, file_score_cols, col_priority)

                # 如果之前没见过这条边，直接加入
                if key not in edges:
                    edges[key] = {"score": score, "priority": prio}
                else:
                    # 已经存在：根据优先级和数值更新
                    cur = edges[key]
                    cur_score = cur["score"]
                    cur_prio = cur["priority"]

                    if prio is None:
                        # 当前行没有可用 score，忽略
                        continue

                    if cur_prio is None:
                        # 之前没有 score，这次有，直接用
                        edges[key] = {"score": score, "priority": prio}
                        continue

                    # 优先级更高（数值更小表示优先级更高）
                    if prio < cur_prio:
                        edges[key] = {"score": score, "priority": prio}
                    elif prio == cur_prio:
                        # 同一种得分类型：取最大值
                        if score is not None and (cur_score is None or score > cur_score):
                            edges[key]["score"] = score
                        # priority 不变

    print(f"总读取行数: {total_rows}", file=sys.stderr)
    print(f"有效(非空 rep)行数: {used_rows}", file=sys.stderr)
    print(f"去重后边数(无向): {len(edges)}", file=sys.stderr)

    # 输出结果：A_rep, B_rep, label, score
    with open(args.output, "w", newline="", encoding="utf-8") as fo:
        fieldnames = ["A_rep", "B_rep", "label", "score"]
        writer = csv.DictWriter(fo, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()

        for (a, b), info in sorted(edges.items()):
            score = info["score"]
            if score is None:
                score_str = ""
            else:
                # 简单格式化，避免过长
                score_str = f"{score:.6g}"

            writer.writerow(
                {
                    "A_rep": a,
                    "B_rep": b,
                    "label": 1,
                    "score": score_str,
                }
            )

    print(f"输出写入: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
