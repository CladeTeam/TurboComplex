#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
node_split_neg_by_species.py

从多个 processed PPI TSV（已包含 *_rep）中：
1) 合并所有正样本边（无向去重），抽取 score（支持不同列名/格式）；
2) 推断节点物种类型（phage / ecoli / bacteria）并给每条边赋 edge_type：
     - ecoli-ecoli
     - phage-phage
     - phage-bacteria
   其他类型记为 other（默认不进入训练数据，但会统计）
3) node-level split（节点不重叠；对每个节点类别分层划分以保证覆盖）
4) 在每个 split 内、按 edge_type 分别生成负样本：
     - 不遍历所有可能非边，只用随机采样；
     - 尽量均匀覆盖节点：先保证每个节点至少参与一条负边（可行时）；
     - 采样时避开“全局所有正样本”。
5) 输出：
   - out_dir/train.tsv, val.tsv, test.tsv  (A_rep, B_rep, label, score, edge_type)
   - out_dir/train_ecoli-ecoli.tsv 等三类文件（每个 split 三份）
   - out_dir/stats.tsv 统计每个 split / edge_type 的正负样本数

用法示例：
python node_split_neg_by_species.py \
  --out-dir ./ecoli-phage/splits_node_level_species \
  --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 \
  --neg-pos-ratio 1.0 \
  --seed 42 \
  ./ecoli-phage/rem_phage_ecoli_processed.tsv \
  ./ecoli-phage/my_data/IntAct/rem_ecoli_ecoli_processed.tsv \
  # ... 继续追加更多 processed.tsv
"""

import argparse
import csv
import os
import random
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

Edge = Tuple[str, str]  # (u, v) with u < v


# -------------------------
# 通用工具
# -------------------------

NUM_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")

def extract_first_numeric(s: str) -> Optional[float]:
    """从字符串中提取第一个数字（整数/小数），找不到返回 None。"""
    if not s:
        return None
    m = NUM_PATTERN.search(s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def canonical_edge(a: str, b: str) -> Edge:
    """无向边标准化 (min,max)。"""
    return (a, b) if a <= b else (b, a)


def pick_first_existing_col(header: List[str], candidates: List[str]) -> Optional[str]:
    """大小写不敏感地按 candidates 顺序选第一个存在于 header 的列名，找不到返回 None。"""
    lower_to_real = {c.lower(): c for c in header}
    for cand in candidates:
        key = cand.strip().lower()
        if key in lower_to_real:
            return lower_to_real[key]
    return None


# -------------------------
# 参数与列名候选
# -------------------------

DEFAULT_AREP_COLS = [
    "A_rep",
    "ID(s) interactor A_rep",
    "protein1_rep",
]
DEFAULT_BREP_COLS = [
    "B_rep",
    "ID(s) interactor B_rep",
    "protein2_rep",
]

# 节点类型字段候选（A/B 两端）
TYPE_A_COLS = ["type_A", "type a", "A_type"]
TYPE_B_COLS = ["type_B", "type b", "B_type"]

IS_ECOLI_A_COLS = ["is_ecoli_A", "is_ecoli a"]
IS_ECOLI_B_COLS = ["is_ecoli_B", "is_ecoli b"]
IS_PHAGE_A_COLS = ["is_phage_A", "is_phage a"]
IS_PHAGE_B_COLS = ["is_phage_B", "is_phage b"]

# 得分列优先级：越靠前优先级越高
DEFAULT_SCORE_COLS = [
    "miscore",
    "combined_score",
    "score",
    "Confidence value(s)",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Node-level split + 按物种边类型生成负样本（均匀采样，避开全局正样本）"
    )
    p.add_argument("--out-dir", required=True, help="输出目录。")
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--neg-pos-ratio", type=float, default=1.0, help="每个 split 内负/正比例。")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--arep-cols",
        default=",".join(DEFAULT_AREP_COLS),
        help="A_rep 列名候选（逗号分隔），逐文件匹配。",
    )
    p.add_argument(
        "--brep-cols",
        default=",".join(DEFAULT_BREP_COLS),
        help="B_rep 列名候选（逗号分隔），逐文件匹配。",
    )
    p.add_argument(
        "--score-cols",
        default=",".join(DEFAULT_SCORE_COLS),
        help="score 列名候选（逗号分隔），按顺序表示优先级。",
    )
    p.add_argument(
        "--include-other-edge-types",
        action="store_true",
        help="若启用，则把 edge_type=other 的正样本也纳入划分与输出；否则仅三类。",
    )
    p.add_argument("inputs", nargs="+", help="多个 processed TSV 文件路径。")
    return p.parse_args()


# -------------------------
# 物种/类型推断
# -------------------------

def normalize_node_class(
    is_phage: Optional[str],
    is_ecoli: Optional[str],
    type_str: Optional[str],
) -> str:
    """
    将节点归为三类：phage / ecoli / bacteria
    优先级：phage > ecoli > bacteria
    """
    # 先看显式布尔字段
    if is_phage is not None and is_phage.strip() != "":
        v = is_phage.strip().lower()
        if v in {"1", "true", "t", "yes", "y"}:
            return "phage"
    if is_ecoli is not None and is_ecoli.strip() != "":
        v = is_ecoli.strip().lower()
        if v in {"1", "true", "t", "yes", "y"}:
            return "ecoli"

    # 再看 type_* 字段
    if type_str:
        t = type_str.strip().lower()
        if "phage" in t:
            return "phage"
        if "ecoli" in t or "e. coli" in t or "k12" in t:
            return "ecoli"
        # 其他都视为细菌（包括你之前用的 other）
        return "bacteria"

    # 默认归入 bacteria（更符合你的三分类需求）
    return "bacteria"


def merge_node_class(old: Optional[str], new: str) -> str:
    """
    同一 rep_id 在不同来源可能出现不同 type，做一个保守合并：
    优先级 phage > ecoli > bacteria
    """
    if old is None:
        return new
    priority = {"phage": 3, "ecoli": 2, "bacteria": 1}
    return new if priority.get(new, 0) > priority.get(old, 0) else old


def edge_type_from_classes(ca: str, cb: str) -> str:
    """根据两端节点类别生成边类型。"""
    if ca == "ecoli" and cb == "ecoli":
        return "ecoli-ecoli"
    if ca == "phage" and cb == "phage":
        return "phage-phage"
    if (ca == "phage" and cb in {"ecoli", "bacteria"}) or (cb == "phage" and ca in {"ecoli", "bacteria"}):
        return "phage-bacteria"
    # 其他类型（例如 bacteria-bacteria 非 ecoli）
    return "other"


# -------------------------
# 读取与全局合并（无向去重 + score）
# -------------------------

def detect_score_cols(header: List[str], score_candidates: List[str]) -> Tuple[List[str], Dict[str, int]]:
    """找出当前文件实际存在的得分列，并建立列优先级索引。"""
    lower_to_real = {c.lower(): c for c in header}
    file_cols = []
    prio = {}
    for i, cand in enumerate(score_candidates):
        key = cand.lower()
        if key in lower_to_real:
            real = lower_to_real[key]
            file_cols.append(real)
            prio[real] = i
    return file_cols, prio


def row_score(row: Dict[str, str], file_score_cols: List[str], prio: Dict[str, int]) -> Tuple[Optional[float], Optional[int]]:
    """按优先级尝试抽取 score。返回 (score, prio_index)。"""
    for col in file_score_cols:
        val = (row.get(col, "") or "").strip()
        if not val or val == "-":
            continue
        s = extract_first_numeric(val)
        if s is not None:
            return s, prio[col]
    return None, None


def read_and_merge_positives(
    inputs: List[str],
    arep_candidates: List[str],
    brep_candidates: List[str],
    score_candidates: List[str],
    include_other: bool,
) -> Tuple[Set[str], Set[Edge], Dict[Edge, Optional[float]], Dict[str, str], Dict[Edge, str], Dict[str, int]]:
    """
    读取多个文件，合并正样本边（无向去重），并输出：
      - nodes: 全局节点集合
      - global_pos: 全局正样本边集合
      - edge_score: 每条边一个 score（按列优先级优先，且同类取最大）
      - node_class: rep_id -> {phage/ecoli/bacteria}
      - edge_type: 边 -> {ecoli-ecoli, phage-phage, phage-bacteria, other}
      - edge_type_counts_raw: 合并前按类型计数（用于检查）
    """
    nodes: Set[str] = set()
    global_pos: Set[Edge] = set()
    node_class: Dict[str, str] = {}
    edge_score: Dict[Edge, Optional[float]] = {}
    edge_score_prio: Dict[Edge, Optional[int]] = {}
    edge_type: Dict[Edge, str] = {}
    edge_type_counts_raw = defaultdict(int)

    for path in inputs:
        print(f"Reading: {path}", file=sys.stderr)
        with open(path, encoding="utf-8") as f:
            r = csv.DictReader(f, delimiter="\t")
            header = r.fieldnames or []
            arep_col = pick_first_existing_col(header, arep_candidates)
            brep_col = pick_first_existing_col(header, brep_candidates)
            if not arep_col or not brep_col:
                raise RuntimeError(
                    f"文件 {path} 无法匹配 A_rep/B_rep 列。"
                    f" A候选={arep_candidates}, B候选={brep_candidates}, 实际列={header}"
                )

            # 类型列（尽量自动识别）
            typeA_col = pick_first_existing_col(header, TYPE_A_COLS)
            typeB_col = pick_first_existing_col(header, TYPE_B_COLS)
            ieA_col = pick_first_existing_col(header, IS_ECOLI_A_COLS)
            ieB_col = pick_first_existing_col(header, IS_ECOLI_B_COLS)
            ipA_col = pick_first_existing_col(header, IS_PHAGE_A_COLS)
            ipB_col = pick_first_existing_col(header, IS_PHAGE_B_COLS)

            # score 列
            file_score_cols, prio = detect_score_cols(header, score_candidates)

            for row in r:
                # 如果文件里有 label 且明确为 0，可跳过
                if "label" in row:
                    lab = (row.get("label", "") or "").strip()
                    if lab == "0":
                        continue

                a = (row.get(arep_col, "") or "").strip()
                b = (row.get(brep_col, "") or "").strip()
                if not a or not b:
                    continue

                # 节点类别推断
                ca = normalize_node_class(
                    is_phage=row.get(ipA_col, None) if ipA_col else None,
                    is_ecoli=row.get(ieA_col, None) if ieA_col else None,
                    type_str=row.get(typeA_col, None) if typeA_col else None,
                )
                cb = normalize_node_class(
                    is_phage=row.get(ipB_col, None) if ipB_col else None,
                    is_ecoli=row.get(ieB_col, None) if ieB_col else None,
                    type_str=row.get(typeB_col, None) if typeB_col else None,
                )

                # 写入节点集合与节点类别（跨来源合并）
                node_class[a] = merge_node_class(node_class.get(a), ca)
                node_class[b] = merge_node_class(node_class.get(b), cb)

                nodes.add(a); nodes.add(b)

                e = canonical_edge(a, b)
                global_pos.add(e)

                # 边类型（先用当行推断，最终会在全局再基于 node_class 校正一次）
                et = edge_type_from_classes(ca, cb)
                edge_type_counts_raw[et] += 1

                # score 合并策略（优先级更高者覆盖；同优先级取最大）
                sc, sc_pr = row_score(row, file_score_cols, prio)
                if e not in edge_score:
                    edge_score[e] = sc
                    edge_score_prio[e] = sc_pr
                else:
                    cur_pr = edge_score_prio[e]
                    cur_sc = edge_score[e]
                    if sc_pr is None:
                        continue
                    if cur_pr is None:
                        edge_score[e] = sc
                        edge_score_prio[e] = sc_pr
                        continue
                    if sc_pr < cur_pr:
                        edge_score[e] = sc
                        edge_score_prio[e] = sc_pr
                    elif sc_pr == cur_pr:
                        if sc is not None and (cur_sc is None or sc > cur_sc):
                            edge_score[e] = sc

    # 根据最终 node_class 校正 edge_type（更一致）
    edge_type_final: Dict[Edge, str] = {}
    for (u, v) in global_pos:
        cu = node_class.get(u, "bacteria")
        cv = node_class.get(v, "bacteria")
        et = edge_type_from_classes(cu, cv)
        edge_type_final[(u, v)] = et

    # 如不包含 other，则后续会过滤；这里返回全部供统计
    return nodes, global_pos, edge_score, node_class, edge_type_final, dict(edge_type_counts_raw)


# -------------------------
# node-level split（按节点类别分层划分，避免某一类全落到某个 split）
# -------------------------

def stratified_node_split(
    node_class: Dict[str, str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[Set[str], Set[str], Set[str]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")

    rng = random.Random(seed)

    by_class = defaultdict(list)
    for n, c in node_class.items():
        by_class[c].append(n)

    train_nodes: Set[str] = set()
    val_nodes: Set[str] = set()
    test_nodes: Set[str] = set()

    for c, lst in by_class.items():
        rng.shuffle(lst)
        n = len(lst)
        n_train = int(round(train_ratio * n))
        n_val = int(round(val_ratio * n))
        if n_train + n_val > n:
            n_train = int(train_ratio * n)
            n_val = int(val_ratio * n)
        n_test = n - n_train - n_val

        train_nodes.update(lst[:n_train])
        val_nodes.update(lst[n_train:n_train + n_val])
        test_nodes.update(lst[n_train + n_val:])

        print(f"Class split {c}: train={n_train}, val={n_val}, test={n_test}", file=sys.stderr)

    assert train_nodes.isdisjoint(val_nodes)
    assert train_nodes.isdisjoint(test_nodes)
    assert val_nodes.isdisjoint(test_nodes)

    print(
        f"Total node split: train={len(train_nodes)}, val={len(val_nodes)}, test={len(test_nodes)}",
        file=sys.stderr,
    )
    return train_nodes, val_nodes, test_nodes


def partition_pos_edges_by_nodes(
    pos_edges: Set[Edge],
    edge_type: Dict[Edge, str],
    train_nodes: Set[str],
    val_nodes: Set[str],
    test_nodes: Set[str],
    include_other: bool,
) -> Tuple[Dict[str, Set[Edge]], Dict[str, Set[Edge]], Dict[str, Set[Edge]], Set[Edge]]:
    """
    按节点集合把正边划到 train/val/test，并按 edge_type 分桶。
    返回：
      train_pos_by_type, val_pos_by_type, test_pos_by_type, cross_edges
    """
    allowed = {"ecoli-ecoli", "phage-phage", "phage-bacteria"}
    if include_other:
        allowed.add("other")

    train_pos = defaultdict(set)
    val_pos = defaultdict(set)
    test_pos = defaultdict(set)
    cross_edges: Set[Edge] = set()

    for e in pos_edges:
        et = edge_type.get(e, "other")
        if et not in allowed:
            continue

        u, v = e
        if u in train_nodes and v in train_nodes:
            train_pos[et].add(e)
        elif u in val_nodes and v in val_nodes:
            val_pos[et].add(e)
        elif u in test_nodes and v in test_nodes:
            test_pos[et].add(e)
        else:
            cross_edges.add(e)

    return train_pos, val_pos, test_pos, cross_edges


# -------------------------
# 负样本生成（均匀覆盖节点、只采样、不枚举，避开全局正样本）
# -------------------------

def ensure_one_negative_within_pool(
    pool: List[str],
    global_pos: Set[Edge],
    neg: Set[Edge],
    rng: random.Random,
    max_attempts_per_node: int = 200,
):
    """在同一 pool 内采负边：尽量让每个节点至少参与一条负边。"""
    if len(pool) < 2:
        return
    for u in pool:
        for _ in range(max_attempts_per_node):
            v = rng.choice(pool)
            if v == u:
                continue
            e = canonical_edge(u, v)
            if e in global_pos or e in neg:
                continue
            neg.add(e)
            break


def ensure_one_negative_cross_pools(
    pool_left: List[str],
    pool_right: List[str],
    global_pos: Set[Edge],
    neg: Set[Edge],
    rng: random.Random,
    max_attempts_per_node: int = 200,
):
    """在左右两 pool 间采负边：尽量覆盖两侧节点。"""
    if not pool_left or not pool_right:
        return

    # 覆盖 left
    for u in pool_left:
        for _ in range(max_attempts_per_node):
            v = rng.choice(pool_right)
            if v == u:
                continue
            e = canonical_edge(u, v)
            if e in global_pos or e in neg:
                continue
            neg.add(e)
            break

    # 覆盖 right
    for v in pool_right:
        for _ in range(max_attempts_per_node):
            u = rng.choice(pool_left)
            if u == v:
                continue
            e = canonical_edge(u, v)
            if e in global_pos or e in neg:
                continue
            neg.add(e)
            break


def fill_random_within_pool(
    pool: List[str],
    global_pos: Set[Edge],
    neg: Set[Edge],
    target: int,
    rng: random.Random,
    max_trials_factor: int = 100,
):
    """在同一 pool 内随机补齐负边到 target。"""
    if len(pool) < 2:
        return
    trials = 0
    max_trials = max_trials_factor * max(1, target)
    while len(neg) < target and trials < max_trials:
        trials += 1
        u = rng.choice(pool)
        v = rng.choice(pool)
        if u == v:
            continue
        e = canonical_edge(u, v)
        if e in global_pos or e in neg:
            continue
        neg.add(e)


def fill_random_cross_pools(
    pool_left: List[str],
    pool_right: List[str],
    global_pos: Set[Edge],
    neg: Set[Edge],
    target: int,
    rng: random.Random,
    max_trials_factor: int = 100,
):
    """在左右两 pool 间随机补齐负边到 target。"""
    if not pool_left or not pool_right:
        return
    trials = 0
    max_trials = max_trials_factor * max(1, target)
    while len(neg) < target and trials < max_trials:
        trials += 1
        u = rng.choice(pool_left)
        v = rng.choice(pool_right)
        if u == v:
            continue
        e = canonical_edge(u, v)
        if e in global_pos or e in neg:
            continue
        neg.add(e)


def generate_negatives_by_type_for_split(
    split_name: str,
    split_nodes: Set[str],
    node_class: Dict[str, str],
    pos_by_type: Dict[str, Set[Edge]],
    global_pos: Set[Edge],
    neg_pos_ratio: float,
    seed: int,
) -> Dict[str, Set[Edge]]:
    """
    对一个 split，分别为每个 edge_type 生成负样本集合。
    """
    rng = random.Random(seed)
    neg_by_type: Dict[str, Set[Edge]] = {}

    # 预先准备各类节点池
    ecoli_nodes = [n for n in split_nodes if node_class.get(n, "bacteria") == "ecoli"]
    phage_nodes = [n for n in split_nodes if node_class.get(n, "bacteria") == "phage"]
    bacteria_nodes = [n for n in split_nodes if node_class.get(n, "bacteria") in {"ecoli", "bacteria"}]

    def max_non_edges_within(pool_size: int, pos_edges_count: int) -> int:
        return pool_size * (pool_size - 1) // 2 - pos_edges_count

    for et, pos_edges in pos_by_type.items():
        pos_count = len(pos_edges)
        if pos_count == 0:
            neg_by_type[et] = set()
            continue

        target = int(round(pos_count * neg_pos_ratio))
        if target <= 0:
            neg_by_type[et] = set()
            continue

        neg: Set[Edge] = set()

        if et == "ecoli-ecoli":
            pool = ecoli_nodes
            max_possible = max_non_edges_within(len(pool), pos_count)
            if max_possible <= 0:
                print(f"{split_name}/{et}: 子图过稠密，无法采负样本。", file=sys.stderr)
                neg_by_type[et] = set()
                continue
            if target > max_possible:
                target = max_possible

            ensure_one_negative_within_pool(pool, global_pos, neg, rng)
            fill_random_within_pool(pool, global_pos, neg, target, rng)

        elif et == "phage-phage":
            pool = phage_nodes
            max_possible = max_non_edges_within(len(pool), pos_count)
            if max_possible <= 0:
                print(f"{split_name}/{et}: 子图过稠密，无法采负样本。", file=sys.stderr)
                neg_by_type[et] = set()
                continue
            if target > max_possible:
                target = max_possible

            ensure_one_negative_within_pool(pool, global_pos, neg, rng)
            fill_random_within_pool(pool, global_pos, neg, target, rng)

        elif et == "phage-bacteria":
            left = phage_nodes
            right = bacteria_nodes
            # 理论最大 cross 非边数：|L|*|R| - pos_count（注意 pos_count 只统计 phage-bacteria 的正边）
            max_possible = len(left) * len(right) - pos_count
            if max_possible <= 0:
                print(f"{split_name}/{et}: 子图过稠密，无法采负样本。", file=sys.stderr)
                neg_by_type[et] = set()
                continue
            if target > max_possible:
                target = max_possible

            ensure_one_negative_cross_pools(left, right, global_pos, neg, rng)
            fill_random_cross_pools(left, right, global_pos, neg, target, rng)

        else:
            # other：默认也支持，但通常不需要
            pool = list(split_nodes)
            max_possible = max_non_edges_within(len(pool), pos_count)
            if max_possible <= 0:
                neg_by_type[et] = set()
                continue
            if target > max_possible:
                target = max_possible
            ensure_one_negative_within_pool(pool, global_pos, neg, rng)
            fill_random_within_pool(pool, global_pos, neg, target, rng)

        if len(neg) < target:
            print(f"WARNING {split_name}/{et}: 目标{target}，实际{len(neg)}（约束较强或图较稠密）。", file=sys.stderr)

        neg_by_type[et] = neg

    return neg_by_type


# -------------------------
# 输出与统计
# -------------------------

def write_split_files(
    out_path: str,
    pos_by_type: Dict[str, Set[Edge]],
    neg_by_type: Dict[str, Set[Edge]],
    edge_score: Dict[Edge, Optional[float]],
    include_types: List[str],
):
    """写一个 split 的总文件（合并三类）。"""
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["A_rep", "B_rep", "label", "score", "edge_type"])

        # 正样本
        for et in include_types:
            for (u, v) in sorted(pos_by_type.get(et, set())):
                sc = edge_score.get((u, v), None)
                w.writerow([u, v, 1, "" if sc is None else f"{sc:.6g}", et])

        # 负样本
        for et in include_types:
            for (u, v) in sorted(neg_by_type.get(et, set())):
                w.writerow([u, v, 0, "", et])


def write_split_type_file(
    out_path: str,
    et: str,
    pos_edges: Set[Edge],
    neg_edges: Set[Edge],
    edge_score: Dict[Edge, Optional[float]],
):
    """写一个 split 的某一类边单独文件。"""
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["A_rep", "B_rep", "label", "score", "edge_type"])
        for (u, v) in sorted(pos_edges):
            sc = edge_score.get((u, v), None)
            w.writerow([u, v, 1, "" if sc is None else f"{sc:.6g}", et])
        for (u, v) in sorted(neg_edges):
            w.writerow([u, v, 0, "", et])


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    arep_candidates = [x.strip() for x in args.arep_cols.split(",") if x.strip()]
    brep_candidates = [x.strip() for x in args.brep_cols.split(",") if x.strip()]
    score_candidates = [x.strip() for x in args.score_cols.split(",") if x.strip()]

    # 1) 读取并全局合并正样本（无向去重）
    nodes, global_pos, edge_score, node_class, edge_type, raw_type_counts = read_and_merge_positives(
        inputs=args.inputs,
        arep_candidates=arep_candidates,
        brep_candidates=brep_candidates,
        score_candidates=score_candidates,
        include_other=args.include_other_edge_types,
    )

    print(f"Global nodes: {len(nodes)}", file=sys.stderr)
    print(f"Global positive edges (dedup, undirected): {len(global_pos)}", file=sys.stderr)
    print(f"Raw edge-type counts (before final typing): {raw_type_counts}", file=sys.stderr)

    # 2) node-level split（分层）
    train_nodes, val_nodes, test_nodes = stratified_node_split(
        node_class=node_class,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    # 3) 正样本按 split + edge_type 分桶
    train_pos_by_type, val_pos_by_type, test_pos_by_type, cross_edges = partition_pos_edges_by_nodes(
        pos_edges=global_pos,
        edge_type=edge_type,
        train_nodes=train_nodes,
        val_nodes=val_nodes,
        test_nodes=test_nodes,
        include_other=args.include_other_edge_types,
    )

    print(f"Cross edges discarded (node-level constraint): {len(cross_edges)}", file=sys.stderr)

    include_types = ["ecoli-ecoli", "phage-phage", "phage-bacteria"]
    if args.include_other_edge_types:
        include_types.append("other")

    def summarize_pos(name: str, pos_by_type: Dict[str, Set[Edge]]):
        total = sum(len(pos_by_type.get(t, set())) for t in include_types)
        parts = {t: len(pos_by_type.get(t, set())) for t in include_types}
        print(f"{name} positives: total={total}, by_type={parts}", file=sys.stderr)

    summarize_pos("train", train_pos_by_type)
    summarize_pos("val", val_pos_by_type)
    summarize_pos("test", test_pos_by_type)

    # 4) 各 split 内按类型生成负样本（均匀覆盖节点；避开全局正样本）
    train_neg_by_type = generate_negatives_by_type_for_split(
        "train", train_nodes, node_class, train_pos_by_type, global_pos, args.neg_pos_ratio, args.seed + 1001
    )
    val_neg_by_type = generate_negatives_by_type_for_split(
        "val", val_nodes, node_class, val_pos_by_type, global_pos, args.neg_pos_ratio, args.seed + 2001
    )
    test_neg_by_type = generate_negatives_by_type_for_split(
        "test", test_nodes, node_class, test_pos_by_type, global_pos, args.neg_pos_ratio, args.seed + 3001
    )

    # 5) 输出总文件 + 按类型文件
    train_path = os.path.join(args.out_dir, "train.tsv")
    val_path = os.path.join(args.out_dir, "val.tsv")
    test_path = os.path.join(args.out_dir, "test.tsv")

    write_split_files(train_path, train_pos_by_type, train_neg_by_type, edge_score, include_types)
    write_split_files(val_path, val_pos_by_type, val_neg_by_type, edge_score, include_types)
    write_split_files(test_path, test_pos_by_type, test_neg_by_type, edge_score, include_types)

    # 每个 split 分别输出三类文件，方便你“分开生成/分开训练”
    for et in include_types:
        write_split_type_file(
            os.path.join(args.out_dir, f"train_{et}.tsv"),
            et,
            train_pos_by_type.get(et, set()),
            train_neg_by_type.get(et, set()),
            edge_score,
        )
        write_split_type_file(
            os.path.join(args.out_dir, f"val_{et}.tsv"),
            et,
            val_pos_by_type.get(et, set()),
            val_neg_by_type.get(et, set()),
            edge_score,
        )
        write_split_type_file(
            os.path.join(args.out_dir, f"test_{et}.tsv"),
            et,
            test_pos_by_type.get(et, set()),
            test_neg_by_type.get(et, set()),
            edge_score,
        )

    # 6) 输出统计表 stats.tsv
    stats_path = os.path.join(args.out_dir, "stats.tsv")
    with open(stats_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "edge_type", "pos_count", "neg_count"])
        for split_name, pos_map, neg_map in [
            ("train", train_pos_by_type, train_neg_by_type),
            ("val", val_pos_by_type, val_neg_by_type),
            ("test", test_pos_by_type, test_neg_by_type),
        ]:
            for et in include_types:
                w.writerow([split_name, et, len(pos_map.get(et, set())), len(neg_map.get(et, set()))])

    print(f"Written: {train_path}", file=sys.stderr)
    print(f"Written: {val_path}", file=sys.stderr)
    print(f"Written: {test_path}", file=sys.stderr)
    print(f"Written stats: {stats_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
