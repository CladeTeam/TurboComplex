#!/usr/bin/env python3
"""
node_level_split_and_neg_sampling.py

功能：
  1) 从正样本 PPI 网络 (A_rep, B_rep, label) 出发，只使用 label=1 的边；
  2) 做 node-level 划分：train / val / test 三个节点集合，两两不重叠；
  3) 对每个集合：
       - 选取其中的正样本边；
       - 在本集合内部生成负样本（非边），
         * 不遍历所有可能非边，只做随机采样；
         * 避开全局所有正样本；
         * 尽量保证每个节点至少出现一次负样本，负样本相对均匀。
  4) 输出三个 TSV：
       train.tsv, val.tsv, test.tsv
     列为：A_rep, B_rep, label

用法示例：

    python node_level_split_and_neg_sampling.py \
        --input merged_ppi_rep.tsv \
        --out-dir ./splits \
        --train-ratio 0.7 \
        --val-ratio 0.15 \
        --test-ratio 0.15 \
        --neg-pos-ratio 1.0 \
        --seed 42
"""

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple


Edge = Tuple[str, str]  # (u, v) with u < v


def parse_args():
    p = argparse.ArgumentParser(
        description="Node-level split + 在各集合内生成负样本 (A_rep, B_rep, label)"
    )
    p.add_argument(
        "--input",
        required=True,
        help="输入 TSV 文件，至少包含列 A_rep, B_rep, label（正样本 label=1）。",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="输出目录，将生成 train.tsv, val.tsv, test.tsv。",
    )
    p.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="train 节点比例，默认 0.7。",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="val 节点比例，默认 0.15。",
    )
    p.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="test 节点比例，默认 0.15。",
    )
    p.add_argument(
        "--neg-pos-ratio",
        type=float,
        default=1.0,
        help="每个集合中，负样本数量 / 正样本数量 的比例，默认 1.0（1:1）。",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，保证可复现。",
    )
    return p.parse_args()


def read_positive_edges(path: str) -> Tuple[Set[str], Set[Edge]]:
    """
    从输入文件读取正样本边。
    仅使用 label == '1' 的记录。

    返回：
      nodes: 所有涉及的节点(rep_id)集合
      pos_edges: 全局正样本集合 (u, v) with u < v
    """
    nodes: Set[str] = set()
    pos_edges: Set[Edge] = set()

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fieldnames = reader.fieldnames or []
        if "A_rep" not in fieldnames or "B_rep" not in fieldnames or "label" not in fieldnames:
            raise RuntimeError(
                f"输入文件必须包含列: A_rep, B_rep, label。实际列名: {fieldnames}"
            )

        for row in reader:
            label = (row.get("label", "") or "").strip()
            if label != "1":
                # 目前只取正样本；如果后续文件包含已有负样本，这里忽略
                continue

            a = (row.get("A_rep", "") or "").strip()
            b = (row.get("B_rep", "") or "").strip()
            if not a or not b:
                continue

            # 无向规范
            if a <= b:
                u, v = a, b
            else:
                u, v = b, a

            nodes.add(u)
            nodes.add(v)
            pos_edges.add((u, v))

    return nodes, pos_edges


def node_level_split(
    nodes: Set[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    将节点集合 nodes 按比例划分为 train / val / test 三个互不重叠的子集。
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")

    nodes_list = list(nodes)
    random.Random(seed).shuffle(nodes_list)

    n = len(nodes_list)
    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    # 剩下的都给 test
    if n_train + n_val > n:
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
    n_test = n - n_train - n_val

    train_nodes = set(nodes_list[:n_train])
    val_nodes = set(nodes_list[n_train : n_train + n_val])
    test_nodes = set(nodes_list[n_train + n_val :])

    # 保险起见检查互不重叠
    assert train_nodes.isdisjoint(val_nodes)
    assert train_nodes.isdisjoint(test_nodes)
    assert val_nodes.isdisjoint(test_nodes)

    print(
        f"节点划分: train={len(train_nodes)}, val={len(val_nodes)}, test={len(test_nodes)}",
        file=sys.stderr,
    )

    return train_nodes, val_nodes, test_nodes


def partition_edges_by_nodes(
    pos_edges: Set[Edge],
    train_nodes: Set[str],
    val_nodes: Set[str],
    test_nodes: Set[str],
) -> Tuple[Set[Edge], Set[Edge], Set[Edge], Set[Edge]]:
    """
    根据节点划分，将正样本边划分到 train/val/test：
      - train_pos: 两端都在 train_nodes
      - val_pos:   两端都在 val_nodes
      - test_pos:  两端都在 test_nodes
      - cross_pos: 跨集合的边（丢弃/不用于训练测试）
    """
    train_pos: Set[Edge] = set()
    val_pos: Set[Edge] = set()
    test_pos: Set[Edge] = set()
    cross_pos: Set[Edge] = set()

    for (u, v) in pos_edges:
        if u in train_nodes and v in train_nodes:
            train_pos.add((u, v))
        elif u in val_nodes and v in val_nodes:
            val_pos.add((u, v))
        elif u in test_nodes and v in test_nodes:
            test_pos.add((u, v))
        else:
            cross_pos.add((u, v))

    print(
        f"正样本边划分: train={len(train_pos)}, val={len(val_pos)}, "
        f"test={len(test_pos)}, cross(discarded)={len(cross_pos)}",
        file=sys.stderr,
    )

    return train_pos, val_pos, test_pos, cross_pos


def ensure_per_node_one_negative(
    nodes: List[str],
    subset_nodes: Set[str],
    global_pos: Set[Edge],
    neg_edges: Set[Edge],
    rng: random.Random,
    max_attempts_per_node: int = 100,
):
    """
    尝试为 subset_nodes 中的每个节点至少生成一条负边：
      - 在 subset_nodes 中随机选另一个节点 v；
      - 确保 (u,v) 不在 global_pos 且 不在 neg_edges；
    如果尝试 max_attempts_per_node 次仍失败，则放弃该节点（说明图在该子集中非常稠密）。
    """
    subset_list = list(subset_nodes)
    n = len(subset_list)
    if n < 2:
        return  # 只有一个节点的话，无边可采

    for u in subset_list:
        attempts = 0
        while attempts < max_attempts_per_node:
            v = rng.choice(subset_list)
            if v == u:
                attempts += 1
                continue
            # 无向规范
            a, b = (u, v) if u <= v else (v, u)
            if (a, b) in global_pos:
                attempts += 1
                continue
            if (a, b) in neg_edges:
                attempts += 1
                continue
            # 接受这条负边
            neg_edges.add((a, b))
            break


def sample_additional_negatives(
    subset_nodes: Set[str],
    global_pos: Set[Edge],
    neg_edges: Set[Edge],
    target_neg: int,
    rng: random.Random,
    max_trials_factor: int = 50,
):
    """
    在 subset_nodes 内随机采样负样本，直到 neg_edges 数量达到 target_neg 或达到尝试上限。
    不遍历所有非边，只通过随机采样 candidate pair。
    """
    subset_list = list(subset_nodes)
    n = len(subset_list)
    if n < 2:
        return

    current_neg = len(neg_edges)
    if current_neg >= target_neg:
        return

    max_trials = max_trials_factor * target_neg
    trials = 0

    while current_neg < target_neg and trials < max_trials:
        trials += 1
        u = rng.choice(subset_list)
        v = rng.choice(subset_list)
        if u == v:
            continue
        a, b = (u, v) if u <= v else (v, u)
        if (a, b) in global_pos:
            continue
        if (a, b) in neg_edges:
            continue
        neg_edges.add((a, b))
        current_neg += 1

    if current_neg < target_neg:
        print(
            f"  WARNING: 目标负样本 {target_neg} 条，但只成功生成 {current_neg} 条（子图较稠密或约束较强）。",
            file=sys.stderr,
        )


def generate_negatives_for_subset(
    subset_name: str,
    subset_nodes: Set[str],
    subset_pos_edges: Set[Edge],
    global_pos: Set[Edge],
    neg_pos_ratio: float,
    rng: random.Random,
) -> Set[Edge]:
    """
    在给定子集（train/val/test）的节点集合和正样本边下生成负样本：
      1) 先为每个节点尽量生成至少一条负边；
      2) 再随机采样补齐到目标数量 (neg_pos_ratio * #subset_pos_edges)。
    """
    pos_count = len(subset_pos_edges)
    if pos_count == 0:
        print(
            f"{subset_name}: 没有正样本边，不在该集合生成负样本。",
            file=sys.stderr,
        )
        return set()

    target_neg = int(pos_count * neg_pos_ratio)
    if target_neg <= 0:
        print(
            f"{subset_name}: 目标负样本数 <= 0，跳过负样本生成。",
            file=sys.stderr,
        )
        return set()

    # 理论上最大非边数：C(n,2) - 正边数
    n = len(subset_nodes)
    max_non_edges = n * (n - 1) // 2 - pos_count
    if max_non_edges <= 0:
        print(
            f"{subset_name}: 子图几乎是完全图，无法生成负样本。",
            file=sys.stderr,
        )
        return set()

    if target_neg > max_non_edges:
        print(
            f"{subset_name}: 目标负样本 {target_neg} 大于最大可用非边数 {max_non_edges}，"
            f"将目标数量截断为 {max_non_edges}。",
            file=sys.stderr,
        )
        target_neg = max_non_edges

    print(
        f"{subset_name}: 正样本数={pos_count}, "
        f"节点数={n}, 目标负样本数={target_neg}",
        file=sys.stderr,
    )

    neg_edges: Set[Edge] = set()

    # 1) 每个节点至少一条负边（尽量）
    ensure_per_node_one_negative(
        nodes=list(subset_nodes),
        subset_nodes=subset_nodes,
        global_pos=global_pos,
        neg_edges=neg_edges,
        rng=rng,
    )

    # 2) 随机采样补齐
    if len(neg_edges) < target_neg:
        sample_additional_negatives(
            subset_nodes=subset_nodes,
            global_pos=global_pos,
            neg_edges=neg_edges,
            target_neg=target_neg,
            rng=rng,
        )

    print(
        f"{subset_name}: 实际生成负样本数={len(neg_edges)}",
        file=sys.stderr,
    )
    return neg_edges


def write_split(
    path: str,
    pos_edges: Set[Edge],
    neg_edges: Set[Edge],
):
    """
    将一个集合的正/负样本写到 path，格式为 TSV：
      A_rep, B_rep, label
      label=1 为正样本，0 为负样本
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["A_rep", "B_rep", "label"])
        # 正样本
        for (u, v) in sorted(pos_edges):
            writer.writerow([u, v, 1])
        # 负样本
        for (u, v) in sorted(neg_edges):
            writer.writerow([u, v, 0])


def main():
    args = parse_args()
    random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 读取全局正样本
    nodes, global_pos = read_positive_edges(args.input)
    print(
        f"读取正样本完成：节点数={len(nodes)}, 正样本边数={len(global_pos)}",
        file=sys.stderr,
    )

    # 2) node-level 划分节点
    train_nodes, val_nodes, test_nodes = node_level_split(
        nodes,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    # 3) 按节点划分正样本边
    train_pos, val_pos, test_pos, cross_pos = partition_edges_by_nodes(
        global_pos, train_nodes, val_nodes, test_nodes
    )

    rng = random.Random(args.seed + 12345)

    # 4) 在每个子集里生成负样本（注意都避开 global_pos）
    train_neg = generate_negatives_for_subset(
        "train",
        train_nodes,
        train_pos,
        global_pos,
        neg_pos_ratio=args.neg_pos_ratio,
        rng=rng,
    )
    val_neg = generate_negatives_for_subset(
        "val",
        val_nodes,
        val_pos,
        global_pos,
        neg_pos_ratio=args.neg_pos_ratio,
        rng=rng,
    )
    test_neg = generate_negatives_for_subset(
        "test",
        test_nodes,
        test_pos,
        global_pos,
        neg_pos_ratio=args.neg_pos_ratio,
        rng=rng,
    )

    # 5) 写出结果
    train_path = os.path.join(args.out_dir, "train.tsv")
    val_path = os.path.join(args.out_dir, "val.tsv")
    test_path = os.path.join(args.out_dir, "test.tsv")

    write_split(train_path, train_pos, train_neg)
    write_split(val_path, val_pos, val_neg)
    write_split(test_path, test_pos, test_neg)

    print(f"已写出: {train_path}", file=sys.stderr)
    print(f"已写出: {val_path}", file=sys.stderr)
    print(f"已写出: {test_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
