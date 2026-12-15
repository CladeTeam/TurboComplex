#!/usr/bin/env python3
"""按测试集同源性过滤 train/val 数据。

思路：
1. 复用已有 human / micro `test_vs_trainval_min30_cov50.m8` 底表。
2. 在底表中筛选 identity >= 指定阈值、双向 coverage >= 指定阈值的命中。
3. 只要 train/val 某行中的 Protein_Sequence_1 或 Protein_Sequence_2 任一序列命中
   human 或 micro 测试集，就把该行从对应 split 中移除。
4. 输出新的 filtered train/val CSV、行级审计表、序列级审计表、汇总 JSON/CSV 和中文说明。
"""

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path


def setup_logger(path):
    logger = logging.getLogger("filter_trainval_against_tests")
    logger.setLevel(logging.INFO)
    logger.handlers[:] = []
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def sanitize_sequence(seq):
    return "".join((seq or "").split()).upper()


def parse_accession(header):
    token = header.split()[0]
    if "|" in token:
        parts = token.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return token


def digest(seq):
    return hashlib.sha1(seq.encode("ascii", "ignore")).hexdigest()


def label_key(value):
    value = str(value).strip()
    if value in ("1", "1.0", "positive"):
        return "positive"
    if value in ("0", "0.0", "negative"):
        return "negative"
    return f"other:{value}"


def iter_hits(path):
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            q, t, pident, alnlen, qlen, tlen, evalue, bits = parts[:8]
            try:
                alnlen_f = float(alnlen)
                qlen_f = float(qlen)
                tlen_f = float(tlen)
                pid_f = float(pident)
                bits_f = float(bits)
            except ValueError:
                continue
            qcov = alnlen_f / qlen_f if qlen_f else 0.0
            tcov = alnlen_f / tlen_f if tlen_f else 0.0
            yield {
                "query": q,
                "target": t,
                "pident": pid_f,
                "alnlen": int(alnlen_f),
                "qlen": int(qlen_f),
                "tlen": int(tlen_f),
                "qcov": qcov,
                "tcov": tcov,
                "mincov": min(qcov, tcov),
                "evalue": evalue,
                "bits": bits_f,
            }


def hit_passes(hit, identity_percent, coverage):
    return hit["pident"] >= identity_percent and hit["mincov"] >= coverage


def load_trainval_unique_index(path):
    by_seq_id = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq_id = row["seq_id"]
            split = "train" if "train" in row["source_file"] else "val"
            source_row = int(row["source_row"])
            source_column = row["source_column"]
            item = {
                "seq_id": seq_id,
                "split": split,
                "source_file": row["source_file"],
                "source_row": source_row,
                "source_column": source_column,
                "length": int(row["length"]),
                "sha1": row["sha1"],
            }
            by_seq_id[seq_id] = item
    return by_seq_id


def collect_matching_trainval_seqids(m8_path, dataset_name, identity_percent, coverage, seq_index, logger):
    matched = {}
    total_hits = 0
    passing_hits = 0
    for hit in iter_hits(m8_path):
        total_hits += 1
        if not hit_passes(hit, identity_percent, coverage):
            continue
        seq_id = hit["target"]
        if seq_id not in seq_index:
            continue
        passing_hits += 1
        prev = matched.get(seq_id)
        row = {
            "dataset": dataset_name,
            "test_query": hit["query"],
            "trainval_seq_id": seq_id,
            "pident": hit["pident"],
            "mincov": hit["mincov"],
            "qcov": hit["qcov"],
            "tcov": hit["tcov"],
            "bits": hit["bits"],
            "evalue": hit["evalue"],
            "alnlen": hit["alnlen"],
        }
        if prev is None or row["bits"] > prev["bits"]:
            matched[seq_id] = row
    logger.info(
        "[%s] 底表读取完成: total_hits=%d passing_hits=%d matched_trainval_unique_seqs=%d",
        dataset_name,
        total_hits,
        passing_hits,
        len(matched),
    )
    return matched


def load_test_stats():
    human_pairs = 0
    human_pos = 0
    human_neg = 0
    human_proteins = set()
    with open("baseline/human_raw/positives_and_negatives.tsv", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pair = (row.get("Protein pairs") or "").strip()
            cat = (row.get("Category") or "").strip().lower()
            if "_" not in pair:
                continue
            a, b = pair.split("_")
            human_pairs += 1
            human_proteins.update((a, b))
            if cat == "positive":
                human_pos += 1
            elif cat == "negative":
                human_neg += 1

    def read_fasta_ids(path):
        ids = set()
        with open(path) as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    ids.add(parse_accession(line[1:]))
        return ids

    human_fasta_ids = read_fasta_ids("baseline/human_raw/proteins.fasta")
    micro_pairs = 0
    micro_pos = 0
    micro_neg = 0
    micro_proteins = set()
    with open("ecoli-phage/splits_with_seq/test.tsv", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            a = (row.get("A_rep") or "").strip()
            b = (row.get("B_rep") or "").strip()
            lab = (row.get("label") or "").strip()
            if not a or not b:
                continue
            micro_pairs += 1
            micro_proteins.update((a, b))
            if lab == "1":
                micro_pos += 1
            elif lab == "0":
                micro_neg += 1
    micro_fasta_ids = read_fasta_ids("baseline/test_protein_monomer.fasta")

    return {
        "human_test": {
            "n_pairs": human_pairs,
            "n_positive_pairs": human_pos,
            "n_negative_pairs": human_neg,
            "n_unique_proteins_in_labels": len(human_proteins),
            "n_proteins_present_in_fasta": len(human_proteins & human_fasta_ids),
            "n_missing_proteins_from_fasta": len(human_proteins - human_fasta_ids),
        },
        "micro_test": {
            "n_pairs": micro_pairs,
            "n_positive_pairs": micro_pos,
            "n_negative_pairs": micro_neg,
            "n_unique_proteins_in_labels": len(micro_proteins),
            "n_proteins_present_in_fasta": len(micro_proteins & micro_fasta_ids),
            "n_missing_proteins_from_fasta": len(micro_proteins - micro_fasta_ids),
        },
    }


def write_sequence_audit(path, seq_index, merged_matches):
    fields = [
        "trainval_seq_id",
        "split",
        "source_file",
        "source_row",
        "source_column",
        "length",
        "sha1",
        "matched_test_datasets",
        "best_human_query",
        "best_human_pident",
        "best_human_mincov",
        "best_micro_query",
        "best_micro_pident",
        "best_micro_mincov",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seq_id in sorted(merged_matches):
            meta = seq_index[seq_id]
            human = merged_matches[seq_id].get("human_test")
            micro = merged_matches[seq_id].get("micro_test")
            datasets = []
            if human:
                datasets.append("human_test")
            if micro:
                datasets.append("micro_test")
            writer.writerow(
                {
                    "trainval_seq_id": seq_id,
                    "split": meta["split"],
                    "source_file": meta["source_file"],
                    "source_row": meta["source_row"],
                    "source_column": meta["source_column"],
                    "length": meta["length"],
                    "sha1": meta["sha1"],
                    "matched_test_datasets": ",".join(datasets),
                    "best_human_query": human["test_query"] if human else "",
                    "best_human_pident": human["pident"] if human else "",
                    "best_human_mincov": human["mincov"] if human else "",
                    "best_micro_query": micro["test_query"] if micro else "",
                    "best_micro_pident": micro["pident"] if micro else "",
                    "best_micro_mincov": micro["mincov"] if micro else "",
                }
            )


def filter_split_csv(split_name, src_path, dst_keep_path, dst_removed_path, seq_matches_by_sha1, logger):
    with open(src_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        keep_rows = []
        removed_rows = []
        original_label_counts = Counter()
        kept_label_counts = Counter()
        removed_label_counts = Counter()
        seq1_removed = 0
        seq2_removed = 0
        both_removed = 0
        reason_counts = Counter()
        for row_idx, row in enumerate(reader, start=1):
            seq1 = sanitize_sequence(row.get("Protein_Sequence_1") or "")
            seq2 = sanitize_sequence(row.get("Protein_Sequence_2") or "")
            label = label_key(row.get("label", ""))
            original_label_counts[label] += 1
            hit1 = seq_matches_by_sha1.get(digest(seq1)) if seq1 else None
            hit2 = seq_matches_by_sha1.get(digest(seq2)) if seq2 else None
            remove = bool(hit1 or hit2)
            if not remove:
                keep_rows.append(row)
                kept_label_counts[label] += 1
                continue

            removed_label_counts[label] += 1
            if hit1 and hit2:
                both_removed += 1
            elif hit1:
                seq1_removed += 1
            elif hit2:
                seq2_removed += 1

            datasets = set()
            if hit1:
                datasets.update(hit1.keys())
            if hit2:
                datasets.update(hit2.keys())
            if datasets == {"human_test"}:
                reason = "human_test_homology"
            elif datasets == {"micro_test"}:
                reason = "micro_test_homology"
            else:
                reason = "human_and_micro_test_homology"
            reason_counts[reason] += 1

            removed_rows.append(
                {
                    "split": split_name,
                    "row_index": row_idx,
                    "label": row.get("label", ""),
                    "reason": reason,
                    "seq1_removed": 1 if hit1 else 0,
                    "seq2_removed": 1 if hit2 else 0,
                    "seq1_matched_datasets": ",".join(sorted(hit1.keys())) if hit1 else "",
                    "seq1_best_human_pident": hit1["human_test"]["pident"] if hit1 and "human_test" in hit1 else "",
                    "seq1_best_human_mincov": hit1["human_test"]["mincov"] if hit1 and "human_test" in hit1 else "",
                    "seq1_best_micro_pident": hit1["micro_test"]["pident"] if hit1 and "micro_test" in hit1 else "",
                    "seq1_best_micro_mincov": hit1["micro_test"]["mincov"] if hit1 and "micro_test" in hit1 else "",
                    "seq2_matched_datasets": ",".join(sorted(hit2.keys())) if hit2 else "",
                    "seq2_best_human_pident": hit2["human_test"]["pident"] if hit2 and "human_test" in hit2 else "",
                    "seq2_best_human_mincov": hit2["human_test"]["mincov"] if hit2 and "human_test" in hit2 else "",
                    "seq2_best_micro_pident": hit2["micro_test"]["pident"] if hit2 and "micro_test" in hit2 else "",
                    "seq2_best_micro_mincov": hit2["micro_test"]["mincov"] if hit2 and "micro_test" in hit2 else "",
                }
            )

    with open(dst_keep_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(keep_rows)

    removed_fields = [
        "split",
        "row_index",
        "label",
        "reason",
        "seq1_removed",
        "seq2_removed",
        "seq1_matched_datasets",
        "seq1_best_human_pident",
        "seq1_best_human_mincov",
        "seq1_best_micro_pident",
        "seq1_best_micro_mincov",
        "seq2_matched_datasets",
        "seq2_best_human_pident",
        "seq2_best_human_mincov",
        "seq2_best_micro_pident",
        "seq2_best_micro_mincov",
    ]
    with open(dst_removed_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=removed_fields)
        writer.writeheader()
        writer.writerows(removed_rows)

    logger.info(
        "[%s] 原始=%d 保留=%d 移除=%d 正例保留=%s 负例保留=%s",
        split_name,
        sum(original_label_counts.values()),
        len(keep_rows),
        len(removed_rows),
        kept_label_counts.get("positive", 0),
        kept_label_counts.get("negative", 0),
    )
    return {
        "split": split_name,
        "n_rows_original": sum(original_label_counts.values()),
        "n_rows_kept": len(keep_rows),
        "n_rows_removed": len(removed_rows),
        "label_counts_original": dict(original_label_counts),
        "label_counts_kept": dict(kept_label_counts),
        "label_counts_removed": dict(removed_label_counts),
        "n_removed_seq1_only": seq1_removed,
        "n_removed_seq2_only": seq2_removed,
        "n_removed_both_columns": both_removed,
        "row_reason_counts": dict(reason_counts),
        "kept_csv": str(dst_keep_path),
        "removed_audit_csv": str(dst_removed_path),
    }


def write_summary_csv(path, split_summaries):
    fields = [
        "split",
        "n_rows_original",
        "n_rows_kept",
        "n_rows_removed",
        "positive_original",
        "negative_original",
        "positive_kept",
        "negative_kept",
        "positive_removed",
        "negative_removed",
        "n_removed_seq1_only",
        "n_removed_seq2_only",
        "n_removed_both_columns",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in split_summaries:
            writer.writerow(
                {
                    "split": row["split"],
                    "n_rows_original": row["n_rows_original"],
                    "n_rows_kept": row["n_rows_kept"],
                    "n_rows_removed": row["n_rows_removed"],
                    "positive_original": row["label_counts_original"].get("positive", 0),
                    "negative_original": row["label_counts_original"].get("negative", 0),
                    "positive_kept": row["label_counts_kept"].get("positive", 0),
                    "negative_kept": row["label_counts_kept"].get("negative", 0),
                    "positive_removed": row["label_counts_removed"].get("positive", 0),
                    "negative_removed": row["label_counts_removed"].get("negative", 0),
                    "n_removed_seq1_only": row["n_removed_seq1_only"],
                    "n_removed_seq2_only": row["n_removed_seq2_only"],
                    "n_removed_both_columns": row["n_removed_both_columns"],
                }
            )


def write_readme(path, identity_percent, coverage):
    text = f"""# train/val 对 human+micro 测试集的同源性过滤结果

本目录为新建分析目录，不改动原始 train / val CSV。

## 过滤规则

- 测试集保持不动。
- 用 human 和 micro 两份测试集共同约束 train / val。
- 只要 train 或 val 某一行中的 `Protein_Sequence_1` 或 `Protein_Sequence_2` 任意一条序列，
  与两份测试集中的任一蛋白序列满足：
  - identity >= {identity_percent:.0f}%
  - 双向 coverage >= {coverage:.0%}

  就将该行从对应 split 中移除。

## 主要输出

- `results/protein_sequences_train_dedup_filtered_id070_cov50.csv`
- `results/protein_sequences_val_dedup_filtered_id070_cov50.csv`
- `results/train_removed_rows_audit.csv`
- `results/val_removed_rows_audit.csv`
- `results/trainval_homology_filter_summary.csv`
- `results/trainval_homology_filter_summary.json`
- `results/trainval_matched_unique_sequences_audit.csv`
- `logs/filter_trainval_against_tests.log`

## 说明

- 本次复用了已有 human / micro `test_vs_trainval_min30_cov50.m8` MMseqs2 底表，没有重新跑比对。
- human 测试集中原始 label 涉及 17341 个蛋白，但只有 17277 个在 `proteins.fasta` 里，因此仍有 64 个 human 测试蛋白未参与同源筛查。
"""
    with open(path, "w") as f:
        f.write(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--trainval-index-csv", required=True)
    parser.add_argument("--human-m8", required=True)
    parser.add_argument("--micro-m8", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--identity-percent", type=float, default=70.0)
    parser.add_argument("--coverage", type=float, default=0.50)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    results_dir = out_dir / "results"
    logs_dir = out_dir / "logs"
    data_dir = out_dir / "data"
    for d in (results_dir, logs_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(logs_dir / "filter_trainval_against_tests.log")

    seq_index = load_trainval_unique_index(args.trainval_index_csv)
    logger.info("读取 train/val 唯一序列索引完成: %d 条唯一序列", len(seq_index))

    human_matches = collect_matching_trainval_seqids(
        args.human_m8, "human_test", args.identity_percent, args.coverage, seq_index, logger
    )
    micro_matches = collect_matching_trainval_seqids(
        args.micro_m8, "micro_test", args.identity_percent, args.coverage, seq_index, logger
    )

    merged_matches = defaultdict(dict)
    for seq_id, row in human_matches.items():
        merged_matches[seq_id]["human_test"] = row
    for seq_id, row in micro_matches.items():
        merged_matches[seq_id]["micro_test"] = row

    by_sha1 = defaultdict(dict)
    for seq_id, datasets in merged_matches.items():
        sha1 = seq_index[seq_id]["sha1"]
        for dataset_name, row in datasets.items():
            prev = by_sha1[sha1].get(dataset_name)
            if prev is None or row["bits"] > prev["bits"]:
                by_sha1[sha1][dataset_name] = row

    write_sequence_audit(results_dir / "trainval_matched_unique_sequences_audit.csv", seq_index, merged_matches)

    train_summary = filter_split_csv(
        "train",
        args.train_csv,
        results_dir / "protein_sequences_train_dedup_filtered_id070_cov50.csv",
        results_dir / "train_removed_rows_audit.csv",
        by_sha1,
        logger,
    )
    val_summary = filter_split_csv(
        "val",
        args.val_csv,
        results_dir / "protein_sequences_val_dedup_filtered_id070_cov50.csv",
        results_dir / "val_removed_rows_audit.csv",
        by_sha1,
        logger,
    )

    test_stats = load_test_stats()
    overall = {
        "identity_percent": args.identity_percent,
        "coverage": args.coverage,
        "human_test": test_stats["human_test"],
        "micro_test": test_stats["micro_test"],
        "n_trainval_unique_sequences_indexed": len(seq_index),
        "n_trainval_unique_sequences_matched_human_test": len(human_matches),
        "n_trainval_unique_sequences_matched_micro_test": len(micro_matches),
        "n_trainval_unique_sequences_matched_either_test": len(merged_matches),
        "n_trainval_unique_sequences_matched_both_tests": sum(
            1 for seq_id in merged_matches if "human_test" in merged_matches[seq_id] and "micro_test" in merged_matches[seq_id]
        ),
        "split_summaries": [train_summary, val_summary],
    }

    with open(results_dir / "trainval_homology_filter_summary.json", "w") as f:
        json.dump(overall, f, indent=2, sort_keys=True)
    write_summary_csv(results_dir / "trainval_homology_filter_summary.csv", [train_summary, val_summary])
    write_readme(out_dir / "README_中文.md", args.identity_percent, args.coverage)
    with open(data_dir / "test_set_stats.json", "w") as f:
        json.dump(test_stats, f, indent=2, sort_keys=True)
    logger.info("过滤完成: results=%s", results_dir)


if __name__ == "__main__":
    main()
