#!/usr/bin/env python3
import argparse
import glob
import os
import pandas as pd
import numpy as np

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix
)

def recall_at_k(y_true, score, k):
    # top-k 命中正例 / 全部正例
    k = min(k, len(score))
    idx = np.argsort(-score)[:k]
    tp = y_true[idx].sum()
    total_pos = y_true.sum()
    return float(tp / total_pos) if total_pos > 0 else float("nan")

def enrichment_at_k(y_true, score, k):
    # EF@k = (precision@k) / (overall positive rate)
    k = min(k, len(score))
    idx = np.argsort(-score)[:k]
    precision_k = y_true[idx].mean() if k > 0 else float("nan")
    base_rate = y_true.mean() if len(y_true) > 0 else float("nan")
    if base_rate == 0 or np.isnan(base_rate):
        return float("nan")
    return float(precision_k / base_rate)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer_dir", required=True, help="infer_plminteract_ddp.py 的 out_dir")
    ap.add_argument("--out_csv", required=True, help="合并后的预测文件")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--k_list", default="10,50,100,500",
                    help="逗号分隔，例如 10,50,100；你也可以改成 1,5,10,...")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.infer_dir, "pred_rank*.csv")))
    if not files:
        raise FileNotFoundError(f"No pred_rank*.csv found in {args.infer_dir}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values("row_idx").reset_index(drop=True)
    df.to_csv(args.out_csv, index=False)

    y_true = df["y_true"].to_numpy(dtype=int)
    score = df["prob"].to_numpy(dtype=float)
    y_pred = (score >= args.threshold).astype(int)

    # 基础二分类指标
    metrics = {}
    metrics["n"] = int(len(df))
    metrics["pos_rate"] = float(y_true.mean())
    metrics["threshold"] = float(args.threshold)

    # AUC / AUPR（若全是同一类会报错）
    try:
        metrics["auroc"] = float(roc_auc_score(y_true, score))
    except Exception as e:
        metrics["auroc"] = None
        print("[WARN] AUROC not available:", e)

    try:
        metrics["aupr"] = float(average_precision_score(y_true, score))
    except Exception as e:
        metrics["aupr"] = None
        print("[WARN] AUPR not available:", e)

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics["tn"] = int(tn); metrics["fp"] = int(fp); metrics["fn"] = int(fn); metrics["tp"] = int(tp)
    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    # recall@k / enrichment@k（k 用 list 形式）
    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    metrics["recall_at_k"] = {k: recall_at_k(y_true, score, k) for k in k_list}
    metrics["enrichment_at_k"] = {k: enrichment_at_k(y_true, score, k) for k in k_list}

    print("\n=== Metrics ===")
    for k, v in metrics.items():
        print(k, "=", v)

    print("\nMerged predictions saved to:", os.path.abspath(args.out_csv))

if __name__ == "__main__":
    main()
