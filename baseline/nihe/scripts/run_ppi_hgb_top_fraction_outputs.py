#!/usr/bin/env python3
"""Parse Protenix05 top-fraction outputs and score them with PPI combined HGB."""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


MAIN = Path("./Af3Speed/main")
ROOT = Path(
    "./PLM-interact-main/analysis_outputs/"
    "protenix05_top_fraction_2026-06-11"
)
BUNDLE_PATH = (
    MAIN
    / "results/PPI/combined/ml_model/saved_models/HistGradientBoostingClassifier/protenix05.joblib"
)
DATASET_DIRS = [
    ROOT / "human_top10pct",
    ROOT / "human_top20pct",
    ROOT / "micro_top20pct",
]
OUT_SUBDIR = "ppi_combined_global_hist_gradient_boosting"
THRESHOLD = 0.5

if str(MAIN) not in sys.path:
    sys.path.insert(0, str(MAIN))

from util.ml_bundle import (  # noqa: E402
    build_prediction_dataframe,
    load_sklearn_bundle,
    predict_from_features,
)
from util.ppi_shard_load import load_ppi_shard  # noqa: E402


def confusion(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = tn = fp = fn = 0
    for y, p in zip(y_true, y_pred):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 0:
            tn += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 1 and p == 0:
            fn += 1
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
    }


def roc_auc(y_true: list[int], scores: list[float]) -> float:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    p = sum(y for _, y in data)
    n = len(data) - p
    if p == 0 or n == 0:
        return float("nan")
    tp = fp = 0
    points = [(0.0, 0.0)]
    i = 0
    while i < len(data):
        threshold = data[i][0]
        j = i
        while j < len(data) and data[j][0] == threshold:
            if data[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        points.append((fp / n, tp / p))
        i = j
    auc = 0.0
    for idx in range(1, len(points)):
        x1, y1 = points[idx - 1]
        x2, y2 = points[idx]
        auc += (x2 - x1) * (y1 + y2) / 2.0
    return auc


def pr_auc(y_true: list[int], scores: list[float]) -> float:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    p = sum(y for _, y in data)
    if p == 0:
        return float("nan")
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(data):
        threshold = data[i][0]
        j = i
        while j < len(data) and data[j][0] == threshold:
            if data[j][1] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / p
        precision = tp / (tp + fp) if tp + fp else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def top_fraction_metrics(y_true: list[int], scores: list[float]) -> dict[str, float]:
    data = [(s, y) for s, y in zip(scores, y_true) if math.isfinite(s)]
    data.sort(key=lambda x: x[0], reverse=True)
    n = len(data)
    p = sum(y for _, y in data)
    prevalence = p / n if n else float("nan")
    out: dict[str, float] = {}
    for pct in (10, 20, 30, 40, 50, 60, 70, 80, 90):
        k = max(1, int(math.ceil(n * pct / 100.0)))
        tp_k = sum(y for _, y in data[:k])
        precision_k = tp_k / k if k else 0.0
        recall_k = tp_k / p if p else float("nan")
        enrichment_k = precision_k / prevalence if prevalence and prevalence > 0 else float("nan")
        out[f"recall@{pct}%"] = recall_k
        out[f"enrichment@{pct}%"] = enrichment_k
    return out


def load_gpu_model_dir(model_dir: Path) -> pd.DataFrame:
    payload = {
        "backend": "protenix",
        "shard_dir": str(model_dir),
        "boltz_model_name": "boltz",
        "calculate_dockq": False,
        "ground_truth_dir": None,
        "dockq_workers": None,
        "dockq_quiet": True,
        "allowed_mismatches": None,
        "suppress_inner_tqdm": True,
        "is_protein_dna": False,
    }
    df = load_ppi_shard(payload)
    if df is None:
        df = pd.DataFrame()
    if not df.empty:
        df = df.copy()
        df["source_model_dir"] = str(model_dir)
        df["source_gpu"] = model_dir.parent.name
    return df


def compute_metrics(eval_df: pd.DataFrame) -> dict[str, float]:
    y_true = [int(x) for x in eval_df["label_enc"].tolist()]
    scores = [float(x) for x in eval_df["combined_global_hgb_score"].tolist()]
    y_pred = [1 if s >= THRESHOLD else 0 for s in scores]
    out = {
        "threshold": THRESHOLD,
        "threshold_source": "fixed",
        "pr_auc": pr_auc(y_true, scores),
        "roc_auc": roc_auc(y_true, scores),
    }
    out.update(confusion(y_true, y_pred))
    out.update(top_fraction_metrics(y_true, scores))
    return out


def score_dataset(dataset_dir: Path, bundle: dict) -> dict[str, object]:
    out_dir = dataset_dir / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_model_dirs = sorted((dataset_dir / "protenix05_outputs").glob("gpu_*/model"))
    runnable = pd.read_csv(dataset_dir / "runnable_pairs_with_msa.csv")
    runnable = runnable.rename(columns={"job_name": "protein_name"})
    runnable["label_enc"] = pd.to_numeric(runnable["y_true"], errors="coerce").astype("Int64")

    parts = []
    gpu_rows = []
    for model_dir in gpu_model_dirs:
        df = load_gpu_model_dir(model_dir)
        gpu_rows.append(
            {
                "dataset": dataset_dir.name,
                "gpu": model_dir.parent.name,
                "model_dir": str(model_dir),
                "rows_loaded": len(df),
            }
        )
        if df.empty:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arrs = predict_from_features(bundle, df)
        pred_df = build_prediction_dataframe(df.index, bundle, arrs).reset_index(drop=True)
        scored = pd.concat([df.reset_index(drop=True), pred_df], axis=1)
        scored["combined_global_hgb_score"] = pd.to_numeric(
            scored["proba_positive"], errors="coerce"
        )
        scored["combined_global_hgb_pred_label_enc_threshold_0p5"] = (
            scored["combined_global_hgb_score"] >= THRESHOLD
        ).astype(int)
        scored["combined_global_hgb_pred_label_threshold_0p5"] = scored[
            "combined_global_hgb_pred_label_enc_threshold_0p5"
        ].map({1: "positive", 0: "negative"})
        scored["combined_global_hgb_estimator"] = "HistGradientBoostingClassifier"
        scored["combined_global_hgb_data_key"] = "protenix05"
        scored["combined_global_hgb_task_scene"] = "PPI/combined"
        scored.to_csv(
            out_dir / f"{model_dir.parent.name}_predictions.csv",
            index=False,
            encoding="utf-8",
            float_format="%.17g",
        )
        parts.append(scored)
        print(
            f"[DONE] {dataset_dir.name}/{model_dir.parent.name}: rows={len(scored)} "
            f"positive@0.5={int(scored['combined_global_hgb_pred_label_enc_threshold_0p5'].sum())}",
            flush=True,
        )

    all_scored = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    all_scored.to_csv(out_dir / "all_predictions.csv", index=False, encoding="utf-8", float_format="%.17g")

    eval_df = all_scored.merge(
        runnable[
            [
                "protein_name",
                "rank_by_prob",
                "row_idx",
                "pair",
                "protein_id_1",
                "protein_id_2",
                "prob",
                "y_true",
                "y",
                "label_enc",
            ]
        ],
        on="protein_name",
        how="left",
        suffixes=("", "_input"),
    )
    eval_df = eval_df.dropna(subset=["label_enc", "combined_global_hgb_score"]).copy()
    eval_df.to_csv(out_dir / "eval_pairs_threshold0p5.csv", index=False, encoding="utf-8", float_format="%.17g")

    expected_names = set(runnable["protein_name"].astype(str))
    observed_names = set(all_scored["protein_name"].astype(str)) if not all_scored.empty else set()
    missing = sorted(expected_names - observed_names)
    extra = sorted(observed_names - expected_names)
    pd.DataFrame({"protein_name": missing}).to_csv(out_dir / "missing_predictions.csv", index=False)
    pd.DataFrame({"protein_name": extra}).to_csv(out_dir / "extra_predictions.csv", index=False)
    pd.DataFrame(gpu_rows).to_csv(out_dir / "gpu_load_summary.csv", index=False)

    metrics = compute_metrics(eval_df) if not eval_df.empty else {}
    summary: dict[str, object] = {
        "dataset": dataset_dir.name,
        "dataset_dir": str(dataset_dir),
        "output_dir": str(out_dir),
        "model_bundle": str(BUNDLE_PATH),
        "task_type": "ppi",
        "task_scene": "combined",
        "estimator": "HistGradientBoostingClassifier",
        "data_key": "protenix05",
        "threshold": THRESHOLD,
        "n_gpu_model_dirs": len(gpu_model_dirs),
        "n_input_pairs": int(len(runnable)),
        "n_loaded_predictions": int(len(all_scored)),
        "n_unique_loaded_predictions": int(all_scored["protein_name"].nunique()) if not all_scored.empty else 0,
        "n_eval_pairs": int(len(eval_df)),
        "n_missing_predictions_vs_input": int(len(missing)),
        "n_extra_predictions_vs_input": int(len(extra)),
        "n_input_positive": int((runnable["label_enc"] == 1).sum()),
        "n_input_negative": int((runnable["label_enc"] == 0).sum()),
        "n_pred_positive_threshold_0p5": int(
            all_scored["combined_global_hgb_pred_label_enc_threshold_0p5"].sum()
        )
        if not all_scored.empty
        else 0,
        "n_pred_negative_threshold_0p5": int(
            len(all_scored) - all_scored["combined_global_hgb_pred_label_enc_threshold_0p5"].sum()
        )
        if not all_scored.empty
        else 0,
        "score_min": float(all_scored["combined_global_hgb_score"].min()) if not all_scored.empty else None,
        "score_max": float(all_scored["combined_global_hgb_score"].max()) if not all_scored.empty else None,
        **metrics,
    }
    (out_dir / "metrics_threshold0p5.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame([summary]).to_csv(out_dir / "metrics_threshold0p5.csv", index=False, float_format="%.17g")
    (out_dir / "processing_steps.md").write_text(
        "\n".join(
            [
                "# PPI combined-global HistGradientBoostingClassifier scoring",
                "",
                f"- Input dataset directory: `{dataset_dir}`",
                f"- Parsed Protenix output directories: `{dataset_dir / 'protenix05_outputs/gpu_*/model'}`",
                f"- Input pair table: `{dataset_dir / 'runnable_pairs_with_msa.csv'}`",
                f"- Model bundle: `{BUNDLE_PATH}`",
                "- Task: `ppi`, scene: `combined`, estimator: `HistGradientBoostingClassifier`, data-key: `protenix05`.",
                "- Score column: `combined_global_hgb_score`, from classifier `proba_positive`.",
                f"- Threshold for binary annotations and metrics: `{THRESHOLD}`.",
                "- Labels for metrics use `y_true` from `runnable_pairs_with_msa.csv`.",
                "- Output files: `gpu_*_predictions.csv`, `all_predictions.csv`, `eval_pairs_threshold0p5.csv`, `metrics_threshold0p5.csv/json`, `gpu_load_summary.csv`.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    bundle = load_sklearn_bundle(BUNDLE_PATH)
    summaries = [score_dataset(dataset_dir, bundle) for dataset_dir in DATASET_DIRS]
    pd.DataFrame(summaries).to_csv(
        ROOT / "ppi_combined_global_hgb_top_fraction_summary.csv",
        index=False,
        float_format="%.17g",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
