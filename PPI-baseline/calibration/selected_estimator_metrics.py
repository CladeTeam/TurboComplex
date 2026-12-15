#!/usr/bin/env python3
"""Run selected-estimator PPI and DockQ fitted scores with fixed-threshold metrics."""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


MAIN = Path("./TC-PPI/stage2")
BASE = Path("./PPI-baseline")
CALIBRATION = BASE / "calibration"
OUT_ROOT = CALIBRATION / "selected_estimators_threshold0p5"
THRESHOLD = 0.5
DATASETS = ("ecoliphage", "human")
DATA_KEYS = ("af3", "boltz1", "boltz2", "chai1", "openfold3", "protenix05", "protenix10")

if str(MAIN) not in sys.path:
    sys.path.insert(0, str(MAIN))

from util.ml_bundle import (  # noqa: E402
    build_prediction_dataframe,
    load_sklearn_bundle,
    predict_from_features,
)


def canonical_pair(pair: str) -> str:
    parts = str(pair).strip().split("_")
    if len(parts) != 2:
        return str(pair).strip()
    return "_".join(sorted(parts))


def read_labels(dataset: str) -> pd.DataFrame:
    if dataset == "ecoliphage":
        path = BASE.parent / "IPMS" / "splits_with_seq" / "test.tsv"
        raw = pd.read_csv(path, sep="\t", usecols=["A_rep", "B_rep", "label"])
        df = pd.DataFrame(
            {
                "pair": raw["A_rep"].astype(str).str.strip()
                + "_"
                + raw["B_rep"].astype(str).str.strip(),
                "label": raw["label"],
            }
        )
        df["label_enc"] = pd.to_numeric(df["label"], errors="coerce").astype("Int64")
        df["label"] = df["label_enc"].map({1: "positive", 0: "negative"})
    elif dataset == "human":
        path = BASE / "human_raw" / "positives_and_negatives.tsv"
        df = pd.read_csv(path, sep="\t")
        df = df.rename(columns={"Protein pairs": "pair", "Category": "label"})
        df["label"] = df["label"].astype(str).str.lower()
        df["label_enc"] = df["label"].map({"positive": 1, "negative": 0}).astype("Int64")
    else:
        raise ValueError(dataset)
    df["pair_key"] = df["pair"].map(canonical_pair)
    df = df.dropna(subset=["label_enc"]).drop_duplicates("pair_key", keep="first")
    return df[["pair_key", "pair", "label", "label_enc"]]


def rank_series(values: pd.Series, *, ascending: bool) -> pd.Series:
    return values.rank(method="min", ascending=ascending)


def select_ppi_models() -> tuple[dict[str, str], str, pd.DataFrame]:
    path = MAIN / "results/PPI/combined/ml_model/leaderboard.csv"
    lb = pd.read_csv(path)
    rows = []
    for data_key, group in lb.groupby("dataset", sort=True):
        group = group.copy()
        group["rank_ap"] = rank_series(group["mean_ap"], ascending=False)
        group["rank_roc_auc"] = rank_series(group["mean_roc_auc"], ascending=False)
        group["balanced_rank"] = (group["rank_ap"] + group["rank_roc_auc"]) / 2.0
        group["tie_break_score"] = (group["mean_ap"] + group["mean_roc_auc"]) / 2.0
        rows.append(group)
    ranked = pd.concat(rows, ignore_index=True)

    per_key = {}
    for data_key, group in ranked.groupby("dataset", sort=True):
        best = group.sort_values(
            ["balanced_rank", "tie_break_score"], ascending=[True, False]
        ).iloc[0]
        per_key[str(data_key)] = str(best["sklearn_model"])

    ranked["global_balanced_rank"] = ranked.groupby("sklearn_model")["balanced_rank"].transform("mean")
    ranked["global_tie_break_score"] = ranked.groupby("sklearn_model")["tie_break_score"].transform("mean")
    global_table = (
        ranked.groupby("sklearn_model", as_index=False)
        .agg(
            avg_mean_ap=("mean_ap", "mean"),
            avg_mean_roc_auc=("mean_roc_auc", "mean"),
            avg_balanced_rank=("balanced_rank", "mean"),
            avg_tie_break_score=("tie_break_score", "mean"),
        )
        .sort_values(["avg_balanced_rank", "avg_tie_break_score"], ascending=[True, False])
    )
    global_estimator = str(global_table.iloc[0]["sklearn_model"])

    selected = ranked.copy()
    selected["selection_task"] = "ppi_combined"
    selected["selection_rule"] = "rank mean_ap desc and mean_roc_auc desc; minimize average rank; tie-break by average metric value"
    selected["per_datakey_selected"] = selected.apply(
        lambda r: per_key[str(r["dataset"])] == str(r["sklearn_model"]), axis=1
    )
    selected["global_selected"] = selected["sklearn_model"] == global_estimator
    return per_key, global_estimator, selected


def select_species_ppi_models() -> tuple[dict[str, dict[str, str]], dict[str, str], pd.DataFrame]:
    selected_tables = []
    per_dataset_key: dict[str, dict[str, str]] = {}
    global_by_dataset: dict[str, str] = {}

    for species in DATASETS:
        path = MAIN / "results/PPI" / species / "ml_model/leaderboard.csv"
        lb = pd.read_csv(path)
        rows = []
        for data_key, group in lb.groupby("dataset", sort=True):
            group = group.copy()
            group["species"] = species
            group["rank_ap"] = rank_series(group["mean_ap"], ascending=False)
            group["rank_roc_auc"] = rank_series(group["mean_roc_auc"], ascending=False)
            group["balanced_rank"] = (group["rank_ap"] + group["rank_roc_auc"]) / 2.0
            group["tie_break_score"] = (group["mean_ap"] + group["mean_roc_auc"]) / 2.0
            rows.append(group)
        ranked = pd.concat(rows, ignore_index=True)

        per_dataset_key[species] = {}
        for data_key, group in ranked.groupby("dataset", sort=True):
            best = group.sort_values(
                ["balanced_rank", "tie_break_score"], ascending=[True, False]
            ).iloc[0]
            per_dataset_key[species][str(data_key)] = str(best["sklearn_model"])

        global_table = (
            ranked.groupby("sklearn_model", as_index=False)
            .agg(
                avg_mean_ap=("mean_ap", "mean"),
                avg_mean_roc_auc=("mean_roc_auc", "mean"),
                avg_balanced_rank=("balanced_rank", "mean"),
                avg_tie_break_score=("tie_break_score", "mean"),
            )
            .sort_values(["avg_balanced_rank", "avg_tie_break_score"], ascending=[True, False])
        )
        global_by_dataset[species] = str(global_table.iloc[0]["sklearn_model"])

        ranked["selection_task"] = f"ppi_species_{species}"
        ranked["selection_rule"] = "species-specific PPI: rank mean_ap desc and mean_roc_auc desc; minimize average rank; tie-break by average metric value"
        ranked["per_datakey_selected"] = ranked.apply(
            lambda r: per_dataset_key[species][str(r["dataset"])] == str(r["sklearn_model"]), axis=1
        )
        ranked["global_selected"] = ranked["sklearn_model"] == global_by_dataset[species]
        selected_tables.append(ranked)

    return per_dataset_key, global_by_dataset, pd.concat(selected_tables, ignore_index=True)


def select_dockq_models() -> tuple[dict[str, str], str, pd.DataFrame]:
    path = MAIN / "results/foldbench/protein-protein/ml_model/leaderboard.csv"
    lb = pd.read_csv(path)
    rows = []
    for data_key, group in lb.groupby("dataset", sort=True):
        group = group.copy()
        group["rank_r2"] = rank_series(group["mean_r2"], ascending=False)
        group["rank_rmse"] = rank_series(group["mean_rmse"], ascending=True)
        group["rank_mae"] = rank_series(group["mean_mae"], ascending=True)
        group["balanced_rank"] = (group["rank_r2"] + group["rank_rmse"] + group["rank_mae"]) / 3.0
        group["tie_break_score"] = group["mean_r2"] - group["mean_rmse"] - group["mean_mae"]
        rows.append(group)
    ranked = pd.concat(rows, ignore_index=True)

    per_key = {}
    for data_key, group in ranked.groupby("dataset", sort=True):
        best = group.sort_values(
            ["balanced_rank", "tie_break_score"], ascending=[True, False]
        ).iloc[0]
        per_key[str(data_key)] = str(best["sklearn_model"])

    global_table = (
        ranked.groupby("sklearn_model", as_index=False)
        .agg(
            avg_mean_r2=("mean_r2", "mean"),
            avg_mean_rmse=("mean_rmse", "mean"),
            avg_mean_mae=("mean_mae", "mean"),
            avg_balanced_rank=("balanced_rank", "mean"),
            avg_tie_break_score=("tie_break_score", "mean"),
        )
        .sort_values(["avg_balanced_rank", "avg_tie_break_score"], ascending=[True, False])
    )
    global_estimator = str(global_table.iloc[0]["sklearn_model"])

    selected = ranked.copy()
    selected["selection_task"] = "dockq_protein_protein"
    selected["selection_rule"] = "rank mean_r2 desc, mean_rmse asc, mean_mae asc; minimize average rank; tie-break by r2-rmse-mae"
    selected["per_datakey_selected"] = selected.apply(
        lambda r: per_key[str(r["dataset"])] == str(r["sklearn_model"]), axis=1
    )
    selected["global_selected"] = selected["sklearn_model"] == global_estimator
    return per_key, global_estimator, selected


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
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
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
        precision = tp / (tp + fp) if (tp + fp) else 0.0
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


def metrics_from_scores(eval_df: pd.DataFrame, score_col: str) -> dict[str, float]:
    y_true = [int(x) for x in eval_df["label_enc"].tolist()]
    scores = [float(x) for x in eval_df[score_col].tolist()]
    y_pred = [1 if s >= THRESHOLD else 0 for s in scores]
    out = {
        "threshold": THRESHOLD,
        "threshold_source": "fixed",
        "roc_auc": roc_auc(y_true, scores),
        "pr_auc": pr_auc(y_true, scores),
    }
    out.update(confusion(y_true, y_pred))
    out.update(top_fraction_metrics(y_true, scores))
    return out


def clean_input_features(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [
        "pred_dockq",
        "pred_label",
        "pred_label_enc",
        "proba_positive",
        "decision_function",
        "combined_ppi_score",
        "selected_score",
        "pred_label_enc_by_threshold",
        "pred_label_by_threshold",
        "pair",
        "label",
        "label_enc",
    ]
    return df.drop(columns=[c for c in drop_cols if c in df.columns])


def bundle_path(task: str, estimator: str, data_key: str, dataset: str | None = None) -> Path:
    if task == "ppi":
        return MAIN / "results/PPI/combined/ml_model/saved_models" / estimator / f"{data_key}.joblib"
    if task == "ppi_species":
        if dataset is None:
            raise ValueError("dataset is required for ppi_species")
        return MAIN / "results/PPI" / dataset / "ml_model/saved_models" / estimator / f"{data_key}.joblib"
    if task == "dockq":
        return MAIN / "results/foldbench/protein-protein/ml_model/saved_models" / estimator / f"{data_key}.joblib"
    raise ValueError(task)


def run_one_suite(
    *,
    suite_name: str,
    task: str,
    estimator_by_key: dict[str, str] | dict[str, dict[str, str]],
    selection_kind: str,
    labels_by_dataset: dict[str, pd.DataFrame],
) -> None:
    out_dir = OUT_ROOT / suite_name
    pred_dir = out_dir / "predictions"
    eval_dir = out_dir / "eval_pairs"
    metrics_dir = out_dir / "metrics"
    missing_dir = out_dir / "missing"
    for d in (pred_dir, eval_dir, metrics_dir, missing_dir):
        d.mkdir(parents=True, exist_ok=True)

    metrics_rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        labels = labels_by_dataset[dataset]
        label_pairs = set(labels["pair_key"])
        for data_key in DATA_KEYS:
            if task == "ppi_species":
                estimator = estimator_by_key[dataset][data_key]  # type: ignore[index]
            else:
                estimator = estimator_by_key[data_key]  # type: ignore[index]
            source = CALIBRATION / "predictions" / f"{dataset}_{data_key}_dockq_predictions.csv"
            bp = bundle_path(task, estimator, data_key, dataset=dataset)
            base = {
                "suite": suite_name,
                "task": task,
                "selection_kind": selection_kind,
                "dataset": dataset,
                "model": data_key,
                "data_key": data_key,
                "estimator": estimator,
                "bundle_path": str(bp),
                "source_feature_csv": str(source),
                "threshold": THRESHOLD,
                "threshold_source": "fixed",
            }
            if not source.is_file() or not bp.is_file():
                reason = "missing source feature CSV" if not source.is_file() else "missing model bundle"
                metrics_rows.append({**base, "status": "skip", "reason": reason})
                print(f"[SKIP] {suite_name} {dataset}/{data_key}: {reason}", flush=True)
                continue

            source_df = pd.read_csv(source)
            features = clean_input_features(source_df)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bundle = load_sklearn_bundle(bp)
                arrs = predict_from_features(bundle, features)
            pred_df = build_prediction_dataframe(features.index, bundle, arrs).reset_index(drop=True)
            scored = pd.concat([features.reset_index(drop=True), pred_df], axis=1)

            if task in {"ppi", "ppi_species"}:
                if "proba_positive" in scored.columns:
                    scored["selected_score"] = pd.to_numeric(scored["proba_positive"], errors="coerce")
                    score_source = "proba_positive"
                elif "decision_function" in scored.columns:
                    scored["selected_score"] = pd.to_numeric(scored["decision_function"], errors="coerce")
                    score_source = "decision_function"
                else:
                    scored["selected_score"] = pd.to_numeric(scored["pred_label_enc"], errors="coerce")
                    score_source = "pred_label_enc"
            else:
                scored["selected_score"] = pd.to_numeric(scored["pred_dockq"], errors="coerce")
                score_source = "pred_dockq"

            scored = scored.merge(labels, on="pair_key", how="left", suffixes=("", "_label"))
            eval_df = scored.dropna(subset=["label_enc", "selected_score"]).copy()
            eval_df["label_enc"] = pd.to_numeric(eval_df["label_enc"], errors="coerce")
            eval_df["selected_score"] = pd.to_numeric(eval_df["selected_score"], errors="coerce")
            eval_df = eval_df.dropna(subset=["label_enc", "selected_score"]).copy()
            eval_df["pred_label_enc_by_threshold"] = np.where(
                eval_df["selected_score"] >= THRESHOLD, 1, 0
            )
            eval_df["pred_label_by_threshold"] = np.where(
                eval_df["pred_label_enc_by_threshold"] == 1, "positive", "negative"
            )
            missing = sorted(label_pairs - set(scored["pair_key"]))

            pred_path = pred_dir / f"{dataset}_{data_key}_{suite_name}_predictions.csv"
            eval_path = eval_dir / f"{dataset}_{data_key}_{suite_name}_eval_pairs_threshold0p5.csv"
            missing_path = missing_dir / f"{dataset}_{data_key}_{suite_name}_missing_pairs.csv"
            metrics_path = metrics_dir / f"{dataset}_{data_key}_{suite_name}_metrics_threshold0p5.json"

            scored.to_csv(pred_path, index=False, encoding="utf-8", float_format="%.17g")
            eval_df.to_csv(eval_path, index=False, encoding="utf-8", float_format="%.17g")
            pd.DataFrame({"pair_key": missing}).to_csv(missing_path, index=False)

            metrics = {
                **base,
                "status": "ok",
                "score_column": "selected_score",
                "score_source": score_source,
                "n_predictions": len(scored),
                "n_label_pairs": len(labels),
                "n_pairs_evaluated": len(eval_df),
                "n_missing_pairs_vs_labels": len(missing),
                "prediction_csv": str(pred_path),
                "eval_pairs_csv": str(eval_path),
                "missing_csv": str(missing_path),
                **metrics_from_scores(eval_df, "selected_score"),
            }
            metrics_path.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            metrics_rows.append(metrics)
            print(
                f"[DONE] {suite_name} {dataset}/{data_key}: estimator={estimator} "
                f"eval={len(eval_df)} pr_auc={metrics['pr_auc']:.6f} roc_auc={metrics['roc_auc']:.6f}",
                flush=True,
            )

    metrics_all = pd.DataFrame(metrics_rows)
    ordered = [
        "suite",
        "task",
        "selection_kind",
        "dataset",
        "model",
        "data_key",
        "status",
        "estimator",
        "n_predictions",
        "n_label_pairs",
        "n_pairs_evaluated",
        "n_missing_pairs_vs_labels",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "mcc",
        "threshold",
        "threshold_source",
        "tp",
        "tn",
        "fp",
        "fn",
        "recall@10%",
        "recall@20%",
        "recall@30%",
        "recall@40%",
        "recall@50%",
        "recall@60%",
        "recall@70%",
        "recall@80%",
        "recall@90%",
        "enrichment@10%",
        "enrichment@20%",
        "enrichment@30%",
        "enrichment@40%",
        "enrichment@50%",
        "enrichment@60%",
        "enrichment@70%",
        "enrichment@80%",
        "enrichment@90%",
        "score_column",
        "score_source",
        "reason",
        "bundle_path",
        "source_feature_csv",
        "prediction_csv",
        "eval_pairs_csv",
        "missing_csv",
    ]
    cols = [c for c in ordered if c in metrics_all.columns] + [
        c for c in metrics_all.columns if c not in ordered
    ]
    metrics_all[cols].to_csv(metrics_dir / f"metrics_all_{suite_name}.csv", index=False, float_format="%.17g")
    return None


def write_selection_notes(
    ppi_per_key: dict[str, str],
    ppi_global: str,
    species_per_key: dict[str, dict[str, str]],
    species_global: dict[str, str],
    dockq_per_key: dict[str, str],
    dockq_global: str,
    ppi_selection: pd.DataFrame,
    species_selection: pd.DataFrame,
    dockq_selection: pd.DataFrame,
) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ppi_selection.to_csv(OUT_ROOT / "ppi_combined_estimator_selection_table.csv", index=False, float_format="%.17g")
    species_selection.to_csv(OUT_ROOT / "ppi_species_estimator_selection_table.csv", index=False, float_format="%.17g")
    dockq_selection.to_csv(OUT_ROOT / "dockq_estimator_selection_table.csv", index=False, float_format="%.17g")

    summary_rows = []
    for data_key in DATA_KEYS:
        summary_rows.append(
            {
                "task": "ppi_combined",
                "dataset": "combined_train",
                "data_key": data_key,
                "per_datakey_best_estimator": ppi_per_key[data_key],
                "global_best_estimator": ppi_global,
            }
        )
        for species in DATASETS:
            summary_rows.append(
                {
                    "task": "ppi_species",
                    "dataset": species,
                    "data_key": data_key,
                    "per_datakey_best_estimator": species_per_key[species][data_key],
                    "global_best_estimator": species_global[species],
                }
            )
        summary_rows.append(
            {
                "task": "dockq",
                "dataset": "foldbench_protein_protein_train",
                "data_key": data_key,
                "per_datakey_best_estimator": dockq_per_key[data_key],
                "global_best_estimator": dockq_global,
            }
        )
    pd.DataFrame(summary_rows).to_csv(OUT_ROOT / "selected_estimators_summary.csv", index=False)

    lines = [
        "# Selected Estimator PPI Metrics",
        "",
        f"- Python: `{sys.executable}`",
        f"- Af3Speed main: `{MAIN}`",
        f"- Source de-duplicated feature CSVs: `{CALIBRATION / 'predictions/*_dockq_predictions.csv'}`",
        f"- Binary threshold for all downstream metrics: fixed `{THRESHOLD}`.",
        "- Labels: ecoliphage uses `IPMS/splits_with_seq/test.tsv`; human uses `baseline/human_raw/positives_and_negatives.tsv`.",
        "",
        "## Selection Rules",
        "",
        "- PPI combined classifier: rank each estimator within each data-key by `mean_ap` descending and `mean_roc_auc` descending, minimize the average of the two ranks. Ties use `(mean_ap + mean_roc_auc) / 2`.",
        "- PPI species-specific classifier: same PPI rule, but `human` and `ecoliphage` use their own `results/PPI/<species>/ml_model/leaderboard.csv` and saved model directory.",
        "- DockQ protein-protein regressor: rank each estimator within each data-key by `mean_r2` descending, `mean_rmse` ascending, and `mean_mae` ascending, minimize the average of the three ranks. Ties use `mean_r2 - mean_rmse - mean_mae`.",
        "- Global estimator: apply the same rank score, averaged over all seven data-key values. For PPI species-specific, this global choice is made separately inside each species.",
        "",
        "## Selected Models",
        "",
        "| task | dataset/train scope | data-key | per data-key best | global best |",
        "|---|---|---|---|---|",
    ]
    for data_key in DATA_KEYS:
        lines.append(f"| PPI combined | combined | {data_key} | {ppi_per_key[data_key]} | {ppi_global} |")
    for species in DATASETS:
        for data_key in DATA_KEYS:
            lines.append(
                f"| PPI species-specific | {species} | {data_key} | {species_per_key[species][data_key]} | {species_global[species]} |"
            )
    for data_key in DATA_KEYS:
        lines.append(f"| DockQ protein-protein | FoldBench protein-protein | {data_key} | {dockq_per_key[data_key]} | {dockq_global} |")
    lines.extend(
        [
            "",
            "## Output Suites",
            "",
            "- `ppi_per_datakey_best_threshold0p5`: PPI combined score, each data-key uses its own selected classifier.",
            "- `ppi_global_best_threshold0p5`: PPI combined score, every data-key uses the global selected classifier.",
            "- `ppi_species_per_datakey_best_threshold0p5`: species-specific PPI score, each species/data-key uses its own selected classifier.",
            "- `ppi_species_global_best_threshold0p5`: species-specific PPI score, each species uses its own global selected classifier for all data-key values.",
            "- `dockq_per_datakey_best_threshold0p5`: DockQ fitted score, each data-key uses its own selected regressor.",
            "- `dockq_global_best_threshold0p5`: DockQ fitted score, every data-key uses the global selected regressor.",
        ]
    )
    (OUT_ROOT / "processing_steps.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    labels_by_dataset = {dataset: read_labels(dataset) for dataset in DATASETS}

    ppi_per_key, ppi_global, ppi_selection = select_ppi_models()
    species_per_key, species_global, species_selection = select_species_ppi_models()
    dockq_per_key, dockq_global, dockq_selection = select_dockq_models()
    write_selection_notes(
        ppi_per_key,
        ppi_global,
        species_per_key,
        species_global,
        dockq_per_key,
        dockq_global,
        ppi_selection,
        species_selection,
        dockq_selection,
    )

    suites = [
        ("ppi_per_datakey_best_threshold0p5", "ppi", ppi_per_key, "per_datakey_best"),
        ("ppi_global_best_threshold0p5", "ppi", {k: ppi_global for k in DATA_KEYS}, "global_best"),
        ("ppi_species_per_datakey_best_threshold0p5", "ppi_species", species_per_key, "species_per_datakey_best"),
        (
            "ppi_species_global_best_threshold0p5",
            "ppi_species",
            {species: {k: species_global[species] for k in DATA_KEYS} for species in DATASETS},
            "species_global_best",
        ),
        ("dockq_per_datakey_best_threshold0p5", "dockq", dockq_per_key, "per_datakey_best"),
        ("dockq_global_best_threshold0p5", "dockq", {k: dockq_global for k in DATA_KEYS}, "global_best"),
    ]
    for suite_name, task, estimator_by_key, selection_kind in suites:
        print(f"[SUITE] {suite_name}", flush=True)
        run_one_suite(
            suite_name=suite_name,
            task=task,
            estimator_by_key=estimator_by_key,
            selection_kind=selection_kind,
            labels_by_dataset=labels_by_dataset,
        )
    print(f"[ALL DONE] wrote {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
