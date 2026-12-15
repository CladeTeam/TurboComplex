#!/usr/bin/env python3
"""Score new Protenix05 output folders with the PPI combined-global HGB model."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd


MAIN = Path("./Af3Speed/main")
BUNDLE_PATH = (
    MAIN
    / "results/PPI/combined/ml_model/saved_models/HistGradientBoostingClassifier/protenix05.joblib"
)
INPUT_DIRS = [
    Path(
        "./PLM-interact-main/analysis_outputs/"
        "protenix05_human_prob_ge_0p8_2026-04-29_14-22-25"
    ),
    Path(
        "./PLM-interact-main/analysis_outputs/"
        "protenix05_micro_prob_ge_0p95_2026-04-29_14-22-25"
    ),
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


DROP_OLD_PREDICTION_COLUMNS = [
    "pred_label",
    "pred_label_enc",
    "proba_positive",
    "decision_function",
    "combined_ppi_score",
    "selected_score",
    "pred_label_enc_by_threshold",
    "pred_label_by_threshold",
]


def score_file(path: Path, out_path: Path, bundle: dict) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(path)
    features = df.drop(columns=[c for c in DROP_OLD_PREDICTION_COLUMNS if c in df.columns])
    missing_features = [c for c in bundle["feature_names"] if c not in features.columns]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arrs = predict_from_features(bundle, features)
    pred_df = build_prediction_dataframe(features.index, bundle, arrs).reset_index(drop=True)
    scored = pd.concat([features.reset_index(drop=True), pred_df], axis=1)

    if "proba_positive" in scored.columns:
        scored["combined_global_hgb_score"] = pd.to_numeric(scored["proba_positive"], errors="coerce")
        score_source = "proba_positive"
    elif "decision_function" in scored.columns:
        scored["combined_global_hgb_score"] = pd.to_numeric(scored["decision_function"], errors="coerce")
        score_source = "decision_function"
    else:
        scored["combined_global_hgb_score"] = pd.to_numeric(scored["pred_label_enc"], errors="coerce")
        score_source = "pred_label_enc"

    scored["combined_global_hgb_pred_label_enc_threshold_0p5"] = (
        scored["combined_global_hgb_score"] >= THRESHOLD
    ).astype(int)
    scored["combined_global_hgb_pred_label_threshold_0p5"] = scored[
        "combined_global_hgb_pred_label_enc_threshold_0p5"
    ].map({1: "positive", 0: "negative"})
    scored["combined_global_hgb_estimator"] = "HistGradientBoostingClassifier"
    scored["combined_global_hgb_data_key"] = "protenix05"
    scored["combined_global_hgb_task_scene"] = "PPI/combined"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_path, index=False, encoding="utf-8", float_format="%.17g")

    summary = {
        "input_csv": str(path),
        "output_csv": str(out_path),
        "n_rows": int(len(scored)),
        "score_column": "combined_global_hgb_score",
        "score_source": score_source,
        "threshold": THRESHOLD,
        "n_pred_positive_threshold_0p5": int(
            scored["combined_global_hgb_pred_label_enc_threshold_0p5"].sum()
        ),
        "n_pred_negative_threshold_0p5": int(
            len(scored) - scored["combined_global_hgb_pred_label_enc_threshold_0p5"].sum()
        ),
        "missing_model_features": missing_features,
    }
    return scored, summary


def run_one_root(root: Path, bundle: dict) -> dict[str, object]:
    source_dir = root / "ppi_ml_random_forest"
    out_dir = root / OUT_SUBDIR
    gpu_files = sorted(source_dir.glob("gpu_*_predictions.csv"))
    if not gpu_files:
        raise FileNotFoundError(f"no gpu prediction CSVs found under {source_dir}")

    all_scored = []
    file_summaries = []
    for gpu_csv in gpu_files:
        out_csv = out_dir / gpu_csv.name
        scored, summary = score_file(gpu_csv, out_csv, bundle)
        all_scored.append(scored)
        file_summaries.append(summary)
        print(
            f"[DONE] {root.name}/{gpu_csv.name}: rows={summary['n_rows']} "
            f"positive@0.5={summary['n_pred_positive_threshold_0p5']}",
            flush=True,
        )

    all_df = pd.concat(all_scored, ignore_index=True, sort=False)
    all_csv = out_dir / "all_predictions.csv"
    all_df.to_csv(all_csv, index=False, encoding="utf-8", float_format="%.17g")

    summary = {
        "dataset_root": str(root),
        "source_dir": str(source_dir),
        "output_dir": str(out_dir),
        "model_bundle": str(BUNDLE_PATH),
        "task_type": "ppi",
        "task_scene": "combined",
        "estimator": "HistGradientBoostingClassifier",
        "data_key": "protenix05",
        "threshold": THRESHOLD,
        "score_column": "combined_global_hgb_score",
        "n_gpu_files": len(gpu_files),
        "n_rows_total": int(len(all_df)),
        "n_pred_positive_threshold_0p5": int(
            all_df["combined_global_hgb_pred_label_enc_threshold_0p5"].sum()
        ),
        "n_pred_negative_threshold_0p5": int(
            len(all_df) - all_df["combined_global_hgb_pred_label_enc_threshold_0p5"].sum()
        ),
        "all_predictions_csv": str(all_csv),
        "files": file_summaries,
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "processing_steps.md").write_text(
        "\n".join(
            [
                "# PPI combined-global HistGradientBoostingClassifier scoring",
                "",
                f"- Input root: `{root}`",
                f"- Source CSVs: `{source_dir}/gpu_*_predictions.csv`",
                f"- Model bundle: `{BUNDLE_PATH}`",
                "- Task: `ppi`, scene: `combined`, estimator: `HistGradientBoostingClassifier`, data-key: `protenix05`.",
                "- Score column: `combined_global_hgb_score`, copied from classifier `proba_positive` when available.",
                f"- Fixed threshold annotation: `{THRESHOLD}`.",
                "- Existing RandomForest prediction columns were removed before re-scoring; original structural feature columns were reused.",
                f"- Combined output: `{all_csv}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    bundle = load_sklearn_bundle(BUNDLE_PATH)
    summaries = [run_one_root(root, bundle) for root in INPUT_DIRS]
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
