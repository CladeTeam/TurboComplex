"""
PPI 二分类：用置信度等数值特征预测 ``label``（positive / negative），
对齐 ``regression.py`` 中 ``--ml-cv-benchmark`` 的多估计器 5 折交叉验证与输出布局。

默认依次处理 ``results/PPI/ecoliphage`` 与 ``results/PPI/human`` 下全部
``<task>-ppi-*_mysetting_dockq.csv``，结果分别写入各目录 ``ml_model/``。
也可通过 ``--ppi-task combined`` 将两个任务中同名 PPI 模型的 CSV 合并后训练。
``--save-trained-models`` 时额外将全量重训的模型保存到
``ml_model/saved_models/<估计器名>/<ppi 模型名>.joblib``，由 ``scripts/predict_ppi_ml.py`` 加载推理。
"""
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

_MAIN = Path(__file__).resolve().parent
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))
from util.ml_bundle import (  # noqa: E402
    build_bundle_dict,
    save_sklearn_bundle,
)
PPI_ECOLIPHAGE_DIR = _MAIN / "results" / "PPI" / "ecoliphage"
PPI_HUMAN_DIR = _MAIN / "results" / "PPI" / "human"
PPI_COMBINED_DIR = _MAIN / "results" / "PPI" / "combined"
PPI_DOCKQ_SUFFIX = "_mysetting_dockq"

TARGET = "label"
ML_CV_N_SPLITS = 5
FEATURE_MIN_NONNULL_FRAC = 0.5

EXCLUDE_COLS = {
    "protein_name",
    "pair_key",
    "grid_config",
    "recycles",
    "diffusion_step",
    "timing_duration_seconds",
    "dockq_score",
    "lrmsd",
    "irmsd",
    "fnat",
    "fnonnat",
    "f1_score",
    "nat_correct",
    "nat_total",
    "nonnat_count",
    "model_total",
    "clashes",
    TARGET,
}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """数值特征列：排除 EXCLUDE_COLS、object 列、常数列、非空比例过低的列。"""
    exclude = EXCLUDE_COLS | set(df.select_dtypes(include=["object"]).columns)
    cand = [c for c in df.columns if c not in exclude and c != TARGET]
    numeric = df[cand].select_dtypes(include=[np.number])
    n = len(df)
    feature_cols = []
    for c in numeric.columns:
        if df[c].nunique() <= 1:
            continue
        if n > 0 and df[c].notna().sum() / n < FEATURE_MIN_NONNULL_FRAC:
            continue
        feature_cols.append(c)
    return feature_cols


def infer_ppi_model_name(csv_path: Path) -> str:
    """如 ``ecoliphage-ppi-boltz1_mysetting_dockq`` → ``boltz1``。"""
    stem = csv_path.stem
    lo = stem.find("-ppi-")
    if lo < 0:
        return stem.replace(" ", "_")
    rest = stem[lo + len("-ppi-") :]
    suf = PPI_DOCKQ_SUFFIX
    if rest.endswith(suf):
        rest = rest[: -len(suf)]
    return rest or stem.replace(" ", "_")


def iter_ppi_csvs(root: Path) -> list[Path]:
    """``human-ppi-*_mysetting_dockq.csv`` / ``ecoliphage-ppi-*_mysetting_dockq.csv``。"""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []
    pat = f"{root.name}-ppi-*{PPI_DOCKQ_SUFFIX}.csv"
    return sorted(root.glob(pat), key=lambda p: p.name.lower())


def prepare_classification_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame | None, np.ndarray | None, list[str], str | None, dict | None]:
    """
    返回 ``X``, ``y``（整数 0/1+）, ``feature_names``, ``error``,
    以及 ``meta``（含 ``label_encoder`` 映射说明）；失败时 ``X`` 等为 None。
    """
    if TARGET not in df.columns:
        return None, None, [], "no label column", None
    df = df.dropna(subset=[TARGET])
    if df.empty:
        return None, None, [], "empty after dropna", None
    le = LabelEncoder()
    y_raw = df[TARGET].astype(str).str.strip()
    try:
        y = le.fit_transform(y_raw)
    except (ValueError, TypeError):
        return None, None, [], "label encode failed", None
    if np.unique(y).size < 2:
        return None, None, [], "single class", None

    features = get_feature_columns(df)
    if not features:
        return None, None, [], "no features", None
    use_cols = features + [TARGET]
    work = df[use_cols].copy()
    work["_y_enc"] = y
    clean = work.dropna(subset=features)
    if len(clean) < 10:
        return None, None, [], "too few samples", None
    still_features = [c for c in features if clean[c].nunique() > 1]
    if not still_features:
        return None, None, [], "no varying features", None
    X = clean[still_features].copy()
    y_clean = clean["_y_enc"].to_numpy(dtype=int)
    meta = {
        "label_encoder_classes": le.classes_.tolist(),
        "label_encoding": {str(c): int(i) for i, c in enumerate(le.classes_)},
    }
    return X, y_clean, still_features, None, meta


def prepare_classification_data(
    csv_path: Path,
) -> tuple[pd.DataFrame | None, np.ndarray | None, list[str], str | None, dict | None]:
    """从单个 CSV 准备分类训练数据。"""
    return prepare_classification_dataframe(pd.read_csv(csv_path))


def read_combined_ppi_frame(csv_paths: list[Path]) -> pd.DataFrame:
    """读取并合并多个 PPI CSV；只保留所有 CSV 都具备的公共列。"""
    frames: list[pd.DataFrame] = []
    common_cols: set[str] | None = None
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        df["_source_ppi_task"] = csv_path.parent.name
        df["_source_csv"] = str(csv_path.resolve())
        cols = set(df.columns)
        common_cols = cols if common_cols is None else common_cols & cols
        frames.append(df)
    if not frames or common_cols is None:
        return pd.DataFrame()
    ordered_cols = [c for c in frames[0].columns if c in common_cols]
    return pd.concat([df[ordered_cols] for df in frames], ignore_index=True)


def iter_combined_ppi_csv_groups(
    roots: list[Path],
) -> list[tuple[str, list[Path]]]:
    """按 PPI 模型名将多个任务目录下的 CSV 配对/分组。"""
    grouped: dict[str, list[Path]] = {}
    for root in roots:
        for csv_path in iter_ppi_csvs(root):
            grouped.setdefault(infer_ppi_model_name(csv_path), []).append(csv_path)
    return [
        (model_key, sorted(paths, key=lambda p: (p.parent.name, p.name.lower())))
        for model_key, paths in sorted(grouped.items())
        if len(paths) >= 2
    ]


def build_ml_classifiers(fast: bool) -> list[tuple[str, object]]:
    """与 regression 中估计器覆盖面相当的分类器列表；目录名 = sklearn 类名。"""
    rs = 42

    def pipe_scaled(clf) -> Pipeline:
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    ests: list[tuple[str, object]] = [
        (
            "LogisticRegression",
            pipe_scaled(
                LogisticRegression(
                    max_iter=2000,
                    random_state=rs,
                    class_weight="balanced",
                    solver="lbfgs",
                )
            ),
        ),
        (
            "RidgeClassifier",
            pipe_scaled(RidgeClassifier(random_state=rs, class_weight="balanced")),
        ),
        (
            "LinearSVC",
            pipe_scaled(
                LinearSVC(
                    random_state=rs,
                    class_weight="balanced",
                    max_iter=5000,
                    dual="auto",
                )
            ),
        ),
    ]
    if not fast:
        ests.append(
            (
                "SVC",
                pipe_scaled(
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        random_state=rs,
                        class_weight="balanced",
                        probability=False,
                    )
                ),
            )
        )
    ests.append(
        (
            "KNeighborsClassifier",
            pipe_scaled(
                KNeighborsClassifier(n_neighbors=5, weights="distance")
            ),
        )
    )
    if not fast:
        ests.append(
            (
                "MLPClassifier",
                pipe_scaled(
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        random_state=rs,
                        max_iter=2000,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=20,
                    )
                ),
            )
        )
    ests.extend(
        [
            (
                "RandomForestClassifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=12,
                    random_state=rs,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
            (
                "ExtraTreesClassifier",
                ExtraTreesClassifier(
                    n_estimators=150,
                    max_depth=12,
                    random_state=rs,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
            (
                "GradientBoostingClassifier",
                GradientBoostingClassifier(
                    random_state=rs,
                    max_depth=4,
                    n_estimators=120,
                    learning_rate=0.08,
                ),
            ),
            (
                "HistGradientBoostingClassifier",
                HistGradientBoostingClassifier(
                    random_state=rs,
                    max_depth=8,
                    max_iter=200,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    return ests


BenchmarkInput = Path | tuple[str, list[Path]]


def run_ml_classification_cv_benchmark(
    csv_files: list[BenchmarkInput],
    ml_result_dir: Path,
    fast: bool = False,
    *,
    save_trained: bool = False,
    ppi_task_name: str = "unknown",
) -> None:
    """多分类器 × 多 CSV：StratifiedKFold；按类名分子目录写 cv_per_dataset 与 leaderboard。

    若 ``save_trained`` 为 True，在每个成功完成 CV 的估计器上于全量数据上重训并保存到
    ``<ml_result_dir>/saved_models/<估计器名>/<ppi_model_key>.joblib``。
    """
    ml_result_dir = Path(ml_result_dir).expanduser().resolve()
    ml_result_dir.mkdir(parents=True, exist_ok=True)
    saved_root = ml_result_dir / "saved_models"

    scoring = {
        "roc_auc": "roc_auc",
        "ap": "average_precision",
        "bal_acc": "balanced_accuracy",
        "f1_macro": "f1_macro",
    }
    estimators = build_ml_classifiers(fast=fast)
    per_model_rows: dict[str, list[dict]] = {name: [] for name, _ in estimators}
    leaderboard_rows: list[dict] = []

    cv = StratifiedKFold(
        n_splits=ML_CV_N_SPLITS, shuffle=True, random_state=42
    )

    for item in csv_files:
        if isinstance(item, tuple):
            dataset, source_paths = item
            source_csv = json.dumps(
                [str(p.resolve()) for p in source_paths], ensure_ascii=False
            )
            X, y, features, err, meta = prepare_classification_dataframe(
                read_combined_ppi_frame(source_paths)
            )
        else:
            csv_path = item
            dataset = infer_ppi_model_name(csv_path)
            source_csv = str(csv_path.resolve())
            X, y, features, err, meta = prepare_classification_data(csv_path)
        if err:
            print(f"[ml_clf_cv {dataset}] Skip: {err}", flush=True)
            continue
        assert X is not None and y is not None and meta is not None
        n_samples = int(len(y))
        n_features = len(features)
        print(
            f"[ml_clf_cv {dataset}] n={n_samples}, features={n_features}, "
            f"CV=StratifiedKFold({ML_CV_N_SPLITS})",
            flush=True,
        )

        for est_name, est in estimators:
            try:
                scores = cross_validate(
                    est,
                    X,
                    y,
                    cv=cv,
                    scoring=scoring,
                    # 避免与 RandomForest / ExtraTrees 等内部 n_jobs=-1 嵌套并行导致挂起或过载
                    n_jobs=1,
                    error_score="raise",
                )
            except Exception as e:
                print(f"  [{est_name}] failed: {e}", flush=True)
                continue

            if save_trained:
                try:
                    fitted = clone(est).fit(X, y)
                    bundle = build_bundle_dict(
                        estimator=fitted,
                        feature_names=features,
                        task="classification",
                        target=TARGET,
                        source_csv=source_csv,
                        sklearn_model_name=est_name,
                        ppi_model_key=dataset,
                        ppi_task_name=ppi_task_name,
                        label_classes=meta.get("label_encoder_classes"),
                        label_encoding=meta.get("label_encoding"),
                    )
                    sp = (saved_root / est_name / f"{dataset}.joblib").resolve()
                    save_sklearn_bundle(sp, bundle)
                    print(f"  saved model {sp}", flush=True)
                except Exception as e:
                    print(f"  [{est_name}] save model failed: {e}", flush=True)

            def fold_stats(key: str) -> tuple[np.ndarray, float, float]:
                arr = np.asarray(scores[key], dtype=float)
                m = float(np.mean(arr))
                s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                return arr, m, s

            row: dict = {
                "dataset": dataset,
                "csv_path": source_csv,
                "n_samples": n_samples,
                "n_features": n_features,
                "label_encoding_json": json.dumps(
                    meta.get("label_encoding", {}), ensure_ascii=False
                ),
            }
            for short, sk_key in (
                ("roc_auc", "test_roc_auc"),
                ("ap", "test_ap"),
                ("bal_acc", "test_bal_acc"),
                ("f1_macro", "test_f1_macro"),
            ):
                arr, m, s = fold_stats(sk_key)
                for i in range(len(arr)):
                    row[f"{short}_fold_{i}"] = float(arr[i])
                row[f"mean_{short}"] = m
                row[f"std_{short}"] = s

            per_model_rows[est_name].append(row)

            leaderboard_rows.append(
                {
                    "dataset": dataset,
                    "sklearn_model": est_name,
                    "mean_roc_auc": row["mean_roc_auc"],
                    "std_roc_auc": row["std_roc_auc"],
                    "mean_ap": row["mean_ap"],
                    "std_ap": row["std_ap"],
                    "mean_bal_acc": row["mean_bal_acc"],
                    "std_bal_acc": row["std_bal_acc"],
                    "mean_f1_macro": row["mean_f1_macro"],
                    "std_f1_macro": row["std_f1_macro"],
                    "n_samples": n_samples,
                    "n_features": n_features,
                }
            )

    for est_name, rows in per_model_rows.items():
        sub = ml_result_dir / est_name
        sub.mkdir(parents=True, exist_ok=True)
        if rows:
            dfm = pd.DataFrame(rows)
            csv_out = sub / "cv_per_dataset.csv"
            dfm.to_csv(csv_out, index=False, encoding="utf-8")
            with open(sub / "cv_per_dataset.json", "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
            print(f"Wrote {csv_out} ({len(rows)} datasets)", flush=True)

    if leaderboard_rows:
        dfl = pd.DataFrame(leaderboard_rows)
        dfl = dfl.sort_values(
            ["dataset", "mean_roc_auc", "mean_ap"],
            ascending=[True, False, False],
        )
        lb_path = ml_result_dir / "leaderboard.csv"
        dfl.to_csv(lb_path, index=False, encoding="utf-8")
        print(f"Wrote {lb_path} ({len(leaderboard_rows)} rows)", flush=True)

        print("\nBest sklearn_model per dataset (by mean CV ROC-AUC):", flush=True)
        for ds, grp in dfl.groupby("dataset", sort=False):
            top = grp.iloc[0]
            print(
                f"  {ds}: {top['sklearn_model']}  "
                f"ROC-AUC={top['mean_roc_auc']:.4f}±{top['std_roc_auc']:.4f}  "
                f"AP={top['mean_ap']:.4f}  "
                f"bal_acc={top['mean_bal_acc']:.4f}  "
                f"F1_macro={top['mean_f1_macro']:.4f}",
                flush=True,
            )
    else:
        print("No successful CV runs; leaderboard not written.", flush=True)

    print("ML classification CV benchmark done. Root:", ml_result_dir, flush=True)

"""
python classification.py --ppi-task ecoliphage --save-trained-models
python classification.py --ppi-task human --save-trained-models
python classification.py --ppi-task combined --save-trained-models
"""

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PPI label 二分类：多 sklearn 分类器 5 折 CV，结果写入各任务 ml_model/",
    )
    p.add_argument(
        "--ppi-task",
        type=str,
        default="both",
        choices=("ecoliphage", "human", "both", "combined"),
        help="运行 ecoliphage、human、两者分开训练，或合并两个任务后训练（默认 both）",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="跳过 SVC 与 MLPClassifier（较慢）",
    )
    p.add_argument(
        "--ml-result-dir",
        type=Path,
        default=None,
        help=(
            "覆盖 ML 输出根目录；单任务时即为该目录。"
            "与 --ppi-task both 连用时写入 <该目录>/ecoliphage 与 <该目录>/human，避免互相覆盖。"
            "与 --ppi-task combined 连用时直接写入该目录。"
        ),
    )
    p.add_argument(
        "--save-trained-models",
        action="store_true",
        help="CV 结束后在全量数据上重训并写入 ml_result_dir/saved_models/<估计器名>/<模型>.joblib",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.ppi_task == "combined":
        combined_groups = iter_combined_ppi_csv_groups(
            [PPI_ECOLIPHAGE_DIR, PPI_HUMAN_DIR]
        )
        out_dir = (
            args.ml_result_dir.expanduser().resolve()
            if args.ml_result_dir is not None
            else PPI_COMBINED_DIR / "ml_model"
        )
        if not combined_groups:
            print(
                "No paired PPI CSV groups found under "
                f"{PPI_ECOLIPHAGE_DIR} and {PPI_HUMAN_DIR}",
                flush=True,
            )
            return
        print(
            f"=== PPI task: combined ({len(combined_groups)} merged CSV groups) "
            f"-> {out_dir} ===",
            flush=True,
        )
        for model_key, paths in combined_groups:
            src = ", ".join(f"{p.parent.name}/{p.name}" for p in paths)
            print(f"  {model_key}: {src}", flush=True)
        run_ml_classification_cv_benchmark(
            combined_groups,
            out_dir,
            fast=bool(args.fast),
            save_trained=bool(args.save_trained_models),
            ppi_task_name="combined",
        )
        return

    tasks: list[tuple[str, Path, Path]] = []
    if args.ppi_task in ("ecoliphage", "both"):
        tasks.append(
            (
                "ecoliphage",
                PPI_ECOLIPHAGE_DIR,
                PPI_ECOLIPHAGE_DIR / "ml_model",
            )
        )
    if args.ppi_task in ("human", "both"):
        tasks.append(
            ("human", PPI_HUMAN_DIR, PPI_HUMAN_DIR / "ml_model")
        )

    for name, data_dir, default_out in tasks:
        csv_files = iter_ppi_csvs(data_dir)
        if args.ml_result_dir is not None:
            base = args.ml_result_dir.expanduser().resolve()
            out_dir = base if args.ppi_task != "both" else (base / name)
        else:
            out_dir = default_out
        if not csv_files:
            print(
                f"No PPI CSV under {data_dir} (pattern *-ppi-*{PPI_DOCKQ_SUFFIX}.csv)",
                flush=True,
            )
            continue
        missing = [p for p in csv_files if not p.is_file()]
        if missing:
            for p in missing:
                print(f"CSV not found: {p}", flush=True)
            continue
        print(
            f"=== PPI task: {name} ({len(csv_files)} CSV) -> {out_dir} ===",
            flush=True,
        )
        run_ml_classification_cv_benchmark(
            csv_files,
            out_dir,
            fast=bool(args.fast),
            save_trained=bool(args.save_trained_models),
            ppi_task_name=name,
        )


if __name__ == "__main__":
    main()
