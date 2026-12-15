#!/usr/bin/env python3
"""
在表格或「单套结构预测输出目录」上用已保存的 sklearn 模型推理（PPI 二分类 / DockQ 回归）。

模型指定：二选一
  (1) --bundle 指向 saved_models 下某个 .joblib
  (2) --task-type、--task-scene、--estimator、--data-key（可 -h 看说明）

输入：二选一
  (1) --input-csv  与训练同分布的特征表
  (2) --input-pred-dir + --load-backend  从 outputs/foldbench/... 某模型输出目录加载一行特征
      （需同时传 --task-scene 以区分 protein-dna / protein-protein，供 load_result 使用）
"""
from __future__ import annotations

import argparse
import shutil
import sys
import textwrap
from pathlib import Path

import pandas as pd

_MAIN = Path(__file__).resolve().parent.parent
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from util.ml_bundle import (  # noqa: E402
    build_prediction_dataframe,
    load_sklearn_bundle,
    predict_from_features,
)

# 示例：FoldBench protein-dna 某套输出根（复制后按需改 --input-pred-dir 与 --load-backend），openfold3 用 all_queries 作分片更稳
FOLDBENCH_PDna_7FTN_PRED_EXAMPLES = r"""
# af3
.../outputs/foldbench/protein-dna/af3/output/SS_40-DS_8-TH_0.10/model/7ftn_A_B_C
# boltz1 / boltz2：分片应对齐 load_ppi 的 .../boltz_results_*/predictions 目录，常见为
#   .../model/boltz_results_input_msa/predictions   （会加载其下各蛋白子目录，而非单个子目录）
# boltz1 单示例如下（若只传 7ftn_..._all_chains 子目录可能为空，请用上一级 predictions）：
.../outputs/foldbench/protein-dna/boltz1/output/SS_120-DS_5-TH_0.05-SE_42/model/boltz_results_input_msa/predictions
# boltz2
（同 boltz1，用对应 boltz_results_*/predictions）
# chai1
.../outputs/foldbench/protein-dna/chai-1/output/SS_20-DS_2-TH_0.15-SE_42/model/7ftn_A_B_C_all_chains
# openfold3（推荐 all_queries 分片，不要只用 seed_42 子目录若加载为空）
.../outputs/foldbench/protein-dna/openfold3/output/SS_60-DS_8-TH_0.20-SE_42/model/all_queries
# protenix05
.../outputs/foldbench/protein-dna/protenix-05/output/SS_60-DS_2-TH_0.05-SE_42/model/7ftn_A_B_C/seed_42/predictions
# protenix10
.../outputs/foldbench/protein-dna/protenix-10/output/SS_40-DS_2-TH_0.15-SE_42/model/7ftn_A_B_C/seed_42/predictions
""".strip()

# 与 load_ppi_infer_results / ppi_shard_load 一致；protenix05/10 在内部映射为 protenix
FOLDBENCH_LOAD_BACKENDS = (
    "af3",
    "boltz1",
    "boltz2",
    "chai1",
    "openfold3",
    "protenix05",
    "protenix10",
)


def _internal_backend_and_boltz(cli_backend: str) -> tuple[str, str]:
    boltz_name = "boltz2" if cli_backend == "boltz2" else "boltz"
    if cli_backend in ("protenix05", "protenix10"):
        return "protenix", boltz_name
    return cli_backend, boltz_name


def data_key_from_load_backend(load_backend: str) -> str:
    """训练时 CSV 的 infer 模型名（与 --data-key、saved_models 下 .joblib 主名一致）。"""
    return load_backend


def _load_input_pred_dir(
    pred_dir: Path,
    load_backend: str,
    *,
    is_protein_dna: bool,
    calculate_dockq: bool,
    ground_truth_dir: str | None,
    dockq_workers: int | None,
    dockq_verbose: bool,
    allowed_mismatches: int | None,
) -> pd.DataFrame:
    from util.ppi_shard_load import load_ppi_shard

    d = Path(pred_dir).expanduser().resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"预测目录不存在: {d}")
    internal, boltz_model_name = _internal_backend_and_boltz(load_backend)
    payload: dict = {
        "backend": internal,
        "shard_dir": str(d),
        "boltz_model_name": boltz_model_name,
        "calculate_dockq": bool(calculate_dockq),
        "ground_truth_dir": ground_truth_dir,
        "dockq_workers": dockq_workers,
        "dockq_quiet": not dockq_verbose,
        "allowed_mismatches": allowed_mismatches,
        "suppress_inner_tqdm": True,
        "is_protein_dna": bool(is_protein_dna),
    }
    df = load_ppi_shard(payload)
    if df is None or df.empty:
        extra = ""
        if load_backend == "openfold3":
            extra = (
                "  openfold3：若只传了某蛋白下的 seed_42 子目录，可能无结果，可改传 model/all_queries；"
                "见 --help 末 [F] 与模块内 FOLDBENCH_PDna_7FTN_PRED_EXAMPLES。\n"
            )
        elif load_backend in ("boltz1", "boltz2"):
            extra = (
                "  boltz1/2：分片应传 .../boltz_results_*/predictions 目录，而不是单个蛋白子目录；"
                "与 load_ppi_infer 中 shard 一致。见 FOLDBENCH_PDna_7FTN_PRED_EXAMPLES。\n"
            )
        raise RuntimeError(
            f"从该目录未解析到任何行: {d}\n"
            f"  请确认 --load-backend 与 util.load_result 期望的目录结构一致（各后端不同）。\n"
            f"{extra}"
        )
    return df


# ---------------------------------------------------------------------------
# 任务类型 task-type ↔ 根目录 (results 下) ↔ ML 子目录 (ml_result 与 regression 约定一致)
# ---------------------------------------------------------------------------

def scene_paths(results_root: Path) -> dict[tuple[str, str], Path]:
    """(task_type, task_scene) -> 场景根目录（不含 ml_*）。"""
    r = results_root.resolve()
    return {
        ("dockq", "protein-protein"): r / "foldbench" / "protein-protein",
        ("dockq", "protein-dna"): r / "foldbench" / "protein-dna",
        ("ppi", "ecoliphage"): r / "PPI" / "ecoliphage",
        ("ppi", "human"): r / "PPI" / "human",
        ("ppi", "combined"): r / "PPI" / "combined",
    }


def resolve_saved_bundle_path(
    *,
    results_root: Path,
    task_type: str,
    task_scene: str,
    estimator: str,
    data_key: str,
) -> Path:
    """
    训练脚本保存路径为：
      场景根/ml_result 或 ml_model/saved_models/估计器类名/data-key.joblib
    protein-protein 场景用 ml_result，其余为 ml_model。
    """
    sp = scene_paths(results_root)
    key = (task_type, task_scene)
    if key not in sp:
        raise ValueError(
            f"非法组合: task_type={task_type!r}, task_scene={task_scene!r}。"
            f"有效键: {list(sp.keys())}"
        )
    scene_base = sp[key]
    rel = Path("saved_models") / estimator / f"{data_key}.joblib"
    if task_type == "dockq":
        if task_scene == "protein-protein":
            # 历史约定为 ml_result；不少工程与 protein-dna 一致落在 ml_model
            candidates = [scene_base / "ml_result" / rel, scene_base / "ml_model" / rel]
        else:
            candidates = [scene_base / "ml_model" / rel]
    else:
        candidates = [scene_base / "ml_model" / rel]
    for cand in candidates:
        p = cand.resolve()
        if p.is_file():
            return p
    tried = "\n   ".join(str(c.resolve()) for c in candidates)
    raise FileNotFoundError(
        f"未找到已保存模型，已尝试:\n   {tried}\n"
        f"  请确认已用 regression.py --ml-cv-benchmark --save-trained-models 训练并保存，"
        f"或改用 --bundle 指向实际 .joblib。"
    )


# 与 build_ml_classifiers / build_ml_estimators 目录名一致（供 --help 说明）
SKLEARN_CLASSIFIERS = (
    "LogisticRegression",
    "RidgeClassifier",
    "LinearSVC",
    "SVC",
    "KNeighborsClassifier",
    "MLPClassifier",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
)
SKLEARN_REGRESSORS = (
    "LinearRegression",
    "Ridge",
    "Lasso",
    "ElasticNet",
    "SVR",
    "KNeighborsRegressor",
    "MLPRegressor",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
    "GradientBoostingRegressor",
    "HistGradientBoostingRegressor",
)
PPI_DATA_KEYS = (
    "af3",  # ecoliphage / human / combined 均已支持
    "boltz1",
    "boltz2",
    "chai1",
    "openfold3",
    "protenix05",
    "protenix10",
)
DOCKQ_DATA_KEYS_HELP = (
    "与 results/foldbench/场景名/mysetting 下 protein-protein-*.csv、protein-dna-*.csv "
    "（习惯命名 *_mysetting_dockq.csv）中 infer 模型名一致，如 boltz1、protenix05；"
    "与 regression 里 infer_model_name 的语义相同。"
)

_TERM_W = 88


def _line(ch: str = "=", width: int | None = None) -> str:
    w = width or min(_TERM_W, shutil.get_terminal_size(fallback=(_TERM_W, 20)).columns)
    return ch * max(40, w)


def _help_epilog() -> str:
    root = _MAIN / "results"
    w = _TERM_W
    block = [
        _line("=", w),
        "--------------------------文本说明--------------------------",
        _line("=", w),
        "[A] 任务类型 --task-type  与  场景 --task-scene  合法组合",
        _line("-", w),
        "  task-type = dockq   (FoldBench DockQ 回归，对应 regression 的 --ml-cv-benchmark)",
        f"     protein-protein   场景根: {root / 'foldbench' / 'protein-protein'}",
        "                        ML 子目录:  ml_result/saved_models/估计器/模型名.joblib",
        f"     protein-dna       场景根: {root / 'foldbench' / 'protein-dna'}",
        "                        ML 子目录:  ml_model/saved_models/估计器/模型名.joblib",
        "",
        "  task-type = ppi     (PPI 二分类，对应 classification.py)",
        f"     ecoliphage        场景根: {root / 'PPI' / 'ecoliphage'}  子目录: ml_model/saved_models/...",
        f"     human             场景根: {root / 'PPI' / 'human'}        子目录: ml_model/saved_models/...",
        f"     combined          场景根: {root / 'PPI' / 'combined'}     子目录: ml_model/saved_models/...",
        "",
        "[B] 落盘相对路径（在对应场景根下）",
        _line("-", w),
        "  .../ml_result 或 ml_model / saved_models / 估计器类名 / data-key.joblib",
        "  同目录可有同名 .joblib.meta.json（小文件元数据，可忽略）",
        "",
        "[C] --estimator  取值 = saved_models 下一级子目录名（sklearn 类名）",
        _line("-", w),
        *(
            f"  {ln}"
            for ln in textwrap.wrap(
                "分类 ppi:   " + ", ".join(SKLEARN_CLASSIFIERS),
                width=max(40, w - 2),
            )
        ),
        *(
            f"  {ln}"
            for ln in textwrap.wrap(
                "回归 dockq: " + ", ".join(SKLEARN_REGRESSORS),
                width=max(40, w - 2),
            )
        ),
        "  若训练时加 --fast，则 SVC、MLP* 等未参与训练时不会有对应子目录。",
        "",
        "[D] --data-key  = .joblib 主文件名（无后缀），与训练时 CSV 命名一致",
        _line("-", w),
        "  ppi:  如 ecoliphage-ppi-boltz1_mysetting_dockq.csv 则 data-key 为  boltz1",
        "        combined 训练模式仍按合并后的模型名取 data-key，如 af3、boltz1、openfold3。",
        "        常见: af3, boltz1, boltz2, chai1, openfold3, protenix05, protenix10",
        "  dockq:  " + DOCKQ_DATA_KEYS_HELP,
        "",
        "[E] 直接指定 bundle 时路径示例",
        _line("-", w),
        "  PPI   .../PPI/ecoliphage/ml_model/saved_models/RandomForestClassifier/boltz1.joblib",
        "  PPI   .../PPI/combined/ml_model/saved_models/RandomForestClassifier/boltz1.joblib",
        "  DockQ .../foldbench/protein-dna/ml_model/saved_models/HistGradientBoostingRegressor/boltz1.joblib",
        "  DockQ .../foldbench/protein-protein/ml_result/saved_models/LinearRegression/某模型名.joblib",
        "",
        "[F] 用结构预测输出目录代替 CSV（--input-pred-dir + --load-backend）",
        _line("-", w),
        "  须同时指定: --task-type --task-scene（与训练一致；protein-dna 会传 is_protein_dna 给 load_result）。",
        "  未给 --data-key 时，默认与 --load-backend 同名（如 openfold3、protenix05）。",
        "  各后端传入路径示例（单复合物/单蛋白目录，与 load_ppi_infer 分片内层一致）:",
        "    af3      .../model/7ftn_A_B_C",
        "    boltz1/2 .../boltz_results_*/predictions/7ftn_..._all_chains  或等效 predictions 下 protein 子目录",
        "    chai1    .../model/7ftn_..._all_chains",
        "    openfold3  常用整包分片: .../model/all_queries；勿只用 seed_42 子目录时若报空，请改用 all_queries。",
        "    protenix   .../7ftn_.../seed_*/predictions",
        _line("=", w),
    ]
    return "\n".join(block)


def _print_terminal_preview(
    out: pd.DataFrame,
    bundle_path: Path,
    *,
    max_rows: int = 20,
) -> None:
    tw = min(_TERM_W, shutil.get_terminal_size(fallback=(100, 24)).columns)
    print()
    print(_line())
    print("  预测结果（终端预览，前 %d 行；无 --output-csv 时仅打印不保存）" % max_rows)
    print(_line("-"))
    print("  模型: %s" % bundle_path)
    print("  总行: %d" % len(out))
    print(_line("-"))
    _opts = (
        "display.max_rows",
        "display.max_columns",
        "display.width",
        "display.max_colwidth",
    )
    prev = {k: pd.get_option(k) for k in _opts}
    try:
        n = min(max_rows, len(out))
        sub = out.iloc[:n]
        pd.set_option("display.max_rows", n + 2)
        pd.set_option("display.max_columns", 50)
        pd.set_option("display.width", max(40, tw))
        pd.set_option("display.max_colwidth", 28)
        try:
            pd.set_option("display.unicode.east_asian_width", True)
        except Exception:
            pass
        print(sub.to_string(index=True))
    finally:
        for k, v in prev.items():
            try:
                pd.set_option(k, v)
            except Exception:
                pass
    print(_line())
    print()


def _load_input_csv(path: Path) -> pd.DataFrame:
    p = path.expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def run(args: argparse.Namespace) -> None:
    results_root = Path(args.results_root).expanduser().resolve()
    if args.input_pred_dir is not None and not args.load_backend:
        raise SystemExit("使用 --input-pred-dir 时必须指定 --load-backend")
    if args.input_pred_dir is not None and (not args.task_type or not args.task_scene):
        raise SystemExit("使用 --input-pred-dir 时必须指定 --task-type 与 --task-scene（与训练时任务一致）")

    data_key_effective: str | None = args.data_key
    if args.data_key is None and args.load_backend is not None:
        data_key_effective = data_key_from_load_backend(args.load_backend)

    if args.bundle is not None:
        bundle_path = Path(args.bundle).expanduser().resolve()
    else:
        missing: list[str] = []
        for name, val in (
            ("--task-type", args.task_type),
            ("--task-scene", args.task_scene),
            ("--estimator", args.estimator),
        ):
            if not val:
                missing.append(name)
        if not data_key_effective:
            missing.append("--data-key 或 --load-backend（用于自动 data-key）")
        if missing:
            raise SystemExit(
                "请二选一：\n"
                "  (A) 指定 --bundle 指向 .joblib；或\n"
                "  (B) 同时指定 --task-type --task-scene --estimator，以及\n"
                "      --data-key，或（在使用 --input-pred-dir 时）由 --load-backend 推断 data-key\n"
                f"当前缺失: {', '.join(missing)}"
            )
        assert args.task_type and args.task_scene and args.estimator and data_key_effective
        if (args.task_type, args.task_scene) not in scene_paths(results_root):
            raise SystemExit(
                f"无效组合: --task-type {args.task_type!r} 与 --task-scene {args.task_scene!r}。"
                f" 允许: dockq+protein-protein|protein-dna, ppi+ecoliphage|human|combined。见 --help。"
            )
        bundle_path = resolve_saved_bundle_path(
            results_root=results_root,
            task_type=args.task_type,
            task_scene=args.task_scene,
            estimator=args.estimator,
            data_key=str(data_key_effective),
        )

    if args.input_csv is not None:
        df = _load_input_csv(args.input_csv)
    elif args.input_pred_dir is not None:
        if args.task_type == "dockq":
            is_pd = args.task_scene == "protein-dna"
        else:
            is_pd = False
        df = _load_input_pred_dir(
            args.input_pred_dir,
            str(args.load_backend),
            is_protein_dna=is_pd,
            calculate_dockq=bool(args.pred_calculate_dockq),
            ground_truth_dir=args.ground_truth_dir,
            dockq_workers=args.dockq_workers,
            dockq_verbose=bool(args.dockq_verbose),
            allowed_mismatches=args.allowed_mismatches,
        )
    else:
        raise SystemExit("请指定 --input-csv 或 --input-pred-dir")
    bundle = load_sklearn_bundle(bundle_path)
    arrs = predict_from_features(bundle, df)
    pred_df = build_prediction_dataframe(df.index, bundle, arrs)
    if args.drop_input_columns:
        out = pred_df
    else:
        out = pd.concat([df.reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
    outp = args.output_csv
    if outp is not None:
        op = Path(outp).expanduser().resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(op, index=False, encoding="utf-8", float_format="%.17g")
        print(_line())
        print("  已写出 CSV 文件")
        print("  路径:   %s" % op)
        print("  行数:   %d" % len(out))
        print("  模型:   %s" % bundle_path)
        print(_line())
    else:
        _print_terminal_preview(out, bundle_path, max_rows=20)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_help_epilog(),
    )
    p.add_argument(
        "--results-root",
        type=Path,
        default=_MAIN / "results",
        help="项目 results 根目录，默认可不填（用于自动拼 task-type 等）",
    )
    p.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="直接指定某 saved_models 下的 .joblib；若给此参数，可省略 task-type 等四项",
    )
    p.add_argument(
        "--task-type",
        type=str,
        default=None,
        choices=("dockq", "ppi"),
        help="dockq=FoldBench DockQ 回归；ppi=PPI 标签二分类",
    )
    p.add_argument(
        "--task-scene",
        type=str,
        default=None,
        choices=("protein-protein", "protein-dna", "ecoliphage", "human", "combined"),
        help="与 task-type 搭配，合法组合见命令末尾说明",
    )
    p.add_argument(
        "--estimator",
        type=str,
        default=None,
        metavar="SklearnName",
        help="saved_models 下子目录名，如 RandomForestClassifier、LinearRegression",
    )
    p.add_argument(
        "--data-key",
        type=str,
        default=None,
        metavar="NAME",
        help="joblib 主文件名无后缀；若省略且提供 --load-backend 则用其后端名作 data-key",
    )
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="待推理表格（与训练时特征同分布）",
    )
    inp.add_argument(
        "--input-pred-dir",
        type=Path,
        default=None,
        help="单套结构预测输出目录；须配合 --load-backend，且建议与训练时同后端",
    )
    p.add_argument(
        "--load-backend",
        type=str,
        default=None,
        choices=FOLDBENCH_LOAD_BACKENDS,
        help="与 util.load_result 一致的后端；使用 --input-pred-dir 时必填",
    )
    p.add_argument(
        "--pred-calculate-dockq",
        action="store_true",
        help="从预测结果算 DockQ（需兼容 ground truth 布局；仅 --input-pred-dir 时有效）",
    )
    p.add_argument(
        "--ground-truth-dir",
        type=str,
        default=None,
        help="DockQ 用原生根目录，通常推理预测 dockq 不必填",
    )
    p.add_argument("--dockq-workers", type=int, default=None, metavar="N")
    p.add_argument("--dockq-verbose", action="store_true")
    p.add_argument("--allowed-mismatches", type=int, default=None, metavar="N")
    p.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="默认将前 20 行打印到 stdout",
    )
    p.add_argument(
        "--drop-input-columns",
        action="store_true",
        help="仅输出预测列",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
