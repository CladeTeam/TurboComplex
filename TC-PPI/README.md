# TC-PPI

This directory contains the SaProt training and inference code, checkpoint evaluation and second-stage classifier comparison. Paths below assume the TurboComplex repository root.

## Environment

Use Python 3.10 or newer in an isolated environment. Install the package with `python -m pip install -e ./TC-PPI`. The Conda file records the research environment. Choose a PyTorch build compatible with your CUDA runtime. Supply datasets, SaProt code, pretrained weights and trained checkpoints separately.

## Entry points

| Task | File | Configuration |
| --- | --- | --- |
| Prepare inputs | `preprocessing/prepare_training_inputs.py` | See the script arguments for input columns |
| Train | `scripts/train_distributed.sh` | Set `TRAIN_IN`, `VAL_IN`, `SAPROT_PROJECT_ROOT`, `BACKBONE_PATH` and `OUTPUT_ROOT` |
| Validate | `scripts/validate_distributed.sh` | Check model, data and checkpoint settings before launching |
| Predict pairs | `scripts/predict_pairs.sh` | Pass `--input_csv`, `--output_csv`, `--checkpoint` and `--esm_model_path` |
| Evaluate a checkpoint | `scripts/evaluate_checkpoint.sh` | Set `CHECKPOINT` and `PAIRS_CSV` |
| Merge outputs | `evaluation/merge_and_evaluate.py` | Supply the prediction shards |
| Extract embeddings | `preprocessing/extract_embeddings_distributed.py` | Supply the model and input sequences |

The final trainer is [train_saprot.py](src/tc_ppi/train_saprot.py). The distributed launchers use torchrun. Review GPU counts and batch sizes for your environment.

## Stage 2

[Classification](stage2/classification.py) compares classifiers. [Prediction](stage2/scripts/predict_ppi_ml.py) loads fitted bundles. Use compatible versions of scikit-learn, joblib, pandas and NumPy. Only load trusted model files. FoldBench is optional for DockQ evaluation and can be located with `FOLDBENCH_DIR`. Some structure readers also require Biopython or Biotite.

The three leaderboards each contain 70 rows covering ten classifiers and seven backbones. See [human](stage2/results/PPI/human/ml_model/leaderboard.csv), [ecoliphage](stage2/results/PPI/ecoliphage/ml_model/leaderboard.csv) and [combined](stage2/results/PPI/combined/ml_model/leaderboard.csv). Saved estimators and raw structure outputs are separate inputs.

The PLM-interact source retains its [MIT notice](LICENSE). See the [upstream project](https://github.com/liudan111/PLM-interact) for attribution.
