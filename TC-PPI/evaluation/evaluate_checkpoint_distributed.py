#!/usr/bin/env python3
import argparse
import gc
import math
import os
import glob
from contextlib import nullcontext
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoTokenizer, AutoModelForMaskedLM, EsmTokenizer, EsmForMaskedLM
from transformers import DataCollatorForLanguageModeling
from transformers.utils import logging as hf_logging
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    matthews_corrcoef,
)


class PairDataset(Dataset):
    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)
        required = {"query", "text"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")
        label_col = "y" if "y" in df.columns else ("label" if "label" in df.columns else None)
        if label_col is None:
            raise ValueError(f"Missing label column in {csv_path}: expected 'y' or 'label'")

        self.s1 = df["query"].astype(str).tolist()
        self.s2 = df["text"].astype(str).tolist()
        self.y = df[label_col].astype(int).tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return idx, self.s1[idx], self.s2[idx], self.y[idx]


class PLMinteract(nn.Module):
    def __init__(self, esm_dir: str, embedding_size: int, backbone_type: str = "esm2", pooling: str = "cls"):
        super().__init__()
        if backbone_type == "saprot":
            self.esm_mask = EsmForMaskedLM.from_pretrained(esm_dir)
        else:
            self.esm_mask = AutoModelForMaskedLM.from_pretrained(esm_dir)
        self.pooling = pooling
        self.classifier = nn.Linear(embedding_size, 1)

    def _pool_embedding(self, sequence_output, attention_mask=None):
        if self.pooling == "mean":
            if attention_mask is None:
                return sequence_output.mean(dim=1)
            weights = attention_mask.unsqueeze(-1).to(dtype=sequence_output.dtype)
            denom = weights.sum(dim=1).clamp(min=1.0)
            return (sequence_output * weights).sum(dim=1) / denom
        return sequence_output[:, 0, :]  # CLS token

    def forward_logits(self, features, force_fp32_head: bool = True):
        if hasattr(self.esm_mask, "esm"):
            backbone_inputs = {"input_ids": features["input_ids"]}
            if "attention_mask" in features:
                backbone_inputs["attention_mask"] = features["attention_mask"]
            embedding_output = self.esm_mask.esm(**backbone_inputs, return_dict=True)
        else:
            embedding_output = self.esm_mask.base_model(**features, return_dict=True)
        embedding = self._pool_embedding(embedding_output.last_hidden_state, features.get("attention_mask"))

        # In mixed precision inference, keep classifier in fp32 to avoid quantized-constant logits.
        use_fp32_ctx = force_fp32_head and embedding.is_cuda
        head_ctx = torch.autocast(device_type="cuda", enabled=False) if use_fp32_ctx else nullcontext()
        with head_ctx:
            if force_fp32_head:
                embedding = embedding.float()
            embedding = F.relu(embedding)
            logits = self.classifier(embedding).view(-1)
        return logits


def get_dist_info():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size, rank, local_rank


def recall_at_k_percent(y_true, score, percent):
    n = len(score)
    if n == 0:
        return float("nan")
    k = max(1, int(math.ceil(n * percent / 100.0)))
    idx = np.argsort(-score)[:k]
    tp = y_true[idx].sum()
    total_pos = y_true.sum()
    return float(tp / total_pos) if total_pos > 0 else float("nan")


def enrichment_at_k_percent(y_true, score, percent):
    n = len(score)
    if n == 0:
        return float("nan")
    k = max(1, int(math.ceil(n * percent / 100.0)))
    idx = np.argsort(-score)[:k]
    precision_k = y_true[idx].mean() if k > 0 else float("nan")
    base_rate = y_true.mean() if len(y_true) > 0 else float("nan")
    if base_rate == 0 or np.isnan(base_rate):
        return float("nan")
    return float(precision_k / base_rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_csv", required=True, help="CSV with query,text,y (or label).")
    ap.add_argument("--checkpoint", required=True, help="Checkpoint path like epoch_5.pt")
    ap.add_argument("--esm_dir", required=True, help="Backbone model directory (ESM2 or SaProt)")
    ap.add_argument(
        "--backbone_type",
        default="auto",
        choices=["auto", "esm2", "saprot"],
        help="Backbone type. auto infers from --esm_dir path name.",
    )
    ap.add_argument(
        "--saprot_seq_mode",
        default="aa_hash",
        choices=["aa_hash", "raw"],
        help="When backbone is saprot: aa_hash converts AA to A#B#... (matches training).",
    )
    ap.add_argument(
        "--strict_load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail when checkpoint keys mismatch model keys.",
    )
    ap.add_argument(
        "--pooling",
        default="cls",
        choices=["cls", "mean"],
        help="Sentence embedding pooling for classification head. Must match training-time choice.",
    )
    ap.add_argument(
        "--cls_input_mode",
        default="raw",
        choices=["raw", "mlm_masked"],
        help="Use raw tokenized input or apply MLM masking before classification (compat mode).",
    )
    ap.add_argument(
        "--mlm_probability",
        type=float,
        default=0.22,
        help="Masking probability used when --cls_input_mode=mlm_masked.",
    )
    ap.add_argument(
        "--force_fp32_head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run pooling+classifier in fp32 even when --amp is on.",
    )
    ap.add_argument("--embedding_size", type=int, default=1280)
    ap.add_argument("--max_length", type=int, default=1650)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--k_percents", default="10,20,30,40,50,60,70,80,90")
    ap.add_argument(
        "--progress_mode",
        default="rank0",
        choices=["rank0", "all", "none"],
        help="Show progress for rank0 only, all ranks, or disable.",
    )
    ap.add_argument(
        "--log_steps",
        type=int,
        default=50,
        help="Fallback logging interval when tqdm is unavailable.",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    world_size, rank, local_rank = get_dist_info()
    if world_size > 1 and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)

    if rank == 0:
        hf_logging.set_verbosity_warning()
    else:
        hf_logging.set_verbosity_error()

    backbone_type = args.backbone_type
    if backbone_type == "auto":
        esm_dir_name = os.path.basename(os.path.abspath(args.esm_dir)).lower()
        backbone_type = "saprot" if "saprot" in esm_dir_name else "esm2"
    if rank == 0:
        print(f"Using backbone_type={backbone_type}, saprot_seq_mode={args.saprot_seq_mode}")

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)

    dataset = PairDataset(args.pairs_csv)
    all_idx = np.arange(len(dataset))
    shard_idx = all_idx[rank::world_size]
    subset = Subset(dataset, shard_idx.tolist())

    if backbone_type == "saprot":
        tokenizer = EsmTokenizer.from_pretrained(args.esm_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.esm_dir)
    mlm_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=args.mlm_probability)

    model = PLMinteract(args.esm_dir, args.embedding_size, backbone_type=backbone_type, pooling=args.pooling)
    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and state and all(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if rank == 0:
        print(f"Loaded checkpoint: {args.checkpoint}")
        if missing:
            print("[WARN] Missing keys:", missing[:10], "..." if len(missing) > 10 else "")
        if unexpected:
            print("[WARN] Unexpected keys:", unexpected[:10], "..." if len(unexpected) > 10 else "")
    if args.strict_load and (missing or unexpected):
        raise RuntimeError(
            f"Checkpoint/model keys mismatch. missing={len(missing)}, unexpected={len(unexpected)}. "
            "Pass --no-strict_load to allow partial load."
        )

    model.eval().to(device)

    def collate(batch):
        row_idx, s1, s2, y = zip(*batch)
        if backbone_type == "saprot" and args.saprot_seq_mode == "aa_hash":
            def _to_saprot(seq: str) -> str:
                seq = seq.strip().upper()
                return "".join([f"{aa}#" for aa in seq if aa and aa != " "])
            s1_proc = [_to_saprot(x) for x in s1]
            s2_proc = [_to_saprot(x) for x in s2]
        else:
            s1_proc = list(s1)
            s2_proc = list(s2)
        feats = tokenizer(
            s1_proc,
            s2_proc,
            padding=True,
            truncation="longest_first",
            max_length=args.max_length,
            return_tensors="pt",
            return_special_tokens_mask=(args.cls_input_mode == "mlm_masked"),
        )
        if args.cls_input_mode == "mlm_masked":
            examples = []
            batch_size = int(feats["input_ids"].size(0))
            for i in range(batch_size):
                sample = {"input_ids": feats["input_ids"][i]}
                if "attention_mask" in feats:
                    sample["attention_mask"] = feats["attention_mask"][i]
                if "special_tokens_mask" in feats:
                    sample["special_tokens_mask"] = feats["special_tokens_mask"][i]
                examples.append(sample)
            feats = mlm_collator(examples)
        return (
            torch.tensor(row_idx, dtype=torch.long),
            feats,
            torch.tensor(y, dtype=torch.long),
        )

    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate,
    )

    pred_path = os.path.join(args.out_dir, f"pred_rank{rank}.csv")
    with open(pred_path, "w", encoding="utf-8") as f:
        f.write("row_idx,y_true,prob\n")
        use_amp = args.amp and device.type == "cuda"
        autocast_dtype = torch.float16
        show_progress = args.progress_mode == "all" or (args.progress_mode == "rank0" and rank == 0)
        progress = None
        if show_progress:
            try:
                from tqdm import tqdm
                progress = tqdm(
                    total=len(loader),
                    desc=f"rank {rank} infer",
                    ncols=120,
                )
            except Exception:
                progress = None
        with torch.no_grad():
            for batch_idx, (row_idx, feats, y_true) in enumerate(loader, start=1):
                feats = {k: v.to(device, non_blocking=True) for k, v in feats.items()}
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                        logits = model.forward_logits(feats, force_fp32_head=args.force_fp32_head)
                else:
                    logits = model.forward_logits(feats, force_fp32_head=args.force_fp32_head)
                prob = torch.sigmoid(logits.float())
                prob_cpu = prob.detach().float().cpu().numpy()
                y_cpu = y_true.detach().numpy()
                row_cpu = row_idx.detach().cpu().numpy()
                for r, p, y in zip(row_cpu, prob_cpu, y_cpu):
                    f.write(f"{int(r)},{int(y)},{float(p)}\n")
                # Drop batch tensors early to reduce cached memory before DDP sync.
                del feats, logits, prob, prob_cpu, y_cpu, row_cpu
                if progress is not None:
                    progress.update(1)
                elif show_progress and batch_idx % args.log_steps == 0:
                    print(f"[rank {rank}] processed {batch_idx}/{len(loader)} batches", flush=True)
        if progress is not None:
            progress.close()

    if device.type == "cuda":
        # NCCL barrier may allocate CUDA memory; return cached blocks first.
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()

    if torch.distributed.is_initialized():
        if device.type == "cuda":
            torch.distributed.barrier(device_ids=[local_rank])
        else:
            torch.distributed.barrier()

    if rank == 0:
        files = sorted(glob.glob(os.path.join(args.out_dir, "pred_rank*.csv")))
        if not files:
            raise FileNotFoundError(f"No pred_rank*.csv found in {args.out_dir}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df = df.sort_values("row_idx").reset_index(drop=True)
        pred_merged = os.path.join(args.out_dir, "predictions.csv")
        df.to_csv(pred_merged, index=False)

        y_true = df["y_true"].to_numpy(dtype=int)
        score = df["prob"].to_numpy(dtype=float)
        y_pred = (score >= args.threshold).astype(int)
        score_std = float(np.std(score))

        metrics = {}
        metrics["model"] = os.path.basename(args.checkpoint)
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, score))
        except Exception:
            metrics["pr_auc"] = float("nan")
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, score))
        except Exception:
            metrics["roc_auc"] = float("nan")

        metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))

        k_percents = [int(x) for x in args.k_percents.split(",") if x.strip()]
        recall_cols = {}
        enrich_cols = {}
        for pct in k_percents:
            recall_cols[f"recall@{pct}%"] = recall_at_k_percent(y_true, score, pct)
            enrich_cols[f"enrichment@{pct}%"] = enrichment_at_k_percent(y_true, score, pct)

        header = [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "pr_auc",
            "roc_auc",
            "mcc",
        ] + list(recall_cols.keys()) + list(enrich_cols.keys())

        row = {**metrics, **recall_cols, **enrich_cols}
        out_metrics = os.path.join(args.out_dir, "metrics.csv")
        pd.DataFrame([row], columns=header).to_csv(out_metrics, index=False)

        print("Metrics saved to:", os.path.abspath(out_metrics))
        print("Predictions saved to:", os.path.abspath(pred_merged))
        if score_std < 1e-6:
            print("[WARN] Prediction probabilities are nearly constant. Check backbone_type/sequence preprocessing.", flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
