#!/usr/bin/env python3
"""
Large-scale PPI inference for pair CSVs with columns:
id_1,id_2,seq_1,seq_2
Outputs: id_1,id_2,prob
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import re
from datetime import timedelta
from typing import Iterable, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

AA_OK = set(list("ACDEFGHIKLMNPQRSTVWYBXZUO"))
HF_OVERFLOW_WARN = (
    "Be aware, overflowing tokens are not returned for the setting you have chosen"
)


class _SuppressHFOverflowWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return HF_OVERFLOW_WARN not in record.getMessage()


def clean_seq(seq: str) -> str:
    seq = str(seq).strip().upper()
    seq = re.sub(r"\s+", "", seq)
    return "".join(ch if ch in AA_OK else "X" for ch in seq)


def to_saprot_aa_hash(seq: str) -> str:
    seq = clean_seq(seq)
    return "".join(f"{aa}#" for aa in seq)


def get_dist_info() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    elif "SLURM_PROCID" in os.environ:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ.get("SLURM_NTASKS", "1"))
        gpus_per_node = int(os.environ.get("SLURM_GPUS_ON_NODE", "1"))
        local_rank = rank % gpus_per_node
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    return world_size, rank, local_rank


def maybe_init_process_group(world_size: int) -> bool:
    if world_size <= 1:
        return False
    if dist.is_initialized():
        return True
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        timeout=timedelta(hours=4),
    )
    return True


def distributed_barrier(local_rank: int) -> None:
    if not dist.is_initialized():
        return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


def build_index(csv_path: str) -> np.ndarray:
    offsets = []
    with open(csv_path, "rb") as f:
        f.readline()  # header
        pos = f.tell()
        while True:
            line = f.readline()
            if not line:
                break
            offsets.append(pos)
            pos = f.tell()
    return np.asarray(offsets, dtype=np.int64)


def load_or_build_index(
    csv_path: str,
    index_cache: Optional[str],
    rebuild_index: bool,
    rank: int,
    world_size: int,
    dist_inited: bool,
    local_rank: int,
) -> np.ndarray:
    if index_cache is None:
        return build_index(csv_path)

    cache_exists = os.path.exists(index_cache)
    if rebuild_index or not cache_exists:
        if rank == 0:
            cache_dir = os.path.dirname(index_cache)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            offsets = build_index(csv_path)
            np.save(index_cache, offsets)
        if dist_inited:
            distributed_barrier(local_rank)
        if rank != 0:
            offsets = np.load(index_cache, mmap_mode="r")
        return offsets

    return np.load(index_cache, mmap_mode="r")


class PairCsvDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        offsets: np.ndarray,
        id1_col: str,
        id2_col: str,
        seq1_col: str,
        seq2_col: str,
        delimiter: str = ",",
        encoding: str = "utf-8",
        fast_split: bool = False,
    ) -> None:
        self.csv_path = csv_path
        self.offsets = offsets
        self.delimiter = delimiter
        self.encoding = encoding
        self.fast_split = fast_split
        self._fh = None

        with open(csv_path, "r", encoding=encoding) as f:
            header_line = f.readline().rstrip("\n\r")
        header = next(csv.reader([header_line], delimiter=delimiter))
        header = [h.strip() for h in header]
        col_map = {name: idx for idx, name in enumerate(header)}
        missing = [c for c in (id1_col, id2_col, seq1_col, seq2_col) if c not in col_map]
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")
        self._id1_idx = col_map[id1_col]
        self._id2_idx = col_map[id2_col]
        self._seq1_idx = col_map[seq1_col]
        self._seq2_idx = col_map[seq2_col]
        self._max_idx = max(self._id1_idx, self._id2_idx, self._seq1_idx, self._seq2_idx)

    def _get_file(self):
        if self._fh is None:
            self._fh = open(self.csv_path, "rb")
        return self._fh

    def __len__(self) -> int:
        return int(len(self.offsets))

    def __getitem__(self, idx: int):
        fh = self._get_file()
        fh.seek(int(self.offsets[idx]))
        line = fh.readline().decode(self.encoding).rstrip("\n\r")
        if self.fast_split:
            row = line.split(self.delimiter)
        else:
            row = next(csv.reader([line], delimiter=self.delimiter))
        if len(row) <= self._max_idx:
            raise ValueError(f"Malformed CSV row at index {idx}: {row}")
        return (
            row[self._id1_idx],
            row[self._id2_idx],
            row[self._seq1_idx],
            row[self._seq2_idx],
        )


class RangeSampler(Sampler[int]):
    def __init__(self, start: int, end: int) -> None:
        self.start = start
        self.end = end

    def __iter__(self) -> Iterable[int]:
        return iter(range(self.start, self.end))

    def __len__(self) -> int:
        return max(0, self.end - self.start)


def get_rank_range(n: int, world_size: int, rank: int) -> Tuple[int, int]:
    base = n // world_size
    rem = n % world_size
    start = rank * base + min(rank, rem)
    end = start + base + (1 if rank < rem else 0)
    return start, end


class PLMinteract(nn.Module):
    def __init__(self, model_name: str, embedding_size: Optional[int] = None) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        if embedding_size is None:
            embedding_size = int(getattr(self.config, "hidden_size"))
        self.esm_mask = AutoModelForMaskedLM.from_pretrained(model_name, config=self.config)
        self.classifier = nn.Linear(embedding_size, 1)

    def forward_test(self, features: dict) -> torch.Tensor:
        embedding_output = self.esm_mask.base_model(**features, return_dict=True)
        embedding = embedding_output.last_hidden_state[:, 0, :]
        embedding = F.relu(embedding)
        logits = self.classifier(embedding).view(-1)
        return torch.sigmoid(logits)


def normalize_state_dict(state: dict) -> dict:
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if isinstance(state, dict) and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


def load_checkpoint(model: nn.Module, checkpoint_path: str, strict: bool) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = normalize_state_dict(ckpt)
    # Some transformers/SaProt versions changed rotary inv_freq buffers from a
    # shared key to per-layer keys. inv_freq is deterministic and can be
    # regenerated from config, so keep strict loading for real weights while
    # tolerating this version-compatibility buffer mismatch.
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = [k for k in missing if k.endswith("rotary_embeddings.inv_freq")]
    allowed_unexpected = [k for k in unexpected if k.endswith("rotary_embeddings.inv_freq")]
    real_missing = [k for k in missing if k not in allowed_missing]
    real_unexpected = [k for k in unexpected if k not in allowed_unexpected]
    if missing:
        print(f"[WARN] Missing keys: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {unexpected[:10]}{'...' if len(unexpected) > 10 else ''}")
    if allowed_missing or allowed_unexpected:
        print(
            "[INFO] Ignored rotary_embeddings.inv_freq compatibility mismatch: "
            f"missing={len(allowed_missing)}, unexpected={len(allowed_unexpected)}",
            flush=True,
        )
    if strict and (real_missing or real_unexpected):
        raise RuntimeError(
            "Checkpoint/model keys mismatch after ignoring rotary inv_freq buffers. "
            f"missing={len(real_missing)}, unexpected={len(real_unexpected)}. "
            f"missing_examples={real_missing[:10]} unexpected_examples={real_unexpected[:10]}"
        )


def merge_parts(output_csv: str, world_size: int, keep_parts: bool) -> None:
    with open(output_csv, "w", encoding="utf-8") as out_f:
        out_f.write("id_1,id_2,prob\n")
        for rank in range(world_size):
            part_path = f"{output_csv}.rank{rank}.part"
            if not os.path.exists(part_path):
                continue
            with open(part_path, "r", encoding="utf-8") as in_f:
                for line in in_f:
                    out_f.write(line)
            if not keep_parts:
                os.remove(part_path)


def count_complete_part_rows(part_path: str) -> int:
    if not os.path.exists(part_path):
        return 0
    rows = 0
    last_byte = b""
    with open(part_path, "rb") as part_f:
        while chunk := part_f.read(1024 * 1024):
            rows += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if last_byte and last_byte != b"\n":
        raise RuntimeError(f"Incomplete final line in part file: {part_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", required=True, help="CSV with id_1,id_2,seq_1,seq_2 columns.")
    parser.add_argument("--output_csv", required=True, help="Output CSV path (id_1,id_2,prob).")
    parser.add_argument("--checkpoint", required=True, help="Path to fine-tuned checkpoint (.pt).")
    parser.add_argument("--esm_model_path", required=True, help="ESM2 base model path or HF name.")

    parser.add_argument("--id1_col", default="id_1", help="Column name for protein id 1.")
    parser.add_argument("--id2_col", default="id_2", help="Column name for protein id 2.")
    parser.add_argument("--seq1_col", default="seq_1", help="Column name for sequence 1.")
    parser.add_argument("--seq2_col", default="seq_2", help="Column name for sequence 2.")
    parser.add_argument("--delimiter", default=",", help="CSV delimiter.")
    parser.add_argument("--encoding", default="utf-8", help="CSV file encoding.")
    parser.add_argument("--fast_split", action="store_true", help="Use line.split for faster CSV parsing.")

    parser.add_argument("--embedding_size", type=int, default=None, help="ESM2 embedding size (e.g., 1280).")
    parser.add_argument("--max_length", type=int, default=1603, help="Max total sequence length.")
    parser.add_argument("--pad_to_multiple_of", type=int, default=None, help="Pad length to a multiple.")

    parser.add_argument("--batch_size", type=int, default=4, help="Per-GPU batch size.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers per process.")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="DataLoader prefetch factor.")
    parser.add_argument("--pin_memory", action="store_true", help="Enable pinned memory for DataLoader.")
    parser.add_argument("--persistent_workers", action="store_true", help="Keep DataLoader workers alive.")
    parser.add_argument("--flush_every", type=int, default=200, help="Flush every N batches.")

    parser.add_argument("--amp", action="store_true", help="Use autocast for inference.")
    parser.add_argument(
        "--amp_dtype",
        default="float16",
        choices=["float16", "bfloat16"],
        help="Autocast dtype.",
    )
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 matmul on supported GPUs.")
    parser.add_argument("--cudnn_benchmark", action="store_true", help="Enable cuDNN benchmark.")
    parser.add_argument("--cpu_threads", type=int, default=None, help="torch.set_num_threads value.")
    parser.add_argument("--clean_seq", action="store_true", help="Clean sequences (upper/strip/invalid->X).")
    parser.add_argument(
        "--backbone_type",
        default="esm2",
        choices=["esm2", "saprot"],
        help="Backbone model type. Use 'saprot' for SaProt models.",
    )
    parser.add_argument(
        "--saprot_seq_mode",
        default="aa_hash",
        choices=["aa_hash", "raw"],
        help="For SaProt backbone: aa_hash converts AA sequence to A#B#... form; raw keeps original sequence.",
    )
    parser.add_argument("--strict_load", action="store_true", help="Strictly load checkpoint keys.")

    parser.add_argument("--index_cache", default=None, help="Path to save/load line offsets (.npy).")
    parser.add_argument("--rebuild_index", action="store_true", help="Force rebuild index cache.")
    parser.add_argument("--keep_parts", action="store_true", help="Keep per-rank part files.")
    parser.add_argument(
        "--resume_parts",
        action="store_true",
        help="Append after the complete rows already present in each rank part.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.getLogger("transformers.tokenization_utils_base").addFilter(
        _SuppressHFOverflowWarning()
    )

    world_size, rank, local_rank = get_dist_info()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist_inited = maybe_init_process_group(world_size)
    # Establish the NCCL communicator while every rank is still synchronized.
    # Resumed shards can have very different remaining runtimes.
    if dist_inited:
        distributed_barrier(local_rank)

    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if args.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if args.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    if args.index_cache is None:
        args.index_cache = args.input_csv + ".idx.npy"

    offsets = load_or_build_index(
        args.input_csv,
        args.index_cache,
        args.rebuild_index,
        rank,
        world_size,
        dist_inited,
        local_rank,
    )
    dataset = PairCsvDataset(
        args.input_csv,
        offsets=offsets,
        id1_col=args.id1_col,
        id2_col=args.id2_col,
        seq1_col=args.seq1_col,
        seq2_col=args.seq2_col,
        delimiter=args.delimiter,
        encoding=args.encoding,
        fast_split=args.fast_split,
    )

    rank_start, end = get_rank_range(len(dataset), world_size, rank)
    part_path = f"{args.output_csv}.rank{rank}.part"
    completed_rows = count_complete_part_rows(part_path) if args.resume_parts else 0
    rank_rows = end - rank_start
    if completed_rows > rank_rows:
        raise RuntimeError(
            f"Rank {rank} part has too many rows: {completed_rows} > {rank_rows}"
        )
    start = rank_start + completed_rows
    sampler = RangeSampler(start, end)
    if torch.cuda.is_available():
        print(
            f"[RANK_BIND] rank={rank}/{world_size} local_rank={local_rank} "
            f"cuda_current={torch.cuda.current_device()} "
            f"device_name={torch.cuda.get_device_name(torch.cuda.current_device())} "
            f"rows={start}:{end} remaining_rows={end-start} "
            f"completed_rows={completed_rows}",
            flush=True,
        )
    else:
        print(
            f"[RANK_BIND] rank={rank}/{world_size} local_rank={local_rank} cpu "
            f"rows={start}:{end} remaining_rows={end-start} "
            f"completed_rows={completed_rows}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.esm_model_path)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if rank == 0 and args.backbone_type == "saprot":
        print(
            f"[INFO] SaProt inference enabled with saprot_seq_mode={args.saprot_seq_mode}. "
            "Training-time preprocessing must match inference-time preprocessing."
        )

    def collate(batch):
        id1s, id2s, seq1s, seq2s = zip(*batch)
        if args.clean_seq or args.backbone_type == "saprot":
            seq1s = [clean_seq(s) for s in seq1s]
            seq2s = [clean_seq(s) for s in seq2s]
        if args.backbone_type == "saprot" and args.saprot_seq_mode == "aa_hash":
            seq1s = [to_saprot_aa_hash(s) for s in seq1s]
            seq2s = [to_saprot_aa_hash(s) for s in seq2s]
        tokenized = tokenizer(
            list(seq1s),
            list(seq2s),
            padding=True,
            truncation="longest_first",
            max_length=args.max_length,
            return_tensors="pt",
            pad_to_multiple_of=args.pad_to_multiple_of,
        )
        return id1s, id2s, tokenized

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "collate_fn": collate,
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = args.persistent_workers
    loader = DataLoader(**loader_kwargs)

    model = PLMinteract(args.esm_model_path, embedding_size=args.embedding_size)
    load_checkpoint(model, args.checkpoint, strict=args.strict_load)
    model.eval().to(device)

    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    use_amp = args.amp and device.type == "cuda"

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    part_mode = "a" if args.resume_parts else "w"
    with open(part_path, part_mode, encoding="utf-8", buffering=1024 * 1024) as f:
        pbar = tqdm(
            loader,
            total=len(loader),
            desc=f"Inference rank {rank}",
            unit="batch",
            dynamic_ncols=True,
            disable=(rank != 0),
        )
        n_rows = completed_rows
        with torch.inference_mode():
            for step, (id1s, id2s, feats) in enumerate(pbar, start=1):
                feats = {k: v.to(device, non_blocking=True) for k, v in feats.items()}
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        probs = model.forward_test(feats)
                else:
                    probs = model.forward_test(feats)
                probs = probs.detach().float().cpu().numpy()
                n_rows += len(probs)
                for i in range(len(probs)):
                    f.write(f"{id1s[i]},{id2s[i]},{float(probs[i])}\n")
                if args.flush_every > 0 and step % args.flush_every == 0:
                    f.flush()
                if rank == 0:
                    pbar.set_postfix(rows=n_rows, refresh=False)
        pbar.close()

    if dist_inited:
        distributed_barrier(local_rank)
    if rank == 0:
        merge_parts(args.output_csv, world_size, args.keep_parts)
    if dist_inited:
        distributed_barrier(local_rank)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
