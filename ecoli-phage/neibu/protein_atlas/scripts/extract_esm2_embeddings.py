#!/usr/bin/env python3
"""Extract mean-pooled single-protein ESM2 embeddings with torchrun sharding."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


ROOT = Path("./ecoli-phage/neibu/protein_atlas")
DEFAULT_INPUT = ROOT / "data/unique_sequences.csv"
DEFAULT_MODEL = Path(
    "./PLM-interact-main/"
    "offline/esm2_t33_650M_UR50D"
)
DEFAULT_OUTPUT = ROOT / "embeddings"
AA_OK = set("ACDEFGHIKLMNPQRSTVWYBXZUO")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--chunk-residues", type=int, default=1022)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def clean_sequence(sequence: str) -> str:
    sequence = re.sub(r"\s+", "", sequence).upper().rstrip("*")
    return "".join(residue if residue in AA_OK else "X" for residue in sequence)


def load_records(path: Path) -> list[tuple[int, str, str]]:
    records: list[tuple[int, str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            records.append(
                (index, row["representative_id"], clean_sequence(row["sequence"]))
            )
    if not records:
        raise ValueError(f"No proteins found in {path}")
    return records


class ChunkDataset(Dataset):
    def __init__(
        self,
        local_records: list[tuple[int, str, str]],
        chunk_residues: int,
    ) -> None:
        self.chunks: list[tuple[int, str, int]] = []
        for local_index, (_, _, sequence) in enumerate(local_records):
            for start in range(0, len(sequence), chunk_residues):
                chunk = sequence[start : start + chunk_residues]
                self.chunks.append((local_index, chunk, len(chunk)))
        self.chunks.sort(key=lambda item: len(item[1]))

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> tuple[int, str, int]:
        return self.chunks[index]


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.chunk_residues <= 0:
        raise ValueError("batch-size and chunk-residues must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.output_dir / f"esm2_embeddings_rank{rank:03d}.npz"
    metadata_path = args.output_dir / f"esm2_embeddings_rank{rank:03d}.json"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; use --overwrite to replace it")

    all_records = load_records(args.input_csv)
    local_records = all_records[rank::world_size]
    if not local_records:
        raise ValueError(f"Rank {rank}/{world_size} received no proteins")

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
        if rank == 0:
            print("[WARN] CUDA is unavailable; ESM2-650M extraction will be slow.")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    model = AutoModel.from_pretrained(str(args.model_path), local_files_only=True)
    model.eval().to(device)
    hidden_size = int(model.config.hidden_size)

    dataset = ChunkDataset(local_records, args.chunk_residues)
    special_ids = {
        token_id
        for token_id in (
            tokenizer.pad_token_id,
            tokenizer.cls_token_id,
            tokenizer.eos_token_id,
            tokenizer.bos_token_id,
            tokenizer.sep_token_id,
        )
        if token_id is not None
    }

    def collate(
        batch: list[tuple[int, str, int]]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        local_indices, sequences, lengths = zip(*batch)
        tokens = tokenizer(
            list(sequences),
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        return (
            torch.tensor(local_indices, dtype=torch.long),
            torch.tensor(lengths, dtype=torch.float32),
            tokens,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )

    embedding_sums = np.zeros((len(local_records), hidden_size), dtype=np.float64)
    residue_counts = np.zeros(len(local_records), dtype=np.float64)
    use_amp = args.amp and device.type == "cuda"

    progress = tqdm(
        loader,
        desc=f"ESM2 rank {rank}/{world_size}",
        unit="batch",
        dynamic_ncols=True,
    )
    with torch.inference_mode():
        for local_indices, lengths, tokens in progress:
            tokens = {
                name: tensor.to(device, non_blocking=True)
                for name, tensor in tokens.items()
            }
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    hidden = model(**tokens, return_dict=True).last_hidden_state
            else:
                hidden = model(**tokens, return_dict=True).last_hidden_state

            residue_mask = tokens["attention_mask"].bool()
            for token_id in special_ids:
                residue_mask &= tokens["input_ids"].ne(token_id)
            denominator = residue_mask.sum(dim=1).clamp_min(1).unsqueeze(1)
            pooled = (
                hidden.float() * residue_mask.unsqueeze(2)
            ).sum(dim=1) / denominator
            pooled_np = pooled.cpu().numpy()

            for batch_index, local_index in enumerate(local_indices.tolist()):
                weight = float(lengths[batch_index])
                embedding_sums[local_index] += pooled_np[batch_index] * weight
                residue_counts[local_index] += weight

    if np.any(residue_counts == 0):
        raise RuntimeError("At least one protein received no residue embedding")
    embeddings = (embedding_sums / residue_counts[:, None]).astype(np.float32)
    global_indices = np.asarray([record[0] for record in local_records], dtype=np.int64)
    protein_ids = np.asarray([record[1] for record in local_records], dtype=str)

    np.savez(
        output_path,
        global_index=global_indices,
        protein_id=protein_ids,
        embedding=embeddings,
    )
    metadata = {
        "rank": rank,
        "world_size": world_size,
        "protein_count": len(local_records),
        "chunk_count": len(dataset),
        "embedding_shape": list(embeddings.shape),
        "model_path": str(args.model_path),
        "pooling": "residue mean; long proteins use length-weighted means of non-overlapping chunks",
        "chunk_residues": args.chunk_residues,
        "output": str(output_path),
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
