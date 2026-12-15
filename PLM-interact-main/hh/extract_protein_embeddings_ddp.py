#!/usr/bin/env python3
import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoTokenizer, AutoModelForMaskedLM

class ProteinDataset(Dataset):
    def __init__(self, tsv_path: str):
        df = pd.read_csv(tsv_path, sep="\t")
        required = {"protein_id", "sequence"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {tsv_path}: {missing}")
        self.pid = df["protein_id"].astype(str).tolist()
        self.seq = df["sequence"].astype(str).tolist()

    def __len__(self):
        return len(self.pid)

    def __getitem__(self, idx):
        return idx, self.pid[idx], self.seq[idx]

class Backbone(nn.Module):
    def __init__(self, esm_dir: str):
        super().__init__()
        self.esm_mask = AutoModelForMaskedLM.from_pretrained(esm_dir)

    def forward_cls(self, features):
        out = self.esm_mask.base_model(**features, return_dict=True)
        return out.last_hidden_state[:, 0, :]  # CLS

def get_dist_info():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size, rank, local_rank

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins_tsv", required=True, help="prepare_plminteract_input.py 输出的 unique_proteins.tsv")
    ap.add_argument("--plm_ckpt_dir", required=True)
    ap.add_argument("--esm_dir", required=True)
    ap.add_argument("--max_length", type=int, default=1650)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    world_size, rank, local_rank = get_dist_info()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    dataset = ProteinDataset(args.proteins_tsv)
    all_idx = np.arange(len(dataset))
    shard_idx = all_idx[rank::world_size]
    subset = Subset(dataset, shard_idx.tolist())

    tokenizer = AutoTokenizer.from_pretrained(args.esm_dir)
    model = Backbone(args.esm_dir)

    ckpt_path = os.path.join(args.plm_ckpt_dir, "pytorch_model.bin")
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if rank == 0:
        print("Loaded fine-tuned weights for embedding extraction.")
        if missing:
            print("[WARN] Missing keys:", missing[:10], "..." if len(missing) > 10 else "")
        if unexpected:
            print("[WARN] Unexpected keys:", unexpected[:10], "..." if len(unexpected) > 10 else "")

    model.eval().to(device)

    def collate(batch):
        idx, pid, seq = zip(*batch)
        feats = tokenizer(
            list(seq),
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt"
        )
        return torch.tensor(idx, dtype=torch.long), list(pid), feats

    loader = DataLoader(
        subset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate
    )

    out_pt = os.path.join(args.out_dir, f"protein_emb_rank{rank}.pt")

    ids = []
    embs = []

    use_amp = args.amp and device.type == "cuda"
    autocast_dtype = torch.float16

    with torch.no_grad():
        for idx, pid, feats in loader:
            feats = {k: v.to(device, non_blocking=True) for k, v in feats.items()}
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    cls = model.forward_cls(feats)
            else:
                cls = model.forward_cls(feats)

            ids.extend(pid)
            embs.append(cls.detach().to(torch.float16).cpu())

    embs = torch.cat(embs, dim=0)
    torch.save({"protein_id": ids, "emb": embs}, out_pt)
    if rank == 0:
        print("Saved rank shards to:", os.path.abspath(args.out_dir))

if __name__ == "__main__":
    main()
