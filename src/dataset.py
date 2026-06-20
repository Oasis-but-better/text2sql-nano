"""
Dataset and DataLoader utilities for SQL generation training.

Each JSONL line: {"question": str, "sql"/"gold_sql": str, "bucket": str}
encode_pair returns {input_ids, loss_mask} — full-length unshifted; model.forward()
shifts internally (targets[:,1:] and loss_mask[:,1:]).
"""

import json
import random
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader


class SQLDataset(Dataset):
    """
    Load a JSONL file of {question, sql/gold_sql, bucket} pairs.

    Parameters
    ----------
    jsonl_path   : path to .jsonl file
    tokenizer    : TokenizerWrapper with encode_pair(question, sql)
    max_seq_len  : examples exceeding this length are skipped (not truncated)
    """

    def __init__(self, jsonl_path: str, tokenizer, max_seq_len: int = 256):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []  # list of {"input_ids": list[int], "loss_mask": list[int]}

        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                question = obj["question"]
                sql = obj.get("sql") or obj.get("gold_sql")
                if sql is None:
                    continue

                encoded = tokenizer.encode_pair(question, sql)
                if len(encoded["input_ids"]) > max_seq_len:
                    skipped += 1
                    continue
                self.examples.append(encoded)

        if skipped:
            print(f"[SQLDataset] skipped {skipped} over-length examples (max_seq_len={max_seq_len})")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


def collate_fn(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    """
    Pad a batch to the length of the longest sequence.

    input_ids / targets padded with pad_id.
    loss_mask padded with 0 (masked out — pad tokens not trained on).

    Returns dict with:
      idx        : (B, T) int64
      targets    : (B, T) int64   — same values as idx; model shifts internally
      loss_mask  : (B, T) int64
    """
    max_len = max(len(ex["input_ids"]) for ex in batch)

    idx_list, mask_list = [], []
    for ex in batch:
        ids = ex["input_ids"]
        mask = ex["loss_mask"]
        pad_len = max_len - len(ids)
        idx_list.append(ids + [pad_id] * pad_len)
        mask_list.append(mask + [0] * pad_len)

    idx = torch.tensor(idx_list, dtype=torch.long)
    loss_mask = torch.tensor(mask_list, dtype=torch.long)
    # targets == idx; model.forward does the shift internally
    return {"idx": idx, "targets": idx.clone(), "loss_mask": loss_mask}


def make_dataloader(
    jsonl_path: str,
    tokenizer,
    batch_size: int = 16,
    shuffle: bool = True,
    max_seq_len: int = 256,
) -> DataLoader:
    """Build SQLDataset + DataLoader with custom collate."""
    dataset = SQLDataset(jsonl_path, tokenizer, max_seq_len=max_seq_len)
    pad_id = tokenizer.pad_id

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, pad_id),
        drop_last=False,
    )
