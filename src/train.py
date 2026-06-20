"""
Training script for SQL-generation GPT.

Usage:
    python3 src/train.py [--data_dir data/dataset/] [--batch_size 16] ...

Device priority: mps > cpu.
"""

import argparse
import dataclasses
import math
import os
import sys
import tempfile
import json

import torch
import torch.nn as nn

# Allow running from repo root or src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, ModelConfig
from src.tokenizer import load_tokenizer, train_tokenizer
from src.dataset import make_dataloader, SQLDataset, collate_fn


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def get_args():
    p = argparse.ArgumentParser(description="Train SQL-generation GPT")
    p.add_argument("--data_dir", default="data/dataset/")
    p.add_argument("--tokenizer_path", default="data/tokenizer.json")
    p.add_argument("--tokenizer_corpus", default="data/tokenizer_corpus_sample.txt")
    p.add_argument("--checkpoint_dir", default="data/checkpoints/")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=None,
                   help="Total training steps (overrides epochs if set)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=50)
    # Model overrides (for smoke-test with tiny model)
    p.add_argument("--n_layer", type=int, default=None)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--n_head", type=int, default=None)
    p.add_argument("--max_seq_len", type=int, default=256)
    return p.parse_args()


# ---------------------------------------------------------------------------
# LR schedule: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def get_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    # Cosine decay after warmup
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: GPT, loader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_steps = 0
    for batch in loader:
        idx = batch["idx"].to(device)
        targets = batch["targets"].to(device)
        loss_mask = batch["loss_mask"].to(device)
        _, loss = model(idx, targets, loss_mask)
        if loss is not None:
            total_loss += loss.item()
            total_steps += 1
    model.train()
    return total_loss / max(total_steps, 1)


# ---------------------------------------------------------------------------
# Checkpoint save
# ---------------------------------------------------------------------------

def save_checkpoint(model: GPT, cfg: ModelConfig, tokenizer_path: str, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": dataclasses.asdict(cfg),
            "tokenizer_path": tokenizer_path,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = get_args()

    # --- Device ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # --- Tokenizer ---
    tok_path = args.tokenizer_path
    if os.path.exists(tok_path):
        tokenizer = load_tokenizer(tok_path)
        print(f"Loaded tokenizer from {tok_path} (vocab={tokenizer.vocab_size})")
    else:
        print(f"Tokenizer not found at {tok_path}, training from {args.tokenizer_corpus}")
        raw_tok = train_tokenizer([args.tokenizer_corpus], out_path=tok_path)
        from src.tokenizer import TokenizerWrapper
        tokenizer = TokenizerWrapper(raw_tok)
        print(f"Trained tokenizer, vocab={tokenizer.vocab_size}, saved to {tok_path}")

    # --- Model config ---
    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        n_layer=args.n_layer if args.n_layer is not None else 6,
        n_head=args.n_head if args.n_head is not None else 6,
        d_model=args.d_model if args.d_model is not None else 384,
        max_seq_len=args.max_seq_len,
    )
    # Recompute d_ff if d_model changed (keep ratio ~4x)
    if args.d_model is not None:
        model_cfg.d_ff = args.d_model * 4

    model = GPT(model_cfg).to(device)
    print(f"Model params: {model.num_params():,}")

    # --- Data ---
    train_path = os.path.join(args.data_dir, "train.jsonl")
    val_path = os.path.join(args.data_dir, "val.jsonl")

    train_loader = make_dataloader(
        train_path, tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        max_seq_len=args.max_seq_len,
    )
    val_loader = None
    if os.path.exists(val_path):
        val_loader = make_dataloader(
            val_path, tokenizer,
            batch_size=args.batch_size,
            shuffle=False,
            max_seq_len=args.max_seq_len,
        )
        print(f"Val split: {len(val_loader.dataset)} examples")

    print(f"Train split: {len(train_loader.dataset)} examples")

    # --- Steps ---
    steps_per_epoch = max(len(train_loader), 1)
    if args.max_steps is not None:
        max_steps = args.max_steps
    else:
        max_steps = args.epochs * steps_per_epoch

    print(f"Training for {max_steps} steps ({args.epochs} epochs × {steps_per_epoch} steps/epoch)")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )

    # --- Train loop ---
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")
    best_ckpt = os.path.join(args.checkpoint_dir, "best.pt")
    last_ckpt = os.path.join(args.checkpoint_dir, "last.pt")

    step = 0
    first_loss = None
    last_loss = None

    model.train()
    epoch = 0

    while step < max_steps:
        epoch += 1
        for batch in train_loader:
            if step >= max_steps:
                break

            # LR update
            lr = get_lr(step, max_steps, args.warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            idx = batch["idx"].to(device)
            targets = batch["targets"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            _, loss = model(idx, targets, loss_mask)

            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            train_loss = loss.item()
            last_loss = train_loss
            if first_loss is None:
                first_loss = train_loss

            # Periodic eval + logging
            if (step + 1) % args.eval_every == 0 or step == 0:
                val_loss_str = ""
                val_loss = None
                if val_loader is not None:
                    val_loss = evaluate(model, val_loader, device)
                    val_loss_str = f"  val_loss={val_loss:.4f}"

                    # Save best
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(model, model_cfg, tok_path, best_ckpt)

                print(
                    f"step={step+1:5d}/{max_steps}"
                    f"  train_loss={train_loss:.4f}"
                    f"{val_loss_str}"
                    f"  lr={lr:.2e}"
                )
            step += 1

    # Save last checkpoint always
    save_checkpoint(model, model_cfg, tok_path, last_ckpt)

    # If no val set, best = last
    if val_loader is None:
        save_checkpoint(model, model_cfg, tok_path, best_ckpt)

    best_size = os.path.getsize(best_ckpt) if os.path.exists(best_ckpt) else 0
    print(f"\nTraining done.")
    print(f"  First loss : {first_loss:.4f}")
    print(f"  Last  loss : {last_loss:.4f}")
    print(f"  best.pt    : {best_ckpt} ({best_size:,} bytes)")
    print(f"  last.pt    : {last_ckpt}")

    return first_loss, last_loss, best_ckpt, best_size


if __name__ == "__main__":
    main()
