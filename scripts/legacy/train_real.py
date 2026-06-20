"""
Full training driver for SQL-generation GPT.

Steps:
  1. Build BPE tokenizer corpus from train.jsonl
  2. Train tokenizer (vocab_size=3000)
  3. Train model 40 epochs, batch_size=32, lr=3e-4, cosine+warmup
  4. Save best.pt by val loss
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

# Repo root on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.tokenizer import train_tokenizer, load_tokenizer
from src.model import GPT, ModelConfig
from src.dataset import make_dataloader
from src.train import evaluate, save_checkpoint, get_lr
import dataclasses

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TRAIN_JSONL    = os.path.join(ROOT, "data/dataset/train.jsonl")
VAL_JSONL      = os.path.join(ROOT, "data/dataset/val.jsonl")
CORPUS_PATH    = os.path.join(ROOT, "data/train_corpus.txt")
TOKENIZER_PATH = os.path.join(ROOT, "data/tokenizer.json")
CHECKPOINT_DIR = os.path.join(ROOT, "data/checkpoints")
BEST_CKPT      = os.path.join(CHECKPOINT_DIR, "best.pt")

# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------
VOCAB_SIZE   = 3000
BATCH_SIZE   = 32
LR           = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP    = 1.0
EPOCHS       = 40
MAX_SEQ_LEN  = 256
EVAL_EVERY   = 50

# ---------------------------------------------------------------------------
# Step 1: Build corpus
# ---------------------------------------------------------------------------
print("=== Step 1: Building tokenizer corpus ===")
lines = []
with open(TRAIN_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("question"):
            lines.append(obj["question"])
        if obj.get("sql"):
            lines.append(obj["sql"])

with open(CORPUS_PATH, "w", encoding="utf-8") as f:
    for l in lines:
        f.write(l + "\n")

print(f"Corpus: {len(lines)} lines → {CORPUS_PATH}")

# ---------------------------------------------------------------------------
# Step 2: Train tokenizer
# ---------------------------------------------------------------------------
print("\n=== Step 2: Training tokenizer ===")
if os.path.exists(TOKENIZER_PATH):
    os.remove(TOKENIZER_PATH)

raw_tok = train_tokenizer(
    corpus_paths=[CORPUS_PATH],
    vocab_size=VOCAB_SIZE,
    out_path=TOKENIZER_PATH,
)
tokenizer = load_tokenizer(TOKENIZER_PATH)

print(f"vocab_size  : {tokenizer.vocab_size}")
print(f"special ids : <PAD>={tokenizer.pad_id} <BOS>={tokenizer.bos_id} <SEP>={tokenizer.sep_id} <EOS>={tokenizer.eos_id}")

# ---------------------------------------------------------------------------
# Step 3: Build model
# ---------------------------------------------------------------------------
print("\n=== Step 3: Building model ===")
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Device: {device}")

model_cfg = ModelConfig(
    vocab_size=tokenizer.vocab_size,
    n_layer=6,
    n_head=6,
    d_model=384,
    d_ff=1590,
    max_seq_len=MAX_SEQ_LEN,
    dropout=0.1,
)
model = GPT(model_cfg).to(device)
print(f"Model params: {model.num_params():,}")

# ---------------------------------------------------------------------------
# Step 4: Data loaders
# ---------------------------------------------------------------------------
train_loader = make_dataloader(
    TRAIN_JSONL, tokenizer,
    batch_size=BATCH_SIZE,
    shuffle=True,
    max_seq_len=MAX_SEQ_LEN,
)
val_loader = make_dataloader(
    VAL_JSONL, tokenizer,
    batch_size=BATCH_SIZE,
    shuffle=False,
    max_seq_len=MAX_SEQ_LEN,
)
print(f"Train: {len(train_loader.dataset)} examples, {len(train_loader)} steps/epoch")
print(f"Val  : {len(val_loader.dataset)} examples")

# ---------------------------------------------------------------------------
# Step 5: Train
# ---------------------------------------------------------------------------
steps_per_epoch = len(train_loader)
max_steps       = EPOCHS * steps_per_epoch
warmup_steps    = max(1, int(0.05 * max_steps))

print(f"\n=== Step 5: Training ===")
print(f"max_steps={max_steps}  warmup_steps={warmup_steps}  eval_every={EVAL_EVERY}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.95),
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

best_val_loss  = float("inf")
best_step      = 0
first_val_loss = None
step           = 0
t0             = time.time()

model.train()
for epoch in range(1, EPOCHS + 1):
    for batch in train_loader:
        if step >= max_steps:
            break

        lr = get_lr(step, max_steps, warmup_steps, LR)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx       = batch["idx"].to(device)
        targets   = batch["targets"].to(device)
        loss_mask = batch["loss_mask"].to(device)

        _, loss = model(idx, targets, loss_mask)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        step += 1

        if (step % EVAL_EVERY == 0) or (step == 1):
            val_loss = evaluate(model, val_loader, device)
            if first_val_loss is None:
                first_val_loss = val_loss

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step     = step
                save_checkpoint(model, model_cfg, TOKENIZER_PATH, BEST_CKPT)

            elapsed = (time.time() - t0) / 60.0
            print(
                f"epoch={epoch:3d}  step={step:5d}/{max_steps}"
                f"  train_loss={loss.item():.4f}"
                f"  val_loss={val_loss:.4f}"
                f"  best_val={best_val_loss:.4f}"
                f"  lr={lr:.2e}"
                f"  elapsed={elapsed:.1f}m"
            )

wall_clock = (time.time() - t0) / 60.0
print(f"\n=== Training complete ===")
print(f"first_val_loss : {first_val_loss:.4f}")
print(f"best_val_loss  : {best_val_loss:.4f}  at step={best_step}")
print(f"wall_clock     : {wall_clock:.2f} minutes")
print(f"best checkpoint: {BEST_CKPT}")
