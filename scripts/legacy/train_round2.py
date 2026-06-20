"""
Round-2 training driver for SQL-generation GPT.

Changes vs round 1 (train_real.py):
  - dropout    : 0.1  → 0.15   (reduce overfitting)
  - weight_decay: 0.1 → 0.05   (reduce overfitting)
  - Tracks best_epoch + best_train_loss at best-val checkpoint
  - Post-eval: prints 3 failure samples if overall accuracy < 35%

Steps:
  1. Rebuild BPE tokenizer corpus from train.jsonl
  2. Retrain tokenizer (vocab_size=3000, overwrites data/tokenizer.json)
  3. Train fresh model 40 epochs, batch_size=32, lr=3e-4, cosine+warmup 5%
  4. Save best.pt by val loss → data/checkpoints/best.pt
  5. Eval on data/dataset/test_frozen.jsonl
"""

import json
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.tokenizer import train_tokenizer, load_tokenizer
from src.model import GPT, ModelConfig
from src.dataset import make_dataloader
from src.train import evaluate, save_checkpoint, get_lr
from src.generate import load_model, make_predict_fn
import src.evaluate as evaluate_module
import dataclasses

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TRAIN_JSONL    = os.path.join(ROOT, "data/dataset/train.jsonl")
VAL_JSONL      = os.path.join(ROOT, "data/dataset/val.jsonl")
TEST_JSONL     = os.path.join(ROOT, "data/dataset/test_frozen.jsonl")
DB_PATH        = os.path.join(ROOT, "data/chinook.sqlite")
CORPUS_PATH    = os.path.join(ROOT, "data/train_corpus.txt")
TOKENIZER_PATH = os.path.join(ROOT, "data/tokenizer.json")
CHECKPOINT_DIR = os.path.join(ROOT, "data/checkpoints")
BEST_CKPT      = os.path.join(CHECKPOINT_DIR, "best.pt")

# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------
VOCAB_SIZE    = 3000
BATCH_SIZE    = 32
LR            = 3e-4
WEIGHT_DECAY  = 0.05   # round-1: 0.1 → reduced to 0.05
GRAD_CLIP     = 1.0
EPOCHS        = 40
MAX_SEQ_LEN   = 256
EVAL_EVERY    = 50
DROPOUT       = 0.15   # round-1: 0.1 → increased to 0.15

# ---------------------------------------------------------------------------
# Step 1: Build tokenizer corpus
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
# Step 2: Retrain tokenizer (overwrite)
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
# Step 3: Build model (fresh, no round-1 weights)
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
    dropout=DROPOUT,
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
print(f"dropout={DROPOUT}  weight_decay={WEIGHT_DECAY}  lr={LR}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.95),
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

best_val_loss    = float("inf")
best_step        = 0
best_epoch       = 0
best_train_loss  = float("nan")
first_val_loss   = None
step             = 0
t0               = time.time()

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
        train_loss_val = loss.item()

        if (step % EVAL_EVERY == 0) or (step == 1):
            val_loss = evaluate(model, val_loader, device)
            if first_val_loss is None:
                first_val_loss = val_loss

            if val_loss < best_val_loss:
                best_val_loss   = val_loss
                best_step       = step
                best_epoch      = epoch
                best_train_loss = train_loss_val
                save_checkpoint(model, model_cfg, TOKENIZER_PATH, BEST_CKPT)

            elapsed = (time.time() - t0) / 60.0
            print(
                f"epoch={epoch:3d}  step={step:5d}/{max_steps}"
                f"  train_loss={train_loss_val:.4f}"
                f"  val_loss={val_loss:.4f}"
                f"  best_val={best_val_loss:.4f}"
                f"  lr={lr:.2e}"
                f"  elapsed={elapsed:.1f}m"
            )

wall_clock = (time.time() - t0) / 60.0
print(f"\n=== Training complete ===")
print(f"first_val_loss  : {first_val_loss:.4f}")
print(f"best_val_loss   : {best_val_loss:.4f}  at step={best_step}  epoch={best_epoch}")
print(f"best_train_loss : {best_train_loss:.4f}  (train loss at best checkpoint step)")
print(f"train/val gap   : {best_train_loss - best_val_loss:.4f}")
print(f"wall_clock      : {wall_clock:.2f} minutes")
print(f"best checkpoint : {BEST_CKPT}")

# ---------------------------------------------------------------------------
# Step 6: Eval on frozen test set
# ---------------------------------------------------------------------------
print(f"\n=== Step 6: Evaluation on frozen test set ===")

# Load examples
test_examples = []
with open(TEST_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        gold_sql = obj.get("gold_sql") or obj.get("sql")
        if gold_sql is None:
            continue
        test_examples.append({
            "question": obj["question"],
            "gold_sql": gold_sql,
            "bucket": obj.get("bucket", "unknown"),
        })

# Load best checkpoint
eval_model, eval_tokenizer = load_model(BEST_CKPT)
predict_fn = make_predict_fn(eval_model, eval_tokenizer)

results = evaluate_module.execution_accuracy(test_examples, predict_fn, DB_PATH)

print(f"\n=== Eval Results ===")
print(f"Total           : {results['total']}")
print(f"Correct         : {results['correct']}")
print(f"Overall accuracy: {results['overall_accuracy']*100:.1f}%")
print(f"Syntactic valid : {results['syntactic_valid_rate']*100:.1f}%")
print("\nPer-bucket:")

# Round-1 reference for delta
R1 = {"L1": 0.421, "L2": 0.512, "L3": 0.130, "L4": 0.344, "L5": 0.233}
for bucket in sorted(results["per_bucket"].keys()):
    stats = results["per_bucket"][bucket]
    r1_acc = R1.get(bucket, None)
    delta_str = ""
    if r1_acc is not None:
        delta = stats["accuracy"] - r1_acc
        delta_str = f"  delta_vs_r1={delta:+.3f}"
    print(
        f"  {bucket:10s}  acc={stats['accuracy']:.3f}"
        f"  valid={stats['syntactic_valid_rate']:.3f}"
        f"  n={stats['total']}"
        f"{delta_str}"
    )

# Overfitting summary
print(f"\n=== Overfitting check ===")
print(f"Round-2 train_loss@best={best_train_loss:.4f}  val_loss@best={best_val_loss:.4f}  gap={best_train_loss - best_val_loss:.4f}")
print(f"Round-1 reference: train≈0.05  val≈0.58  gap≈0.53")

# Diagnostic samples if overall < 35%
overall_acc = results["overall_accuracy"]
if overall_acc < 0.35:
    print(f"\n=== DIAGNOSTIC: overall {overall_acc*100:.1f}% < 35% — printing 3 failure samples ===")
    count = 0
    for ex in test_examples:
        if count >= 3:
            break
        pred_sql = predict_fn(ex["question"])
        pred_rows, pred_err = evaluate_module.run_query(DB_PATH, pred_sql)
        gold_rows, gold_err = evaluate_module.run_query(DB_PATH, ex["gold_sql"])
        # Only print failures
        if pred_err is not None or gold_err is not None:
            is_fail = True
        else:
            order_sens = evaluate_module.is_order_sensitive(ex["gold_sql"])
            is_fail = not evaluate_module.compare_results(gold_rows, pred_rows, order_sens)
        if is_fail:
            print(f"\n--- Sample {count+1} ---")
            print(f"  question  : {ex['question']}")
            print(f"  predicted : {pred_sql}")
            print(f"  gold      : {ex['gold_sql']}")
            count += 1
