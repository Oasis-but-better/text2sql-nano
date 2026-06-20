"""
train_r3_150m.py — Round-3 training script, ~150M parameter variant.

Runs as a detached background job; results written to disk, NOT stdout return.
Output files:
  data/train_corpus.txt               — tokenizer training corpus
  data/tokenizer_r3_150m.json        — BPE tokenizer (vocab_size=4000)
  data/checkpoints/best_r3_150m.pt  — best checkpoint by val loss
  data/r3_150m_results.json          — full metrics + eval dict
  data/r3_150m_DONE.txt              — one-line done marker

Usage:
  .venv/bin/python3 scripts/train_r3_150m.py 2>&1 | tee logs/train_r3_150m.log
"""

import ast
import dataclasses
import json
import math
import os
import sys
import time
import traceback

import torch

# Allow imports from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, ModelConfig
from src.tokenizer import train_tokenizer, load_tokenizer
from src.dataset import make_dataloader
from src import generate as generate_module

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_JSONL  = os.path.join(REPO_ROOT, "data", "dataset", "train.jsonl")
VAL_JSONL    = os.path.join(REPO_ROOT, "data", "dataset", "val.jsonl")
TEST_JSONL   = os.path.join(REPO_ROOT, "data", "dataset", "test_v2.jsonl")
DB_PATH      = os.path.join(REPO_ROOT, "data", "chinook.sqlite")

CORPUS_PATH  = os.path.join(REPO_ROOT, "data", "train_corpus.txt")
TOK_PATH     = os.path.join(REPO_ROOT, "data", "tokenizer_r3_150m.json")
CKPT_DIR     = os.path.join(REPO_ROOT, "data", "checkpoints")
BEST_CKPT    = os.path.join(CKPT_DIR, "best_r3_150m.pt")
RESULTS_PATH = os.path.join(REPO_ROOT, "data", "r3_150m_results.json")
DONE_PATH    = os.path.join(REPO_ROOT, "data", "r3_150m_DONE.txt")

# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------

VOCAB_SIZE   = 4000
BATCH_SIZE   = 12        # bigger model — avoid MPS OOM
ACCUM_STEPS  = 4         # effective batch = 12 × 4 = 48
LR           = 2.5e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP    = 1.0
EPOCHS       = 20
MAX_SEQ_LEN  = 256
WARMUP_FRAC  = 0.05      # ~5% warmup

# ~150M param config
N_LAYER = 12
N_HEAD  = 16
D_MODEL = 1024
D_FF    = 4096
DROPOUT = 0.15

SEED = 0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_loss(model: GPT, loader, device: torch.device) -> float:
    model.eval()
    total_loss  = 0.0
    total_steps = 0
    for batch in loader:
        idx       = batch["idx"].to(device)
        targets   = batch["targets"].to(device)
        loss_mask = batch["loss_mask"].to(device)
        _, loss   = model(idx, targets, loss_mask)
        if loss is not None:
            total_loss  += loss.item()
            total_steps += 1
    model.train()
    return total_loss / max(total_steps, 1)


def save_checkpoint(model: GPT, cfg: ModelConfig, tok_path: str, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config":     dataclasses.asdict(cfg),
            "tokenizer_path":   tok_path,
        },
        path,
    )


def write_results(data: dict):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def write_done(msg: str = "DONE"):
    with open(DONE_PATH, "w", encoding="utf-8") as f:
        f.write(msg + "\n")

# ---------------------------------------------------------------------------
# Step 1: Build tokenizer corpus
# ---------------------------------------------------------------------------

def build_corpus():
    print("[1/5] Building tokenizer corpus ...", flush=True)
    os.makedirs(os.path.dirname(CORPUS_PATH), exist_ok=True)
    lines = []
    with open(TRAIN_JSONL, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            q   = obj.get("question", "")
            sql = obj.get("sql") or obj.get("gold_sql") or ""
            if q:
                lines.append(q)
            if sql:
                lines.append(sql)
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"    Corpus: {len(lines)} lines → {CORPUS_PATH}", flush=True)


# ---------------------------------------------------------------------------
# Step 2: Train tokenizer
# ---------------------------------------------------------------------------

def build_tokenizer():
    print("[2/5] Training BPE tokenizer (vocab_size=4000) ...", flush=True)
    raw_tok   = train_tokenizer(
        corpus_paths=[CORPUS_PATH],
        vocab_size=VOCAB_SIZE,
        out_path=TOK_PATH,
    )
    tokenizer = load_tokenizer(TOK_PATH)
    print(f"    Tokenizer vocab={tokenizer.vocab_size} → {TOK_PATH}", flush=True)
    return tokenizer


# ---------------------------------------------------------------------------
# Step 3: Build model
# ---------------------------------------------------------------------------

def build_model(vocab_size: int, device: torch.device) -> tuple:
    print("[3/5] Building model ...", flush=True)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        d_model=D_MODEL,
        d_ff=D_FF,
        max_seq_len=MAX_SEQ_LEN,
        dropout=DROPOUT,
    )
    model    = GPT(cfg).to(device)
    n_params = model.num_params()
    print(f"    num_params: {n_params:,}  (~{n_params/1e6:.1f}M)", flush=True)
    return model, cfg, n_params


# ---------------------------------------------------------------------------
# Step 4: Train (with gradient accumulation)
# ---------------------------------------------------------------------------

def train(model: GPT, tokenizer, device: torch.device) -> dict:
    print("[4/5] Training ...", flush=True)
    print(f"    batch_size={BATCH_SIZE}, accum_steps={ACCUM_STEPS}, "
          f"effective_batch={BATCH_SIZE * ACCUM_STEPS}", flush=True)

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
    print(f"    Train: {len(train_loader.dataset)} examples, "
          f"Val: {len(val_loader.dataset)} examples", flush=True)

    steps_per_epoch = max(len(train_loader), 1)
    # optimizer steps = gradient-accumulation-aware
    opt_steps_per_epoch = max(steps_per_epoch // ACCUM_STEPS, 1)
    max_opt_steps       = EPOCHS * opt_steps_per_epoch
    warmup_steps        = max(1, int(WARMUP_FRAC * max_opt_steps))
    print(f"    {EPOCHS} epochs × {steps_per_epoch} batches "
          f"= {max_opt_steps} optimizer steps, warmup={warmup_steps}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )

    best_val_loss   = float("inf")
    best_epoch      = -1
    best_train_loss = float("nan")
    opt_step        = 0
    current_lr      = LR

    model.train()

    for epoch in range(1, EPOCHS + 1):
        epoch_loss_sum  = 0.0
        epoch_steps     = 0
        accum_loss_sum  = 0.0

        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
            idx       = batch["idx"].to(device)
            targets   = batch["targets"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            _, loss = model(idx, targets, loss_mask)
            # Scale loss for accumulation
            scaled_loss = loss / ACCUM_STEPS
            scaled_loss.backward()

            accum_loss_sum  += loss.item()
            epoch_loss_sum  += loss.item()
            epoch_steps     += 1

            is_last_batch = (batch_idx == len(train_loader) - 1)
            if (batch_idx + 1) % ACCUM_STEPS == 0 or is_last_batch:
                current_lr = get_lr(opt_step, max_opt_steps, warmup_steps, LR)
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad()
                opt_step      += 1
                accum_loss_sum = 0.0

        train_loss = epoch_loss_sum / max(epoch_steps, 1)
        val_loss   = evaluate_loss(model, val_loader, device)

        print(
            f"    Epoch {epoch:3d}/{EPOCHS}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"lr={current_lr:.2e}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss   = val_loss
            best_epoch      = epoch
            best_train_loss = train_loss
            save_checkpoint(model, model.cfg, TOK_PATH, BEST_CKPT)
            print(f"    *** New best val_loss={best_val_loss:.4f} → saved {BEST_CKPT}",
                  flush=True)

    return {
        "best_val_loss":      best_val_loss,
        "best_epoch":         best_epoch,
        "train_loss_at_best": best_train_loss,
    }


# ---------------------------------------------------------------------------
# Step 5: Evaluate
# ---------------------------------------------------------------------------

def run_evaluation() -> dict:
    print("[5/5] Running execution-accuracy eval ...", flush=True)
    eval_results = generate_module.run_eval(
        checkpoint_path=BEST_CKPT,
        test_jsonl=TEST_JSONL,
        db_path=DB_PATH,
    )
    return eval_results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    torch.manual_seed(SEED)

    t0      = time.time()
    results: dict = {}

    try:
        # Device
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        print(f"Device: {device}", flush=True)

        # 1. Corpus
        build_corpus()

        # 2. Tokenizer
        tokenizer = build_tokenizer()

        # 3. Model
        model, cfg, n_params = build_model(tokenizer.vocab_size, device)
        results["num_params"] = n_params

        # 4. Train
        train_info = train(model, tokenizer, device)
        results.update(train_info)

        # 5. Eval
        eval_dict = run_evaluation()
        results["eval"] = eval_dict

    except Exception:
        results["error"]     = traceback.format_exc()
        results["error_msg"] = str(sys.exc_info()[1])
        print("\n[ERROR]", results["error"], flush=True)

    finally:
        results["wall_clock_seconds"] = round(time.time() - t0, 1)
        write_results(results)
        write_done("DONE" if "error" not in results else "DONE_WITH_ERROR")
        print(f"\nResults → {RESULTS_PATH}", flush=True)
        print(f"Done marker → {DONE_PATH}", flush=True)


if __name__ == "__main__":
    main()
