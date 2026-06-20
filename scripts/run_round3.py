"""
run_round3.py — Round-3 fair benchmark comparison.

STEP 1: Score existing best.pt (R2 12M) on test_v2.jsonl
STEP 2: Build tokenizer_r3.json (vocab=4000), train 30M model → best_r3.pt
STEP 3: Score best_r3.pt on test_v2.jsonl
STEP 4: Print comparison table
"""

import dataclasses
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, ModelConfig
from src.tokenizer import load_tokenizer, train_tokenizer, TokenizerWrapper
from src.dataset import make_dataloader
from src.generate import run_eval
from src import evaluate as evaluate_module

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def p(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# LR schedule (cosine + warmup) — same as train.py
# ---------------------------------------------------------------------------

def get_lr(step, max_steps, warmup_steps, base_lr):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Eval loop (val loss)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    total_loss, steps = 0.0, 0
    for batch in loader:
        idx = batch["idx"].to(device)
        targets = batch["targets"].to(device)
        loss_mask = batch["loss_mask"].to(device)
        _, loss = model(idx, targets, loss_mask)
        if loss is not None:
            total_loss += loss.item()
            steps += 1
    model.train()
    return total_loss / max(steps, 1)


# ---------------------------------------------------------------------------
# Checkpoint save
# ---------------------------------------------------------------------------

def save_checkpoint(model, cfg, tokenizer_path, path):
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
# STEP 1 — Baseline R2 eval
# ---------------------------------------------------------------------------

def step1_baseline():
    p("\n" + "=" * 60)
    p("STEP 1 — Baseline R2 (best.pt) on test_v2.jsonl")
    p("=" * 60)
    ckpt = os.path.join(REPO, "data/checkpoints/best.pt")
    test = os.path.join(REPO, "data/dataset/test_v2.jsonl")
    db   = os.path.join(REPO, "data/chinook.sqlite")
    results = run_eval(ckpt, test, db)
    return results


# ---------------------------------------------------------------------------
# STEP 2 — Build tokenizer + train 30M model
# ---------------------------------------------------------------------------

def step2_train():
    p("\n" + "=" * 60)
    p("STEP 2 — Build tokenizer_r3.json + train R3 30M model")
    p("=" * 60)

    # --- Build tokenizer corpus from train.jsonl ---
    train_jsonl = os.path.join(REPO, "data/dataset/train.jsonl")
    corpus_path = os.path.join(REPO, "data/train_corpus.txt")
    p(f"Building corpus → {corpus_path}")
    count = 0
    with open(train_jsonl, "r", encoding="utf-8") as fin, \
         open(corpus_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q = obj.get("question", "")
            sql = obj.get("gold_sql") or obj.get("sql", "")
            if q:
                fout.write(q + "\n")
            if sql:
                fout.write(sql + "\n")
            count += 1
    p(f"  {count} pairs → {corpus_path}")

    # --- Train BPE tokenizer vocab=4000 ---
    tok_path = os.path.join(REPO, "data/tokenizer_r3.json")
    p(f"Training BPE vocab_size=4000 → {tok_path}")
    raw_tok = train_tokenizer([corpus_path], vocab_size=4000, out_path=tok_path)
    tokenizer = TokenizerWrapper(raw_tok)
    p(f"  Tokenizer vocab_size = {tokenizer.vocab_size}")

    # --- Device ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    p(f"Device: {device}")

    # --- Model config ---
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        n_layer=8,
        n_head=8,
        d_model=512,
        d_ff=2048,
        max_seq_len=256,
        dropout=0.15,
    )
    model = GPT(cfg).to(device)
    num_params = model.num_params()
    p(f"Model params: {num_params:,} ({num_params/1e6:.2f}M)")
    assert 25_000_000 <= num_params <= 32_000_000, \
        f"FAIL: param count {num_params} outside 25-32M window"
    p("PASS: param count in 25-32M range")

    # --- Data loaders ---
    val_jsonl = os.path.join(REPO, "data/dataset/val.jsonl")
    batch_size = 48
    max_seq_len = 256

    train_loader = make_dataloader(
        train_jsonl, tokenizer,
        batch_size=batch_size,
        shuffle=True,
        max_seq_len=max_seq_len,
    )
    val_loader = make_dataloader(
        val_jsonl, tokenizer,
        batch_size=batch_size,
        shuffle=False,
        max_seq_len=max_seq_len,
    )
    p(f"Train: {len(train_loader.dataset)} examples")
    p(f"Val:   {len(val_loader.dataset)} examples")

    # --- Training hyper-params ---
    epochs = 20
    lr = 3e-4
    weight_decay = 0.05
    grad_clip = 1.0
    steps_per_epoch = max(len(train_loader), 1)
    max_steps = epochs * steps_per_epoch
    warmup_steps = max(1, round(0.05 * max_steps))
    eval_every = steps_per_epoch  # eval once per epoch

    p(f"steps_per_epoch={steps_per_epoch}, max_steps={max_steps}, warmup={warmup_steps}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
    )

    best_ckpt = os.path.join(REPO, "data/checkpoints/best_r3.pt")
    best_val_loss = float("inf")
    best_epoch = -1
    best_train_loss = None

    step = 0
    epoch = 0
    wall_start = time.time()
    model.train()

    while step < max_steps:
        epoch += 1
        for batch in train_loader:
            if step >= max_steps:
                break

            cur_lr = get_lr(step, max_steps, warmup_steps, lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            idx = batch["idx"].to(device)
            targets = batch["targets"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            _, loss = model(idx, targets, loss_mask)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            train_loss = loss.item()
            step += 1

            if step % eval_every == 0 or step == max_steps:
                val_loss = evaluate_loss(model, val_loader, device)
                p(f"epoch={epoch:3d}  step={step:5d}/{max_steps}"
                  f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
                  f"  lr={cur_lr:.2e}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_train_loss = train_loss
                    save_checkpoint(model, cfg, tok_path, best_ckpt)
                    p(f"  *** NEW BEST val_loss={best_val_loss:.4f} @ epoch {best_epoch} → saved {best_ckpt}")

    wall_min = (time.time() - wall_start) / 60.0
    p(f"\nTraining done. Wall-clock: {wall_min:.1f} min")
    p(f"Best val_loss={best_val_loss:.4f} @ epoch {best_epoch}, train_loss_at_best={best_train_loss:.4f}")
    p(f"Checkpoint: {best_ckpt}")

    return {
        "num_params": num_params,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "wall_min": wall_min,
    }


# ---------------------------------------------------------------------------
# STEP 3 — Score R3 on test_v2
# ---------------------------------------------------------------------------

def step3_eval_r3():
    p("\n" + "=" * 60)
    p("STEP 3 — R3 (best_r3.pt) on test_v2.jsonl")
    p("=" * 60)
    ckpt = os.path.join(REPO, "data/checkpoints/best_r3.pt")
    test = os.path.join(REPO, "data/dataset/test_v2.jsonl")
    db   = os.path.join(REPO, "data/chinook.sqlite")
    results = run_eval(ckpt, test, db)
    return results


# ---------------------------------------------------------------------------
# STEP 4 — Print comparison table
# ---------------------------------------------------------------------------

def step4_report(r2, r3_meta, r3):
    p("\n" + "=" * 70)
    p("FINAL COMPARISON TABLE")
    p("=" * 70)

    p(f"\nR3-30M metadata:")
    p(f"  num_params      : {r3_meta['num_params']:,} ({r3_meta['num_params']/1e6:.2f}M)")
    p(f"  best_val_loss   : {r3_meta['best_val_loss']:.4f}")
    p(f"  best_epoch      : {r3_meta['best_epoch']}")
    p(f"  train_loss@best : {r3_meta['best_train_loss']:.4f}")
    p(f"  wall_clock_min  : {r3_meta['wall_min']:.1f}")

    # Overall
    p("\n--- Overall ---")
    p(f"{'metric':30s}  {'R2-12M':>10}  {'R3-30M':>10}  {'delta':>10}")
    p("-" * 65)
    for key, label in [
        ("overall_accuracy",        "strict_accuracy"),
        ("nonempty_gold_accuracy",  "nonempty_gold_accuracy"),
        ("lenient_accuracy",        "lenient_accuracy"),
        ("syntactic_valid_rate",    "syntactic_valid_rate"),
    ]:
        v2 = r2.get(key, 0.0)
        v3 = r3.get(key, 0.0)
        delta = v3 - v2
        sign = "+" if delta >= 0 else ""
        p(f"  {label:28s}  {v2*100:9.1f}%  {v3*100:9.1f}%  {sign}{delta*100:8.1f}%")

    # Per-bucket
    p("\n--- Per-bucket (strict / nonempty-gold / lenient) ---")
    all_buckets = sorted(set(list(r2.get("per_bucket", {}).keys()) +
                             list(r3.get("per_bucket", {}).keys())))
    hdr = f"  {'bucket':12s}  {'R2 str':>7}  {'R3 str':>7}  {'Δstr':>7}  " \
          f"{'R2 nem':>7}  {'R3 nem':>7}  {'Δnem':>7}  " \
          f"{'R2 len':>7}  {'R3 len':>7}  {'Δlen':>7}  {'n':>5}"
    p(hdr)
    p("  " + "-" * (len(hdr) - 2))
    for bk in all_buckets:
        b2 = r2.get("per_bucket", {}).get(bk, {})
        b3 = r3.get("per_bucket", {}).get(bk, {})
        s2  = b2.get("accuracy", 0.0)
        s3  = b3.get("accuracy", 0.0)
        n2  = b2.get("nonempty_gold_accuracy", 0.0)
        n3  = b3.get("nonempty_gold_accuracy", 0.0)
        l2  = b2.get("lenient_accuracy", 0.0)
        l3  = b3.get("lenient_accuracy", 0.0)
        ntot = b3.get("total", b2.get("total", 0))
        ds = s3 - s2; dn = n3 - n2; dl = l3 - l2
        p(f"  {bk:12s}  "
          f"{s2*100:6.1f}%  {s3*100:6.1f}%  {('+' if ds>=0 else '')}{ds*100:6.1f}%  "
          f"{n2*100:6.1f}%  {n3*100:6.1f}%  {('+' if dn>=0 else '')}{dn*100:6.1f}%  "
          f"{l2*100:6.1f}%  {l3*100:6.1f}%  {('+' if dl>=0 else '')}{dl*100:6.1f}%  "
          f"{ntot:5d}")

    # Diagnose if R3 overall < R2 baseline
    r2_overall = r2.get("nonempty_gold_accuracy", 0.0)
    r3_overall = r3.get("nonempty_gold_accuracy", 0.0)
    if r3_overall < r2_overall:
        p("\n*** R3 REGRESSED vs R2 — diagnostic samples ***")
        _print_failure_samples(
            os.path.join(REPO, "data/checkpoints/best_r3.pt"),
            os.path.join(REPO, "data/dataset/test_v2.jsonl"),
            os.path.join(REPO, "data/chinook.sqlite"),
        )


def _print_failure_samples(ckpt_path, test_jsonl, db_path):
    from src.generate import load_model, make_predict_fn
    model, tokenizer = load_model(ckpt_path)
    predict_fn = make_predict_fn(model, tokenizer)

    examples = []
    with open(test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            gold = obj.get("gold_sql") or obj.get("sql", "")
            if gold:
                examples.append({"question": obj["question"], "gold_sql": gold,
                                  "bucket": obj.get("bucket", "unknown")})

    import sqlite3
    def exec_sql(sql, db):
        try:
            conn = sqlite3.connect(db)
            cur = conn.execute(sql)
            rows = cur.fetchall()
            conn.close()
            return rows
        except Exception:
            return None

    printed = 0
    for ex in examples:
        if printed >= 3:
            break
        pred = predict_fn(ex["question"])
        gold_rows = exec_sql(ex["gold_sql"], db_path)
        pred_rows = exec_sql(pred, db_path)
        if gold_rows != pred_rows:
            p(f"\n  Sample {printed+1}:")
            p(f"    question : {ex['question']}")
            p(f"    gold_sql : {ex['gold_sql']}")
            p(f"    pred_sql : {pred}")
            printed += 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    r2_results = step1_baseline()
    r3_meta    = step2_train()
    r3_results = step3_eval_r3()
    step4_report(r2_results, r3_meta, r3_results)
    p("\nDone.")
