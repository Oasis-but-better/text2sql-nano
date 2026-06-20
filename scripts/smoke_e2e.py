"""
scripts/smoke_e2e.py — End-to-end integration smoke test.

Proves: tokenizer.train → SQLDataset → GPT train loop → generate.load_model
        → make_predict_fn → evaluate.execution_accuracy all connect.

Steps:
  1. Build BPE tokenizer from eval_handcheck.jsonl corpus.
  2. Replicate 10 handcheck pairs to ~80 lines; write temp train + val JSONL.
  3. Train small GPT (n_layer=2, d_model=128, n_head=4) to overfit (~200-300 steps).
  4. Save checkpoint using exact train.py format.
  5. Load via generate.load_model, run run_eval on handcheck set itself.
  6. Report: final train loss, overall execution accuracy, per-bucket, syntactic valid rate.
"""

import dataclasses
import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tokenizer import train_tokenizer, load_tokenizer
from src.model import GPT, ModelConfig
from src.dataset import SQLDataset, collate_fn
from src.generate import load_model, make_predict_fn, run_eval
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HANDCHECK = os.path.join(REPO_ROOT, "data", "eval_handcheck.jsonl")
DB_PATH   = os.path.join(REPO_ROOT, "data", "chinook.sqlite")


def main():
    # -------------------------------------------------------------------
    # 1. Load handcheck pairs
    # -------------------------------------------------------------------
    pairs = []
    with open(HANDCHECK, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    print(f"[smoke] Loaded {len(pairs)} handcheck pairs")

    with tempfile.TemporaryDirectory() as tmpdir:
        # -------------------------------------------------------------------
        # 2. Build BPE corpus from questions + sqls
        # -------------------------------------------------------------------
        corpus_path = os.path.join(tmpdir, "corpus.txt")
        with open(corpus_path, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(p["question"] + "\n")
                gold = p.get("gold_sql") or p.get("sql")
                f.write(gold + "\n")

        tok_path = os.path.join(tmpdir, "tokenizer.json")
        print("[smoke] Training BPE tokenizer …")
        train_tokenizer([corpus_path], vocab_size=512, out_path=tok_path)
        tokenizer = load_tokenizer(tok_path)
        print(f"[smoke] Tokenizer vocab_size = {tokenizer.vocab_size}")

        # -------------------------------------------------------------------
        # 3. Build replicated train JSONL (~80 lines = 8× replicate of 10 pairs)
        # -------------------------------------------------------------------
        train_path = os.path.join(tmpdir, "train.jsonl")
        val_path   = os.path.join(tmpdir, "val.jsonl")

        replicated = []
        for _ in range(8):
            replicated.extend(pairs)

        with open(train_path, "w", encoding="utf-8") as f:
            for p in replicated:
                gold = p.get("gold_sql") or p.get("sql")
                f.write(json.dumps({"question": p["question"], "sql": gold, "bucket": p.get("bucket", "L1")}) + "\n")

        # Val = first 5 unique pairs
        with open(val_path, "w", encoding="utf-8") as f:
            for p in pairs[:5]:
                gold = p.get("gold_sql") or p.get("sql")
                f.write(json.dumps({"question": p["question"], "sql": gold, "bucket": p.get("bucket", "L1")}) + "\n")

        print(f"[smoke] Train JSONL: {len(replicated)} examples, Val: 5 examples")

        # -------------------------------------------------------------------
        # 4. Build model  — n_head=4 divides d_model=128 cleanly
        # -------------------------------------------------------------------
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"[smoke] Device: {device}")

        cfg = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            n_layer=2,
            n_head=4,
            d_model=128,
            d_ff=512,
            max_seq_len=256,
            dropout=0.0,   # 0 dropout → clean overfit
        )
        model = GPT(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[smoke] Model params: {n_params:,}")

        # -------------------------------------------------------------------
        # 5. Train loop — overfit tiny set
        # -------------------------------------------------------------------
        dataset = SQLDataset(train_path, tokenizer, max_seq_len=256)
        loader  = DataLoader(
            dataset,
            batch_size=8,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, tokenizer.pad_id),
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

        n_steps = 300
        step = 0
        last_loss = float("nan")

        print(f"[smoke] Training for {n_steps} steps …")
        model.train()
        while step < n_steps:
            for batch in loader:
                if step >= n_steps:
                    break
                idx       = batch["idx"].to(device)
                targets   = batch["targets"].to(device)
                loss_mask = batch["loss_mask"].to(device)

                _, loss = model(idx, targets, loss_mask)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                step += 1
                if step % 50 == 0:
                    print(f"  step {step:4d}/{n_steps}  loss={loss.item():.4f}")
                last_loss = loss.item()

        model.eval()
        print(f"[smoke] Final train loss: {last_loss:.4f}")

        # -------------------------------------------------------------------
        # 6. Save checkpoint (exact train.py format)
        # -------------------------------------------------------------------
        ckpt_path = os.path.join(tmpdir, "smoke.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": dataclasses.asdict(cfg),
                "tokenizer_path": tok_path,
            },
            ckpt_path,
        )
        print(f"[smoke] Checkpoint saved: {ckpt_path}")

        # -------------------------------------------------------------------
        # 7. Load via generate.load_model + run_eval on handcheck set
        # -------------------------------------------------------------------
        print("\n[smoke] Loading via generate.load_model …")
        model2, tokenizer2 = load_model(ckpt_path, device=device)

        # run_eval uses max_new_tokens=128; use 220 to handle longer SQLs
        predict_fn = make_predict_fn(model2, tokenizer2, max_new_tokens=220)

        # Normalize handcheck examples for execution_accuracy
        examples = []
        with open(HANDCHECK, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                gold = obj.get("gold_sql") or obj.get("sql")
                examples.append({"question": obj["question"], "gold_sql": gold, "bucket": obj.get("bucket", "unknown")})

        from src import evaluate as ev
        results = ev.execution_accuracy(examples, predict_fn, DB_PATH)

        print(f"\n=== Smoke E2E Results ===")
        print(f"Final train loss     : {last_loss:.4f}")
        print(f"Total examples       : {results['total']}")
        print(f"Correct              : {results['correct']}")
        print(f"Overall accuracy     : {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.1f}%)")
        print(f"Syntactic valid rate : {results['syntactic_valid_rate']:.4f} ({results['syntactic_valid_rate']*100:.1f}%)")
        print("\nPer-bucket:")
        for bucket, stats in sorted(results["per_bucket"].items()):
            print(f"  {bucket:10s}  acc={stats['accuracy']:.3f}  valid={stats['syntactic_valid_rate']:.3f}  n={stats['total']}")

        if results["overall_accuracy"] == 0.0:
            print("\n[smoke] WARNING: accuracy=0%. Diagnosing …")
            # Quick diagnosis: show first 3 predictions vs gold
            for ex in examples[:3]:
                pred = predict_fn(ex["question"])
                print(f"  Q: {ex['question']}")
                print(f"  Gold: {ex['gold_sql']}")
                print(f"  Pred: {pred!r}")
                print()

        print("\n[smoke] Chain ran without crashes." if True else "")


if __name__ == "__main__":
    main()
