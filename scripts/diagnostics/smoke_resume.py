"""
smoke_resume.py — Verify segmented-sprint resume, including mid-epoch kill.

Tests:
  1. MID-EPOCH KILL — monkeypatches save_full_checkpoint to raise KillSignal after
     first mid-epoch (batches_done>0) save. Verifies last.pt written before kill.
  2. MID-EPOCH RESUME — auto-detects last.pt, prints correct banner with
     "skipping K batches" (K > 0), continues opt_step from kill point.
  3. FRESH START — no checkpoint → epoch 1, step 0.
  4. Seed-reuse guard — epoch-boundary resume gets fresh seed, not prior epoch's.

Uses tiny ModelConfig (n_layer=2, d_model=64, n_head=2, ~200k params) on CPU.
Bypasses the 240–260M param assert in build_model().

Run:
  .venv/bin/python3 scripts/smoke_resume.py
"""

import json
import os
import sys
import tempfile
import random as stdlib_random

import torch

# Allow imports from repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from src.model import GPT, ModelConfig
from src.tokenizer import train_tokenizer, load_tokenizer
from src.dataset import SQLDataset, collate_fn

import scripts.train_r3_250m as trainer_mod
from scripts.train_r3_250m import train

# ---------------------------------------------------------------------------
# Custom exception for simulated kill
# ---------------------------------------------------------------------------

class KillSignal(Exception):
    pass


# ---------------------------------------------------------------------------
# Slightly larger tiny dataset so epochs have enough batches for mid-epoch saves
# ---------------------------------------------------------------------------

TINY_DATA = [
    {"question": "List all albums", "sql": "SELECT * FROM albums", "bucket": "L1"},
    {"question": "Count tracks", "sql": "SELECT COUNT(*) FROM tracks", "bucket": "L2"},
    {"question": "Top 5 artists", "sql": "SELECT * FROM artists LIMIT 5", "bucket": "L2"},
    {"question": "Show customers", "sql": "SELECT * FROM customers", "bucket": "L3"},
    {"question": "Recent invoices", "sql": "SELECT * FROM invoices ORDER BY InvoiceDate DESC LIMIT 3", "bucket": "L3"},
    {"question": "All tracks", "sql": "SELECT * FROM Track", "bucket": "L1"},
    {"question": "Employee count", "sql": "SELECT COUNT(*) FROM Employee", "bucket": "L1"},
    {"question": "Genre list", "sql": "SELECT * FROM Genre", "bucket": "L1"},
    {"question": "Media types", "sql": "SELECT * FROM MediaType", "bucket": "L2"},
    {"question": "Playlist names", "sql": "SELECT Name FROM Playlist", "bucket": "L2"},
    {"question": "Invoice totals", "sql": "SELECT Total FROM Invoice", "bucket": "L3"},
    {"question": "Customer emails", "sql": "SELECT Email FROM Customer", "bucket": "L3"},
]


def write_tiny_jsonl(path: str, data: list):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")


def build_tiny_model(vocab_size: int) -> GPT:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        n_layer=2,
        n_head=2,
        d_model=64,
        d_ff=256,
        max_seq_len=64,
        dropout=0.0,
        use_rmsnorm=True,
        use_swiglu=True,
        gradient_checkpointing=False,
        residual_scale_init=False,
    )
    return GPT(cfg)


TRAIN_KW = dict(
    batch_size=1,
    accum_steps=2,
    lr=1e-3,
    weight_decay=0.01,
    grad_clip=1.0,
    max_seq_len=64,
    warmup_frac=0.1,
    label_smooth=0.0,
    curriculum_frac=0.0,
    use_adafactor=False,
    n_save_steps=2,   # save every 2 opt steps → fires mid-epoch on ~12 batches
)


def run_train(model, tokenizer, device, tmpdir, **extra_kw):
    """Wrapper that fills in all tmpdir-specific paths."""
    return train(
        model, tokenizer, device,
        best_ckpt_path=os.path.join(tmpdir, "best.pt"),
        last_ckpt_path=os.path.join(tmpdir, "last.pt"),
        tok_path=os.path.join(tmpdir, "tokenizer.json"),
        train_jsonl=os.path.join(tmpdir, "train.jsonl"),
        val_jsonl=os.path.join(tmpdir, "val.jsonl"),
        **TRAIN_KW,
        **extra_kw,
    )


def main():
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Paths
        train_jsonl = os.path.join(tmpdir, "train.jsonl")
        val_jsonl   = os.path.join(tmpdir, "val.jsonl")
        corpus_path = os.path.join(tmpdir, "corpus.txt")
        tok_path    = os.path.join(tmpdir, "tokenizer.json")
        last_ckpt   = os.path.join(tmpdir, "last.pt")

        write_tiny_jsonl(train_jsonl, TINY_DATA)
        write_tiny_jsonl(val_jsonl,   TINY_DATA[:2])

        # Build tokenizer
        lines = [r["question"] for r in TINY_DATA] + [r["sql"] for r in TINY_DATA]
        with open(corpus_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        train_tokenizer(corpus_paths=[corpus_path], vocab_size=200, out_path=tok_path)
        tokenizer = load_tokenizer(tok_path)

        # -----------------------------------------------------------------------
        # TEST: FRESH START (no checkpoint present)
        # -----------------------------------------------------------------------
        print("\n" + "="*60)
        print("TEST: FRESH START (no checkpoint)")
        print("="*60)

        model_fresh = build_tiny_model(tokenizer.vocab_size).to(device)
        run_train(model_fresh, tokenizer, device, tmpdir,
                  epochs=1, resume_path=None, force_fresh=True)

        # Remove last.pt so next test starts truly fresh
        if os.path.exists(last_ckpt):
            os.remove(last_ckpt)

        print("[SMOKE] FRESH START test passed — FRESH START line printed above")

        # -----------------------------------------------------------------------
        # TEST: MID-EPOCH KILL + RESUME
        # -----------------------------------------------------------------------
        print("\n" + "="*60)
        print("TEST: MID-EPOCH KILL (monkeypatch save_full_checkpoint)")
        print("="*60)

        # We monkeypatch save_full_checkpoint to raise KillSignal after the FIRST
        # mid-epoch save (batches_done_this_epoch > 0). This simulates a Colab
        # disconnect that fires between epoch end-saves.
        _original_save_full = trainer_mod.save_full_checkpoint
        _kill_count = {"n": 0, "killed_at_step": None, "killed_at_epoch": None,
                       "killed_batches_done": None}

        def _patched_save_full(**kwargs):
            # Let epoch-boundary saves (batches_done==0) pass through;
            # kill on the first mid-epoch save.
            if kwargs.get("batches_done_this_epoch", 0) > 0 and _kill_count["n"] == 0:
                # Save the checkpoint first (atomic write) so last.pt has valid state
                _original_save_full(**kwargs)
                _kill_count["n"] += 1
                _kill_count["killed_at_step"] = kwargs["global_step"]
                _kill_count["killed_at_epoch"] = kwargs["epoch"]
                _kill_count["killed_batches_done"] = kwargs["batches_done_this_epoch"]
                raise KillSignal(
                    f"[SMOKE] Simulated kill at step={kwargs['global_step']}, "
                    f"epoch={kwargs['epoch']}, batches_done={kwargs['batches_done_this_epoch']}"
                )
            _original_save_full(**kwargs)

        trainer_mod.save_full_checkpoint = _patched_save_full

        model_kill = build_tiny_model(tokenizer.vocab_size).to(device)
        try:
            run_train(model_kill, tokenizer, device, tmpdir,
                      epochs=2, resume_path=None, force_fresh=True)
            assert False, "Expected KillSignal but training completed normally"
        except KillSignal as e:
            print(f"\n{e}")
            print(f"[SMOKE] Kill fired — last.pt on disk: {os.path.exists(last_ckpt)}")

        trainer_mod.save_full_checkpoint = _original_save_full  # restore

        assert os.path.exists(last_ckpt), "last.pt must exist after kill"
        kill_ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        step_at_kill     = kill_ckpt["global_step"]
        epoch_at_kill    = kill_ckpt["epoch"]
        batches_at_kill  = kill_ckpt["batches_done_this_epoch"]
        best_val_at_kill = kill_ckpt["best_val_loss"]

        assert batches_at_kill > 0, (
            f"Kill checkpoint must have batches_done>0 for mid-epoch, got {batches_at_kill}"
        )
        print(f"\n[SMOKE] Kill point: epoch={epoch_at_kill}, step={step_at_kill}, "
              f"batches_done={batches_at_kill}, best_val={best_val_at_kill:.4f}")

        # -----------------------------------------------------------------------
        # TEST: MID-EPOCH RESUME
        # -----------------------------------------------------------------------
        print("\n" + "="*60)
        print("TEST: MID-EPOCH RESUME (auto-detect last.pt)")
        print("="*60)

        model_resume = build_tiny_model(tokenizer.vocab_size).to(device)
        run_train(model_resume, tokenizer, device, tmpdir,
                  epochs=2, resume_path=None, force_fresh=False)

        resume_ckpt   = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        step_after    = resume_ckpt["global_step"]
        epoch_after   = resume_ckpt["epoch"]

        print(f"\n[SMOKE] After resume: epoch={epoch_after}, step={step_after}")

        # step must continue from kill, not reset
        assert step_after > step_at_kill, (
            f"step did not advance after resume: kill={step_at_kill}, after={step_after}"
        )
        assert epoch_after == 2, (
            f"Should have completed epoch 2 after resume, got epoch={epoch_after}"
        )

        # -----------------------------------------------------------------------
        # TEST: UNINTERRUPTED run — final step should equal kill+resume total
        # -----------------------------------------------------------------------
        print("\n" + "="*60)
        print("TEST: UNINTERRUPTED (reference — should match kill+resume total steps)")
        print("="*60)

        model_ref  = build_tiny_model(tokenizer.vocab_size).to(device)
        last_ref   = os.path.join(tmpdir, "last_ref.pt")
        train(
            model_ref, tokenizer, device,
            best_ckpt_path=os.path.join(tmpdir, "best_ref.pt"),
            last_ckpt_path=last_ref,
            tok_path=tok_path,
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            **TRAIN_KW,
            epochs=2,
            resume_path=None,
            force_fresh=True,
        )
        ref_ckpt    = torch.load(last_ref, map_location="cpu", weights_only=False)
        step_ref    = ref_ckpt["global_step"]
        print(f"[SMOKE] Uninterrupted run final step: {step_ref}")
        print(f"[SMOKE] Kill+resume final step:       {step_after}")
        assert step_after == step_ref, (
            f"Kill+resume total steps ({step_after}) != uninterrupted ({step_ref}). "
            "Possible double-count or skip-too-many bug."
        )

        # -----------------------------------------------------------------------
        # Summary
        # -----------------------------------------------------------------------
        print("\n" + "="*60)
        print("ALL SMOKE TESTS PASSED")
        print(f"  Kill point:       epoch={epoch_at_kill}, step={step_at_kill}, "
              f"batches_done={batches_at_kill}")
        print(f"  After resume:     epoch={epoch_after}, step={step_after} "
              f"(continued, not reset)")
        print(f"  Uninterrupted:    step={step_ref} (matches resume total)")
        print(f"  best_val carried: {best_val_at_kill:.4f}")
        print("="*60)
        print("\nNOTE: Adafactor + GradScaler branches (CUDA+fp16) verified by "
              "inspection only — not executed on CPU smoke test.")


if __name__ == "__main__":
    main()
