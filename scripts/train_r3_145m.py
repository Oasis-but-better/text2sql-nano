"""
train_r3_145m.py — Round-3 training script, ~145M parameter variant.

Architecture (Vertical 5 — same flags as 250M):
  use_rmsnorm=True  → RMSNorm replaces LayerNorm in all blocks
  use_swiglu=True   → SwiGLU MLP (gate/up/down, h≈(8/3)*d_model≈2432)
  gradient_checkpointing=False → OFF; T4 has memory headroom, no activation recompute → ~30% faster

Model config: n_layer=14, d_model=928, n_head=16, head_dim=58
  → measured num_params = 146,755,776 (146.76M)
  Ladder point: 12M→30M→75M→145M→243M

Training upgrades (Vertical 4 + this run):
  Effective batch = 32 × 1 = 32 (batch_size=32, accum_steps=1, no accumulation).
  GRADIENT CHECKPOINTING = OFF — T4 16GB has headroom; skip activation recompute.
  MIXED PRECISION — bf16 on A100/L4, fp16 on T4/V100.
  ADAMW — optimizer (lr=3e-4, betas=(0.9,0.95)). USE_ADAFACTOR=False.
  EPOCHS = 12 — ~49k dense examples; val-based early-stop + resume handle exact count.
  LABEL_SMOOTH = 0.0 — plain cross-entropy (no label smoothing).
  CURRICULUM_FRAC = 0.0 — curriculum FULLY DISABLED (0 curriculum epochs, all shuffle).
  LR FLOOR = 1e-5 — cosine schedule never decays below 1e-5.
  MAX_SEQ_LEN = 224 — p99 token length = 155.
  Est. T4 peak VRAM: ~8-10GB (weights 0.56GB + master fp32 1.12GB + AdamW 2.24GB
    + grads 0.56GB + activations+attn ~3-4GB + overhead → ~7.5-9.5GB total).

Runs as a detached background job; results written to disk, NOT stdout return.
Output files:
  data/train_corpus.txt                — tokenizer training corpus (shared)
  data/tokenizer_r3_145m.json         — BPE tokenizer (vocab_size=4000, built fresh; DOWNLOAD with the .pt)
  data/checkpoints/best_r3_145m.pt   — best checkpoint by val loss
  data/r3_145m_results.json           — full metrics + eval dict
  data/r3_145m_DONE.txt               — one-line done marker

Usage:
  .venv/bin/python3 scripts/train_r3_145m.py 2>&1 | tee logs/train_r3_145m.log
"""

import argparse
import ast
import dataclasses
import json
import math
import os
import random
import shutil
import sys
import time
import traceback

import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow imports from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, ModelConfig
from src.tokenizer import train_tokenizer, load_tokenizer
from src.dataset import SQLDataset, collate_fn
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
TOK_PATH     = os.path.join(REPO_ROOT, "data", "tokenizer_r3_145m.json")
CKPT_DIR     = os.path.join(REPO_ROOT, "data", "checkpoints")
BEST_CKPT    = os.path.join(CKPT_DIR, "best_r3_145m.pt")
LAST_CKPT    = os.path.join(CKPT_DIR, "last_r3_145m.pt")
RESULTS_PATH = os.path.join(REPO_ROOT, "data", "r3_145m_results.json")
DONE_PATH    = os.path.join(REPO_ROOT, "data", "r3_145m_DONE.txt")

# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------

VOCAB_SIZE   = 4000
BATCH_SIZE   = 32        # T4 utilization: batch 32 fills ~8-10GB vs 4GB at batch 8
ACCUM_STEPS  = 1         # effective batch = 32 × 1 = 32 (no accumulation)
LR           = 3e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP    = 1.0
EPOCHS       = 12        # per user directive; val-best-ckpt + resume handle exact cutoff
MAX_SEQ_LEN  = 224       # p99 token length = 155 → 224 safe; was 256
WARMUP_FRAC  = 0.05      # ~5% warmup
LABEL_SMOOTH = 0.0       # plain cross-entropy (no label smoothing)

# Adafactor: default True for 250M (saves memory vs AdamW).
# Set USE_ADAFACTOR=False to use AdamW instead.
USE_ADAFACTOR = False

# torch.compile: enabled on CUDA (big win); off on MPS (flaky) and CPU.
# Gated inside build_model() so mps/cpu paths are unaffected.
USE_COMPILE = True

# ~145M param config (use_swiglu=True, use_rmsnorm=True)
# n_layer=14, d_model=928, n_head=16 → SwiGLU h=2432 → 146,755,776 params (146.76M)
N_LAYER = 14
N_HEAD  = 16
D_MODEL = 928
D_FF    = 3712           # 4 * D_MODEL — used only if use_swiglu=False (unused here)
DROPOUT = 0.15

SEED = 0

# Curriculum: sort easy→hard for first CURRICULUM_FRAC fraction of epochs
CURRICULUM_FRAC = 0.0    # curriculum disabled (shuffle every epoch)

# Mid-epoch resume: save last_r3_145m.pt every N optimizer steps (in addition
# to every full epoch). A kill between saves loses at most N_SAVE_STEPS steps.
N_SAVE_STEPS = 500

# Bucket rank for curriculum sorting (lower = easier)
BUCKET_RANK = {"L1": 0, "L2": 1, "L3": 2, "L4": 3, "L5": 4}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return max(base_lr * 0.5 * (1.0 + math.cos(math.pi * progress)), 1e-5)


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
    """Save BEST checkpoint — minimal schema for inference/eval (unchanged)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # torch.compile wraps model — unwrap to get clean state_dict keys (no _orig_mod. prefix)
    raw_model = getattr(model, "_orig_mod", model)
    torch.save(
        {
            "model_state_dict": raw_model.state_dict(),
            "model_config":     dataclasses.asdict(cfg),
            "tokenizer_path":   tok_path,
        },
        path,
    )


def save_full_checkpoint(
    model: GPT,
    cfg: ModelConfig,
    tok_path: str,
    optimizer,
    scaler,           # may be None (MPS/CPU/bf16 paths)
    epoch: int,
    global_step: int,
    best_val_loss: float,
    best_epoch: int,
    best_train_loss: float,
    epoch_generator_seed: int,
    batches_done_this_epoch: int,
    hyperparams: dict,
    path: str,
):
    """
    Save FULL training state to path atomically (write temp then os.replace).
    Written every N_SAVE_STEPS optimizer steps AND at end of each epoch.
    Schema version 2; does NOT replace best_r3_145m.pt (that schema is unchanged).

    Mid-epoch resume uses per-epoch generator (option A):
      epoch_generator_seed — seed used to construct this epoch's DataLoader shuffle.
      batches_done_this_epoch — how many micro-batches completed so far this epoch.
      On resume: rebuild loader with same seed → skip batches_done_this_epoch batches.

    NOTE: torch.compile is CUDA-only; _orig_mod unwrap is by symmetry with save_checkpoint
    and is never exercised on CPU smoke-test runs (compile is disabled on CPU/MPS).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)

    ckpt = {
        "ckpt_format":               2,
        "model_state_dict":          raw_model.state_dict(),
        "model_config":              dataclasses.asdict(cfg),
        "tokenizer_path":            tok_path,
        "optimizer_state_dict":      optimizer.state_dict(),
        "epoch":                     epoch,
        "global_step":               global_step,
        "best_val_loss":             best_val_loss,
        "best_epoch":                best_epoch,
        "best_train_loss":           best_train_loss,
        "epoch_generator_seed":      epoch_generator_seed,
        "batches_done_this_epoch":   batches_done_this_epoch,
        "hyperparams":               hyperparams,
        # RNG states — all stored on CPU (set_rng_state requires CPU tensor)
        "rng_torch":                 torch.get_rng_state().cpu(),
        "rng_numpy":                 np.random.get_state(),
        "rng_python":                random.getstate(),
    }

    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    if torch.cuda.is_available():
        ckpt["rng_cuda"] = torch.cuda.get_rng_state().cpu()

    # Atomic write: write to .tmp in same directory, then os.replace
    tmp_path = path + ".tmp"
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)


def load_full_checkpoint(path: str, device: torch.device) -> dict:
    """
    Load a full training-state checkpoint saved by save_full_checkpoint.
    map_location ensures optimizer tensors land on current device.
    RNG state tensors are kept on CPU (required by set_rng_state).
    """
    # Load everything onto device; RNG tensors will be moved to CPU below.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt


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
    # Persist tokenizer to Drive-backed CKPT_DIR so it survives runtime death.
    # Guarded try/except so local runs (no Drive symlink) don't break.
    try:
        ckpt_tok = os.path.join(CKPT_DIR, "tokenizer_r3_145m.json")
        os.makedirs(CKPT_DIR, exist_ok=True)
        shutil.copy(TOK_PATH, ckpt_tok)
        print(f"    Tokenizer also persisted → {ckpt_tok}", flush=True)
    except Exception as _e:
        print(f"    WARNING: could not persist tokenizer to {CKPT_DIR}: {_e}", flush=True)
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
        use_rmsnorm=True,
        use_swiglu=True,
        gradient_checkpointing=False,  # OFF: T4 has headroom; no activation recompute → ~30% faster
        residual_scale_init=True,      # GPT-2 style 1/sqrt(2*n_layer) at init
    )
    model    = GPT(cfg).to(device)
    n_params = model.num_params()
    print(f"    num_params: {n_params:,}  (~{n_params/1e6:.1f}M)", flush=True)
    assert 140_000_000 <= n_params <= 155_000_000, (
        f"PARAM COUNT OUT OF RANGE: {n_params:,} — expected 140-155M"
    )

    if USE_COMPILE and device.type == "cuda":
        print("    torch.compile enabled (may be slow on first step) ...", flush=True)
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"    WARNING: torch.compile failed ({e}), continuing without.", flush=True)

    return model, cfg, n_params


# ---------------------------------------------------------------------------
# Curriculum DataLoader
#
# Strategy: load SQLDataset with bucket metadata, sort examples by bucket rank
# for the first CURRICULUM_EPOCHS epochs, then shuffle normally.
#
# Implementation: build a CurriculumSQLDataset that wraps the base dataset and
# exposes a re-order method. For curriculum epochs we iterate in sorted order;
# for normal epochs we shuffle via DataLoader(shuffle=True).
# ---------------------------------------------------------------------------

class CurriculumSQLDataset(Dataset):
    """
    Wraps SQLDataset but also stores per-example bucket rank for curriculum sorting.

    Re-reads the JSONL to extract bucket info, then pairs each encoded example
    with its rank. Exposes sorted_indices() for curriculum-phase loaders.
    """

    def __init__(self, jsonl_path: str, tokenizer, max_seq_len: int = 256):
        self.tokenizer    = tokenizer
        self.max_seq_len  = max_seq_len
        self.examples     = []   # list of {"input_ids": list, "loss_mask": list}
        self.bucket_ranks = []   # parallel list of int ranks

        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj     = json.loads(line)
                question = obj["question"]
                sql      = obj.get("sql") or obj.get("gold_sql")
                if sql is None:
                    continue

                encoded = tokenizer.encode_pair(question, sql)
                if len(encoded["input_ids"]) > max_seq_len:
                    skipped += 1
                    continue

                bucket = obj.get("bucket", "L3")  # default mid-rank if missing
                rank   = BUCKET_RANK.get(bucket, 2)
                self.examples.append(encoded)
                self.bucket_ranks.append(rank)

        if skipped:
            print(f"[CurriculumSQLDataset] skipped {skipped} over-length examples")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]

    def sorted_indices(self) -> list:
        """Return indices sorted easy→hard by bucket rank."""
        return sorted(range(len(self.examples)), key=lambda i: self.bucket_ranks[i])


class SortedSubsetSampler(torch.utils.data.Sampler):
    """Yields indices in the pre-specified order (for curriculum phase)."""

    def __init__(self, indices: list):
        self._indices = indices

    def __iter__(self):
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def make_curriculum_loader(
    dataset: CurriculumSQLDataset,
    pad_id: int,
    batch_size: int = BATCH_SIZE,
) -> DataLoader:
    """DataLoader in sorted (curriculum) order — no shuffle."""
    sorted_idx = dataset.sorted_indices()
    sampler    = SortedSubsetSampler(sorted_idx)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=lambda b: collate_fn(b, pad_id),
        drop_last=False,
    )


def make_shuffle_loader(
    dataset: CurriculumSQLDataset,
    pad_id: int,
    batch_size: int = BATCH_SIZE,
    generator: torch.Generator = None,
) -> DataLoader:
    """
    Standard shuffled DataLoader for normal training phase.
    Pass a seeded generator for mid-epoch resume reproducibility:
      gen = torch.Generator(); gen.manual_seed(seed)
      loader = make_shuffle_loader(dataset, pad_id, batch_size, generator=gen)
    Rebuild with same seed on resume → identical batch order → skip already-seen batches.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(generator is None),   # shuffle=True only when no explicit generator
        sampler=None if generator is None else torch.utils.data.RandomSampler(
            dataset, generator=generator
        ),
        collate_fn=lambda b: collate_fn(b, pad_id),
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# Masked cross-entropy with label smoothing
#
# Applied only over the SQL-span tokens (loss_mask==1 after the internal
# model shift). Standard CE with label_smoothing is per-token; we replicate
# that manually so we can apply the mask.
# ---------------------------------------------------------------------------

def masked_ce_label_smooth(
    logits: torch.Tensor,         # (B, T-1, V)
    targets: torch.Tensor,        # (B, T-1)
    mask: torch.Tensor,           # (B, T-1) float
    vocab_size: int,
    label_smoothing: float = 0.1,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Per-token CE with label smoothing, masked to SQL-span tokens only.
    Uses PyTorch's built-in label_smoothing param so gradients are correct.
    """
    B_T = logits.shape[0] * logits.shape[1]
    # F.cross_entropy with label_smoothing, reduction=none
    per_token = F.cross_entropy(
        logits.reshape(B_T, vocab_size),
        targets.reshape(B_T),
        label_smoothing=label_smoothing,
        reduction="none",
    ).view(logits.shape[0], logits.shape[1])   # (B, T-1)
    masked = per_token * mask
    denom  = mask.sum().clamp(min=1.0)
    return masked.sum() / denom


# ---------------------------------------------------------------------------
# Step 4: Train (with gradient accumulation + curriculum + label smoothing
#               + mixed precision + gradient checkpointing + Adafactor)
# ---------------------------------------------------------------------------

def train(
    model: GPT,
    tokenizer,
    device: torch.device,
    *,
    # --- paths (default to module-level constants) ---
    best_ckpt_path: str = None,
    last_ckpt_path: str = None,
    tok_path: str = None,
    train_jsonl: str = None,
    val_jsonl: str = None,
    # --- hyperparams (default to module-level constants) ---
    epochs: int = None,
    batch_size: int = None,
    accum_steps: int = None,
    lr: float = None,
    weight_decay: float = None,
    grad_clip: float = None,
    max_seq_len: int = None,
    warmup_frac: float = None,
    label_smooth: float = None,
    curriculum_frac: float = None,
    use_adafactor: bool = None,
    n_save_steps: int = None,
    # --- resume ---
    resume_path: str = None,   # explicit path; None → auto-detect last_ckpt_path
    force_fresh: bool = False,  # --fresh: ignore any existing checkpoint
) -> dict:
    # Fill defaults from module-level constants
    if best_ckpt_path is None:  best_ckpt_path  = BEST_CKPT
    if last_ckpt_path is None:  last_ckpt_path  = LAST_CKPT
    if tok_path is None:        tok_path        = TOK_PATH
    if train_jsonl is None:     train_jsonl     = TRAIN_JSONL
    if val_jsonl is None:       val_jsonl       = VAL_JSONL
    if epochs is None:          epochs          = EPOCHS
    if batch_size is None:      batch_size      = BATCH_SIZE
    if accum_steps is None:     accum_steps     = ACCUM_STEPS
    if lr is None:              lr              = LR
    if weight_decay is None:    weight_decay    = WEIGHT_DECAY
    if grad_clip is None:       grad_clip       = GRAD_CLIP
    if max_seq_len is None:     max_seq_len     = MAX_SEQ_LEN
    if warmup_frac is None:     warmup_frac     = WARMUP_FRAC
    if label_smooth is None:    label_smooth    = LABEL_SMOOTH
    if curriculum_frac is None: curriculum_frac = CURRICULUM_FRAC
    if use_adafactor is None:   use_adafactor   = USE_ADAFACTOR
    if n_save_steps is None:    n_save_steps    = N_SAVE_STEPS

    hyperparams = dict(
        epochs=epochs, batch_size=batch_size, accum_steps=accum_steps,
        lr=lr, weight_decay=weight_decay, grad_clip=grad_clip,
        max_seq_len=max_seq_len, warmup_frac=warmup_frac,
        label_smooth=label_smooth, curriculum_frac=curriculum_frac,
        use_adafactor=use_adafactor, n_save_steps=n_save_steps,
    )

    print("[4/5] Training ...", flush=True)
    print(f"    batch_size={batch_size}, accum_steps={accum_steps}, "
          f"effective_batch={batch_size * accum_steps} (no accumulation)", flush=True)

    # Mixed-precision setup
    # CUDA → bf16 if GPU supports it (A100/L4/H100), else fp16 (T4/V100/Turing)
    # MPS  → float16 (MPS does not support bfloat16 autocast; UNCHANGED)
    # CPU  → autocast disabled (fp32 fallback)
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    elif device.type == "mps":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.float32  # CPU: autocast disabled anyway
    amp_enabled = device.type != "cpu"

    # GradScaler needed only for CUDA + fp16 (bf16 is numerically stable without it;
    # MPS does not support GradScaler; CPU has no amp).
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.cuda.amp.GradScaler() if use_scaler else None

    gpu_info = ""
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name()
        gpu_capability = torch.cuda.get_device_capability()
        gpu_info = f" — {gpu_name} (sm_{gpu_capability[0]}{gpu_capability[1]})"

    print(
        f"    Mixed precision: device_type={device.type}, dtype={amp_dtype}, "
        f"enabled={amp_enabled}, GradScaler={use_scaler}{gpu_info}",
        flush=True,
    )

    train_dataset = CurriculumSQLDataset(train_jsonl, tokenizer, max_seq_len=max_seq_len)
    pad_id        = tokenizer.pad_id

    val_loader = DataLoader(
        SQLDataset(val_jsonl, tokenizer, max_seq_len=max_seq_len),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id),
        drop_last=False,
    )

    curriculum_epochs = round(curriculum_frac * epochs)   # 0.0 → 0 (fully disabled)
    if curriculum_epochs == 0:
        print(f"    Curriculum: DISABLED (curriculum_frac={curriculum_frac}) → all {epochs} epochs shuffle", flush=True)
    else:
        print(f"    Curriculum epochs: 1–{curriculum_epochs} (sorted easy→hard), "
              f"normal epochs: {curriculum_epochs+1}–{epochs}", flush=True)
    print(f"    Train: {len(train_dataset)} examples, "
          f"Val: {len(val_loader.dataset)} examples", flush=True)

    # Estimate opt steps using shuffle loader length (same dataset, same drop_last)
    sample_loader        = make_shuffle_loader(train_dataset, pad_id, batch_size)
    steps_per_epoch      = max(len(sample_loader), 1)
    opt_steps_per_epoch  = max(steps_per_epoch // accum_steps, 1)
    max_opt_steps        = epochs * opt_steps_per_epoch
    warmup_steps         = max(1, int(warmup_frac * max_opt_steps))
    print(f"    {epochs} epochs × {steps_per_epoch} batches "
          f"= {max_opt_steps} optimizer steps, warmup={warmup_steps}", flush=True)

    # Optimizer: Adafactor (saves ~60% memory vs AdamW for 250M params) or AdamW.
    # Adafactor with explicit LR uses momentum-free updates — compatible with cosine schedule.
    # AdamW path: set USE_ADAFACTOR=False.
    if use_adafactor:
        from torch.optim import Adafactor
        optimizer = Adafactor(
            model.parameters(),
            lr=lr,
            beta2_decay=-0.8,
            eps=(None, 1e-3),
            weight_decay=weight_decay,
        )
        print("    Optimizer: Adafactor (USE_ADAFACTOR=True)", flush=True)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
        )
        print("    Optimizer: AdamW (USE_ADAFACTOR=False)", flush=True)

    # -----------------------------------------------------------------------
    # Resume detection
    # Priority: --resume <path> > auto-detect last_ckpt_path > fresh start.
    # --fresh forces fresh start regardless.
    # -----------------------------------------------------------------------
    best_val_loss   = float("inf")
    best_epoch      = -1
    best_train_loss = float("nan")
    opt_step        = 0
    current_lr      = lr
    start_epoch     = 1
    # mid-epoch resume state (epoch-boundary resume if None)
    resume_batches_skip    = 0
    resume_epoch_gen_seed  = None

    if not force_fresh:
        # Determine which checkpoint to try
        ckpt_to_load = None
        if resume_path is not None:
            ckpt_to_load = resume_path
        elif os.path.exists(last_ckpt_path):
            ckpt_to_load = last_ckpt_path

        if ckpt_to_load is not None:
            print(f"    Loading checkpoint: {ckpt_to_load}", flush=True)
            ckpt = load_full_checkpoint(ckpt_to_load, device)

            fmt = ckpt.get("ckpt_format", 0)
            if fmt < 2:
                print(
                    f"    WARNING: checkpoint format {fmt} < 2 — skipping resume "
                    f"(not a full-state ckpt). Starting fresh.",
                    flush=True,
                )
            else:
                # Restore model weights (unwrap _orig_mod on load, by symmetry with save)
                raw_model = getattr(model, "_orig_mod", model)
                raw_model.load_state_dict(ckpt["model_state_dict"])

                # Restore optimizer
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])

                # Restore scaler (only if both sides use fp16 + CUDA)
                if scaler is not None and "scaler_state_dict" in ckpt:
                    scaler.load_state_dict(ckpt["scaler_state_dict"])

                # Restore training counters
                opt_step        = ckpt["global_step"]
                start_epoch     = ckpt["epoch"]       # epoch that was in-progress when saved
                best_val_loss   = ckpt["best_val_loss"]
                best_epoch      = ckpt["best_epoch"]
                best_train_loss = ckpt["best_train_loss"]

                # Restore RNG states — must be CPU tensors
                torch.set_rng_state(ckpt["rng_torch"].cpu())
                np.random.set_state(ckpt["rng_numpy"])
                random.setstate(ckpt["rng_python"])
                if torch.cuda.is_available() and "rng_cuda" in ckpt:
                    torch.cuda.set_rng_state(ckpt["rng_cuda"].cpu())

                # Mid-epoch resume: if saved mid-epoch, skip already-seen batches
                resume_epoch_gen_seed = ckpt.get("epoch_generator_seed")
                resume_batches_skip   = ckpt.get("batches_done_this_epoch", 0)

                # If saved exactly at epoch-end, advance to next epoch
                # (batches_done_this_epoch resets to 0 at epoch end save)
                if resume_batches_skip == 0:
                    start_epoch = start_epoch + 1

                print(
                    f"\n{'='*60}\n"
                    f"RESUMING from epoch {start_epoch}, step {opt_step}, "
                    f"best_val {best_val_loss:.4f}\n"
                    f"{'='*60}\n",
                    flush=True,
                )

                if start_epoch > epochs:
                    print(
                        f"    All {epochs} epochs already completed in checkpoint. "
                        f"Skipping training loop.",
                        flush=True,
                    )
                    return {
                        "best_val_loss":      best_val_loss,
                        "best_epoch":         best_epoch,
                        "train_loss_at_best": best_train_loss,
                    }
    else:
        print("    --fresh flag set: ignoring any existing checkpoint.", flush=True)

    if start_epoch == 1 and opt_step == 0:
        print("    FRESH START: epoch 1, step 0", flush=True)
        # Seed Python random for deterministic per-epoch shuffle seeds on fresh runs.
        # Matches torch.manual_seed(SEED) already called in main() for full reproducibility.
        random.seed(SEED)

    model.train()

    def _make_full_ckpt_kwargs(epoch, global_step, best_val, best_ep, best_tr,
                               epoch_gen_seed, batches_done):
        return dict(
            model=model, cfg=model.cfg, tok_path=tok_path,
            optimizer=optimizer, scaler=scaler,
            epoch=epoch, global_step=global_step,
            best_val_loss=best_val, best_epoch=best_ep, best_train_loss=best_tr,
            epoch_generator_seed=epoch_gen_seed,
            batches_done_this_epoch=batches_done,
            hyperparams=hyperparams,
            path=last_ckpt_path,
        )

    for epoch in range(start_epoch, epochs + 1):
        # Per-epoch generator seed (option A for reproducible mid-epoch resume).
        # Reuse saved seed ONLY when resuming mid-epoch (batches_skip > 0); this
        # ensures the rebuild of the DataLoader with the same seed gives the same
        # batch permutation so we can skip already-seen batches correctly.
        # An epoch-boundary resume (batches_skip==0) gets a fresh seed so epoch
        # E+1 does NOT accidentally clone epoch E's shuffle order.
        if epoch == start_epoch and resume_batches_skip > 0 and resume_epoch_gen_seed is not None:
            epoch_gen_seed = resume_epoch_gen_seed
        else:
            epoch_gen_seed = random.randint(0, 2**31 - 1)

        # Choose curriculum vs. shuffle loader
        if epoch <= curriculum_epochs:
            train_loader = make_curriculum_loader(train_dataset, pad_id, batch_size)
            phase_label  = "curriculum"
        else:
            # Shuffle with per-epoch generator for reproducible mid-epoch resume
            gen = torch.Generator()
            gen.manual_seed(epoch_gen_seed)
            train_loader = make_shuffle_loader(train_dataset, pad_id, batch_size, generator=gen)
            phase_label  = "shuffle"

        epoch_loss_sum = 0.0
        epoch_steps    = 0

        # Mid-epoch resume: skip already-processed batches.
        # Only applies on the first resumed epoch (resume_batches_skip > 0).
        # Skip must be a multiple of accum_steps so gradient accumulation is clean.
        # CAVEAT: skipped batches contribute neither to epoch_loss_sum nor RNG advance
        # beyond DataLoader iteration. Loss average for resumed epoch covers only
        # remaining batches — this is a cosmetic difference, not a training error.
        batches_to_skip = 0
        if epoch == start_epoch and resume_batches_skip > 0:
            # Align skip to accum boundary (should already be aligned from save logic)
            batches_to_skip = (resume_batches_skip // accum_steps) * accum_steps
            print(
                f"    Mid-epoch resume: skipping {batches_to_skip} batches "
                f"(saved at batch {resume_batches_skip})",
                flush=True,
            )

        optimizer.zero_grad()
        batches_done_this_epoch = batches_to_skip  # tracks absolute batch count in epoch

        for batch_idx, batch in enumerate(train_loader):
            # Skip already-processed batches on resumed epoch
            if batch_idx < batches_to_skip:
                continue

            idx       = batch["idx"].to(device)
            targets   = batch["targets"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            # Forward + loss under autocast (fp16 on MPS, bf16 on CPU).
            # Master weights remain fp32 (optimizer works on fp32 params).
            # MPS does not support GradScaler, so we rely on fp32 master weights.
            try:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    # Forward — get logits only (no internal loss, we compute it here
                    # so we can apply label smoothing with the mask)
                    logits, _ = model(idx)   # (B, T, V) — no targets so loss=None

                    # Replicate model.forward's shift: predict t+1 from t
                    shift_logits  = logits[:, :-1, :].contiguous()     # (B, T-1, V)
                    shift_targets = targets[:, 1:].contiguous()        # (B, T-1)
                    shift_mask    = loss_mask[:, 1:].float().contiguous()  # (B, T-1)

                    loss = masked_ce_label_smooth(
                        shift_logits, shift_targets, shift_mask,
                        vocab_size=model.cfg.vocab_size,
                        label_smoothing=label_smooth,
                    )
            except RuntimeError as e:
                # fp32 fallback if autocast errors (e.g. unsupported MPS op)
                if "autocast" in str(e).lower() or "dtype" in str(e).lower():
                    print(f"    WARNING: autocast error ({e}); falling back to fp32.", flush=True)
                    amp_enabled = False
                    logits, _ = model(idx)
                    shift_logits  = logits[:, :-1, :].contiguous()
                    shift_targets = targets[:, 1:].contiguous()
                    shift_mask    = loss_mask[:, 1:].float().contiguous()
                    loss = masked_ce_label_smooth(
                        shift_logits, shift_targets, shift_mask,
                        vocab_size=model.cfg.vocab_size,
                        label_smoothing=label_smooth,
                    )
                else:
                    raise

            scaled_loss = loss / accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_loss_sum += loss.item()
            epoch_steps    += 1
            batches_done_this_epoch += 1

            is_last_batch = (batch_idx == len(train_loader) - 1)
            if (batch_idx + 1) % accum_steps == 0 or is_last_batch:
                current_lr = get_lr(opt_step, max_opt_steps, warmup_steps, lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % 100 == 0:
                    step_loss = epoch_loss_sum / max(epoch_steps, 1)
                    print(
                        f"step {opt_step}/{max_opt_steps} epoch {epoch} "
                        f"loss {step_loss:.4f} lr {current_lr:.2e}",
                        flush=True,
                    )

                # Mid-epoch N-step save (every n_save_steps after optimizer update,
                # no pending gradients). batches_done_this_epoch is aligned to accum
                # boundary here since we just finished an accumulation cycle.
                if opt_step % n_save_steps == 0:
                    save_full_checkpoint(**_make_full_ckpt_kwargs(
                        epoch=epoch, global_step=opt_step,
                        best_val=best_val_loss, best_ep=best_epoch, best_tr=best_train_loss,
                        epoch_gen_seed=epoch_gen_seed,
                        batches_done=batches_done_this_epoch,
                    ))

        train_loss = epoch_loss_sum / max(epoch_steps, 1)
        val_loss   = evaluate_loss(model, val_loader, device)

        print(
            f"    Epoch {epoch:3d}/{epochs} [{phase_label}]  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"lr={current_lr:.2e}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss   = val_loss
            best_epoch      = epoch
            best_train_loss = train_loss
            save_checkpoint(model, model.cfg, tok_path, best_ckpt_path)
            print(f"    *** New best val_loss={best_val_loss:.4f} → saved {best_ckpt_path}",
                  flush=True)

        # End-of-epoch save: batches_done_this_epoch=0 signals "epoch fully complete"
        # so next resume advances to epoch+1.
        save_full_checkpoint(**_make_full_ckpt_kwargs(
            epoch=epoch, global_step=opt_step,
            best_val=best_val_loss, best_ep=best_epoch, best_tr=best_train_loss,
            epoch_gen_seed=epoch_gen_seed,
            batches_done=0,
        ))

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
    # -----------------------------------------------------------------------
    # CLI flags
    #   --resume <path>   explicit checkpoint to resume from
    #   --fresh           force fresh start (ignore last_r3_250m.pt)
    # No flags: auto-resume from last_r3_145m.pt if it exists (Colab workflow).
    # -----------------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Train R3 145M Text-to-SQL model")
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume", metavar="PATH", default=None,
        help="Resume from explicit checkpoint path (must be a full-state ckpt_format==2 file)",
    )
    resume_group.add_argument(
        "--fresh", action="store_true", default=False,
        help="Force fresh start — ignore any existing last_r3_145m.pt",
    )
    args = parser.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)   # deterministic per-epoch shuffle seeds on fresh runs
    np.random.seed(SEED)

    t0      = time.time()
    results: dict = {}

    try:
        # Device — CUDA first (Colab/cloud GPU), then MPS (Apple Silicon), then CPU
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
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

        # 4. Train (auto-resume unless --fresh)
        train_info = train(
            model, tokenizer, device,
            resume_path=args.resume,
            force_fresh=args.fresh,
        )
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
