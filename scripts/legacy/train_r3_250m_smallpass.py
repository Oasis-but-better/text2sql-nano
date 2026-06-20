"""
train_r3_250m_smallpass.py — Short-pass variant (8 epochs) for directional testing.

Architecture upgrades (Vertical 5):
  use_rmsnorm=True  → RMSNorm replaces LayerNorm in all blocks
  use_swiglu=True   → SwiGLU MLP (gate/up/down, h≈(8/3)*d_model≈3456)
  gradient_checkpointing=True → reduces activation memory; no param change

Training upgrades (Vertical 4 + this run):
  CURRICULUM — first ~30% of steps, dataset sorted easy→hard by bucket rank
               (L1<L2<L3<L4<L5). Implemented by pre-sorting the SQLDataset
               examples list for the first CURRICULUM_EPOCHS epochs, then
               switching to shuffled DataLoader for remaining epochs.
  LABEL SMOOTHING 0.1 — applied only over non-ignored (SQL-span) tokens via
               per-token cross_entropy with label_smoothing in loss computation.
  Effective batch = 8 × 6 = 48 (MPS memory-safe for 250M).
  MIXED PRECISION — torch.autocast(device_type, float16 on MPS / bfloat16 on CPU).
               Master weights stay fp32; no GradScaler needed (MPS doesn't support it).
  ADAFACTOR — default optimizer (saves ~60% vs AdamW for 250M). Set USE_ADAFACTOR=False
               to fall back to AdamW. Adafactor with lr=None uses internal adaptive LR;
               we supply explicit LR for compatibility with our cosine schedule.
  EPOCHS = 8 — short directional pass.
  MAX_SEQ_LEN = 224 — measured p99 token length = 155 (comfortably under 224).
  USE_COMPILE — torch.compile behind flag; default False (MPS support limited).
  Aux head: SKIPPED — would require new state_dict keys (table-prediction linear)
            which would break the flag-gate contract for old checkpoints unless
            carefully default-off. The curriculum + label-smoothing verticals are
            the primary training improvements; aux head omitted for cleanliness.

Runs as a detached background job; results written to disk, NOT stdout return.
Output files:
  data/train_corpus.txt                — tokenizer training corpus (shared)
  data/tokenizer_r3_250m_sp.json      — BPE tokenizer (vocab_size=4000)
  data/checkpoints/best_r3_250m_sp.pt — best checkpoint by val loss
  data/r3_250m_sp_results.json        — full metrics + eval dict
  data/r3_250m_sp_DONE.txt            — one-line done marker

Usage:
  .venv/bin/python3 scripts/train_r3_250m_smallpass.py 2>&1 | tee logs/train_r3_250m_smallpass.log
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
TOK_PATH     = os.path.join(REPO_ROOT, "data", "tokenizer_r3_250m_sp.json")
CKPT_DIR     = os.path.join(REPO_ROOT, "data", "checkpoints")
BEST_CKPT    = os.path.join(CKPT_DIR, "best_r3_250m_sp.pt")
RESULTS_PATH = os.path.join(REPO_ROOT, "data", "r3_250m_sp_results.json")
DONE_PATH    = os.path.join(REPO_ROOT, "data", "r3_250m_sp_DONE.txt")

# ---------------------------------------------------------------------------
# Hyperparams
# ---------------------------------------------------------------------------

VOCAB_SIZE   = 4000
BATCH_SIZE   = 8         # 250M on MPS — keep memory safe
ACCUM_STEPS  = 6         # effective batch = 8 × 6 = 48
LR           = 2e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP    = 1.0
EPOCHS       = 8         # short directional pass
MAX_SEQ_LEN  = 224       # p99 token length = 155 → 224 safe; was 256
WARMUP_FRAC  = 0.05      # ~5% warmup
LABEL_SMOOTH = 0.1       # label smoothing over SQL-span tokens only

# Adafactor: default True for 250M (saves memory vs AdamW).
# Set USE_ADAFACTOR=False to use AdamW instead.
USE_ADAFACTOR = True

# torch.compile: off by default (MPS support limited in current PyTorch).
USE_COMPILE = False

# ~250M param config (use_swiglu=True, use_rmsnorm=True)
# d=1280, n_layer=12, n_head=16 → SwiGLU h=3456 → ~243M params
N_LAYER = 12
N_HEAD  = 16
D_MODEL = 1280
D_FF    = 5120           # 4 * D_MODEL — used only if use_swiglu=False (unused here)
DROPOUT = 0.15

SEED = 0

# Curriculum: sort easy→hard for first CURRICULUM_FRAC fraction of epochs
CURRICULUM_FRAC = 0.30   # first ~30% of epochs use sorted order

# Bucket rank for curriculum sorting (lower = easier)
BUCKET_RANK = {"L1": 0, "L2": 1, "L3": 2, "L4": 3, "L5": 4}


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
        use_rmsnorm=True,
        use_swiglu=True,
        gradient_checkpointing=True,   # reduces activation memory; no param change
        residual_scale_init=True,      # GPT-2 style 1/sqrt(2*n_layer) at init
    )
    model    = GPT(cfg).to(device)
    n_params = model.num_params()
    print(f"    num_params: {n_params:,}  (~{n_params/1e6:.1f}M)", flush=True)
    assert 240_000_000 <= n_params <= 260_000_000, (
        f"PARAM COUNT OUT OF RANGE: {n_params:,} — expected 240-260M"
    )

    if USE_COMPILE:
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


def make_curriculum_loader(dataset: CurriculumSQLDataset, pad_id: int) -> DataLoader:
    """DataLoader in sorted (curriculum) order — no shuffle."""
    sorted_idx = dataset.sorted_indices()
    sampler    = SortedSubsetSampler(sorted_idx)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        collate_fn=lambda b: collate_fn(b, pad_id),
        drop_last=False,
    )


def make_shuffle_loader(dataset: CurriculumSQLDataset, pad_id: int) -> DataLoader:
    """Standard shuffled DataLoader for normal training phase."""
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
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

def train(model: GPT, tokenizer, device: torch.device) -> dict:
    print("[4/5] Training ...", flush=True)
    print(f"    batch_size={BATCH_SIZE}, accum_steps={ACCUM_STEPS}, "
          f"effective_batch={BATCH_SIZE * ACCUM_STEPS}", flush=True)

    # Mixed-precision setup
    # MPS → float16; CPU → bfloat16 (float16 not supported on CPU autocast)
    amp_dtype = torch.float16 if device.type == "mps" else torch.bfloat16
    amp_enabled = True
    print(f"    Mixed precision: device_type={device.type}, dtype={amp_dtype}", flush=True)

    train_dataset = CurriculumSQLDataset(TRAIN_JSONL, tokenizer, max_seq_len=MAX_SEQ_LEN)
    pad_id        = tokenizer.pad_id

    val_loader = DataLoader(
        SQLDataset(VAL_JSONL, tokenizer, max_seq_len=MAX_SEQ_LEN),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_id),
        drop_last=False,
    )

    curriculum_epochs = max(1, round(CURRICULUM_FRAC * EPOCHS))
    print(f"    Curriculum epochs: 1–{curriculum_epochs} (sorted easy→hard), "
          f"normal epochs: {curriculum_epochs+1}–{EPOCHS}", flush=True)
    print(f"    Train: {len(train_dataset)} examples, "
          f"Val: {len(val_loader.dataset)} examples", flush=True)

    # Estimate opt steps using shuffle loader length (same dataset, same drop_last)
    sample_loader        = make_shuffle_loader(train_dataset, pad_id)
    steps_per_epoch      = max(len(sample_loader), 1)
    opt_steps_per_epoch  = max(steps_per_epoch // ACCUM_STEPS, 1)
    max_opt_steps        = EPOCHS * opt_steps_per_epoch
    warmup_steps         = max(1, int(WARMUP_FRAC * max_opt_steps))
    print(f"    {EPOCHS} epochs × {steps_per_epoch} batches "
          f"= {max_opt_steps} optimizer steps, warmup={warmup_steps}", flush=True)

    # Optimizer: Adafactor (saves ~60% memory vs AdamW for 250M params) or AdamW.
    # Adafactor with explicit LR uses momentum-free updates — compatible with cosine schedule.
    # AdamW path: set USE_ADAFACTOR=False.
    if USE_ADAFACTOR:
        from torch.optim import Adafactor
        optimizer = Adafactor(
            model.parameters(),
            lr=LR,
            beta2_decay=-0.8,
            eps=(None, 1e-3),
            weight_decay=WEIGHT_DECAY,
        )
        print("    Optimizer: Adafactor (USE_ADAFACTOR=True)", flush=True)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            betas=(0.9, 0.95),
        )
        print("    Optimizer: AdamW (USE_ADAFACTOR=False)", flush=True)

    best_val_loss   = float("inf")
    best_epoch      = -1
    best_train_loss = float("nan")
    opt_step        = 0
    current_lr      = LR

    model.train()

    for epoch in range(1, EPOCHS + 1):
        # Choose curriculum vs. shuffle loader
        if epoch <= curriculum_epochs:
            train_loader = make_curriculum_loader(train_dataset, pad_id)
            phase_label  = "curriculum"
        else:
            train_loader = make_shuffle_loader(train_dataset, pad_id)
            phase_label  = "shuffle"

        epoch_loss_sum = 0.0
        epoch_steps    = 0

        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_loader):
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
                        label_smoothing=LABEL_SMOOTH,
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
                        label_smoothing=LABEL_SMOOTH,
                    )
                else:
                    raise

            scaled_loss = loss / ACCUM_STEPS
            scaled_loss.backward()

            epoch_loss_sum += loss.item()
            epoch_steps    += 1

            is_last_batch = (batch_idx == len(train_loader) - 1)
            if (batch_idx + 1) % ACCUM_STEPS == 0 or is_last_batch:
                current_lr = get_lr(opt_step, max_opt_steps, warmup_steps, LR)
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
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

        train_loss = epoch_loss_sum / max(epoch_steps, 1)
        val_loss   = evaluate_loss(model, val_loader, device)

        print(
            f"    Epoch {epoch:3d}/{EPOCHS} [{phase_label}]  "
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
