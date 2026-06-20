# Colab GPU Training Runbook

Train the 145M Text-to-SQL model (SwiGLU + RMSNorm) on a free Google Colab T4 GPU.

## a) Prepare Drive

1. Open Google Drive → create folder `MyDrive/llm-training-data/`
2. Upload these 4 files into it (**train.jsonl and val.jsonl must be the NEW cleaned+scaled versions**):
   - `train.jsonl` — cleaned + difficulty-scaled version
   - `val.jsonl` — cleaned + difficulty-scaled version
   - `test_v2.jsonl`
   - `chinook.sqlite`

## b) Open notebook in Colab

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. File → Open notebook → GitHub → paste `https://github.com/Oasis-but-better/llm-training` → open `notebooks/train_colab.ipynb`
3. Runtime → Change runtime type → Hardware accelerator: **GPU (T4)**

## c) Run cells top to bottom

| Cell | Action |
|------|--------|
| 1 | `git clone` + `git pull` — fetches latest code |
| 2 | `pip install` tokenizers, numpy, tqdm (torch already on Colab) |
| 3 | `nvidia-smi` — confirm T4 is active |
| 4 | Mount Google Drive |
| 5 | Copy dataset files + symlink `data/checkpoints` → `MyDrive/llm-training-ckpts/` |
| 6 | Run training (`scripts/train_r3_145m.py`) — tees log to Drive |

## d) Checkpoints persist to Drive

`data/checkpoints/` is symlinked to `MyDrive/llm-training-ckpts/`. Two checkpoint files are written:

| File | When written | Purpose |
|------|--------------|---------|
| `best_r3_145m.pt` | Every val improvement | Inference/eval checkpoint (unchanged schema) |
| `last_r3_145m.pt` | Every epoch + every 500 optimizer steps | Full training state for resume |

`last_r3_145m.pt` is written atomically (`.tmp` then `os.replace`) so a kill mid-write cannot corrupt it. A session kill loses at most 500 optimizer steps.

## e) Segmented-sprint workflow (Colab idle-disconnect)

Free Colab sessions disconnect after ~90 minutes idle. The sprint workflow:

1. **Sprint 1** — run cell 6 (train cell). Session disconnects or you close it.
2. **Sprint 2+** — reconnect, re-run cells 4+5 (Drive mount + symlink), then re-run cell 6.
   - Script auto-detects `last_r3_145m.pt` on Drive and prints:
     ```
     RESUMING from epoch {E}, step {S}, best_val {V}
     ```
   - Training continues from exactly where it stopped.

Re-running the train cell is all that is needed. No flags required.

### Force a fresh start

To ignore `last_r3_145m.pt` and train from scratch:

```python
!cd /content/llm-training && python scripts/train_r3_145m.py --fresh 2>&1 | tee ...
```

### Resume from explicit checkpoint

```python
!cd /content/llm-training && python scripts/train_r3_145m.py \
  --resume data/checkpoints/last_r3_145m.pt 2>&1 | tee ...
```

`--resume` and `--fresh` are mutually exclusive.

### Already-completed run

If all epochs are done (checkpoint epoch == EPOCHS), re-running the train cell skips the
training loop entirely and proceeds to evaluation. This is safe and expected.

### Mid-epoch resume caveat

Resume is mid-epoch accurate. The per-epoch DataLoader shuffle uses a stored seed
(option A: per-epoch `torch.Generator`). On resume, the same seed rebuilds the identical
batch order and already-seen batches are skipped. The epoch loss average for the resumed
epoch covers only the remaining batches (cosmetic difference, not a training error).
Curriculum epochs (sorted order, no shuffle) always resume cleanly at batch boundary.

## f) Picking up code changes

After a `git push` from your Mac:

```
# In Colab cell or new cell:
!cd /content/llm-training && git pull
```

Then re-run the training cell. No need to re-clone or re-copy data.

## g) Download checkpoint + tokenizer to Mac for eval

After training completes:

1. Find `best_r3_145m.pt` in `MyDrive/llm-training-ckpts/`
2. **Also download `tokenizer_r3_145m.json` from `MyDrive/llm-training-ckpts/`** — the tokenizer now auto-persists to Drive in two ways:
   - **Script** (`train_r3_145m.py`): copies it to `data/checkpoints/` (the Drive symlink) immediately after building it, before training begins.
   - **Notebook** (cell 7, `cell-persist-tok`): runs `cp` after the training cell completes as a safety-net.

   Download `tokenizer_r3_145m.json` from `MyDrive/llm-training-ckpts/` to `data/tokenizer_r3_145m.json` on your Mac.

   > **WARNING:** Eval requires BOTH `best_r3_145m.pt` AND `tokenizer_r3_145m.json` from the same run. A mismatched tokenizer silently fails. Both now land in `MyDrive/llm-training-ckpts/` automatically.

3. Download `best_r3_145m.pt` to local `data/checkpoints/best_r3_145m.pt`
4. Run eval/REPL on Mac (MPS path unchanged):
   ```
   .venv/bin/python3 src/generate.py \
     --checkpoint data/checkpoints/best_r3_145m.pt \
     --question "List all albums by AC/DC."
   ```

Note: `best_r3_145m.pt` uses the original minimal schema (model weights + config + tokenizer path)
and is portable across devices (CUDA-saved → MPS/CPU via `map_location`). `last_r3_145m.pt` is
the full-state resume file (format version 2) and is also device-portable.
