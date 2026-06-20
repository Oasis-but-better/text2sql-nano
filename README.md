# Text-to-SQL Nano-Model

> Training a small language model **from scratch** to turn plain English into runnable SQL — on one fixed database, evaluated by actually executing the queries. A build log, a research note, and a cautionary tale about trusting your own metrics.

*Status: complete. Final model: 147M (146.8M measured). Last updated 2026-06-19.*

---

## TL;DR

- **What:** a decoder-only (GPT-style) transformer, **built from scratch** (no pretraining), that maps a natural-language question to a SQL query over the [Chinook](https://github.com/lerocha/chinook-database) music-store database.
- **Why a fixed schema:** a 12–150M-parameter model can't learn all of SQL across unknown databases. Pin it to *one* schema and the model can memorize the tables/columns/keys in its weights, making the task tractable for a tiny model.
- **How it's judged:** **execution accuracy** — run the predicted SQL against the real SQLite DB and compare result rows to the gold query's rows. No vibes, no LLM-as-judge.
- **Headline result:** **68.7% superset / 60.2% strict** execution accuracy on a leakage-safe frozen benchmark (201 held-out examples), with **100% syntactic validity** via exec-guided decoding, at **~147M params on 47k examples**.
- **The story:** an early "59%" turned out to be **66% test-set leakage**. Catching and fixing that — and rebuilding an honest benchmark — is the backbone of the project.

---

## 1. The concept

**Input:** `Show me the top 5 customers who spent the most.`
**Output:** `SELECT c.FirstName, c.LastName, SUM(i.Total) AS spent FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId ORDER BY spent DESC LIMIT 5`

Text-to-SQL is a heavily-funded enterprise-AI problem and a clean teaching project because it is **objectively gradable**: a query either returns the right rows or it doesn't. That makes it a great target for a from-scratch model where you want to *prove* capability, not estimate it.

### The fixed-schema bet

The model **never sees the schema in its prompt**. It must memorize the entire structure of Chinook — every table, column, foreign key — in its weights during training. This is the core trade: we give up generality (it only knows one database) to make the problem small enough for a nano model to nearly master.

---

## 2. The database — Chinook

Chinook is a sample **digital music store**, the de-facto benchmark schema for text-to-SQL. 11 tables, ~15k rows.

| Group | Tables | Relationships |
|---|---|---|
| Catalog | `Artist`, `Album`, `Track`, `Genre`, `MediaType` | Artist → Album → Track; each Track has a Genre + MediaType |
| Sales | `Customer`, `Invoice`, `InvoiceLine` | Customer → Invoice → InvoiceLine → Track; **line revenue = `UnitPrice × Quantity`** |
| People | `Employee` | Employees support Customers; report to other Employees (`ReportsTo` self-join) |
| Playlists | `Playlist`, `PlaylistTrack` | many-to-many Playlist ↔ Track |

This supports a real range of analytics: revenue by genre, customer lifetime value, sales by country/employee, monthly trends, manager hierarchies — enough to make L1→L5 difficulty meaningful while staying learnable.

---

## 3. Architecture

A decoder-only transformer. Question and SQL form a single token sequence; the model is trained to continue it.

```
ids:  <BOS> question … <SEP> sql … <EOS>
       └──── prompt ────┘ └── what the model must produce ──┘
```

**Forward pass:** Token Embedding → N × [ Norm → Multi-Head Causal Self-Attention (RoPE on Q/K) → +residual → Norm → MLP → +residual ] → Final Norm → tied LM head → softmax.

**Key design choices:**
- **RoPE** rotary positions (relative, generalizes across lengths, ~free).
- **Pre-norm + residual** blocks for stable from-scratch training.
- **Weight tying** (embedding = output head) — fewer params, better small-model generalization.
- **Loss masked to the SQL span** — the model is scored only on producing SQL, not on modeling the English question.
- **Custom byte-level BPE** (~3–4k vocab) trained on the project corpus; lossless round-trip on SQL punctuation and quoted literals (verified 48/48).
- **SwiGLU + RMSNorm (final 145M)** — the 12M–75M models used GELU + LayerNorm. The final model upgrades to SwiGLU (gated MLP, better expressivity per parameter) and RMSNorm (lighter, equally stable from scratch).

### The size ladder

| Model | Params | Layers | d_model | Heads | d_ff / notes |
|---|--:|--:|--:|--:|--:|
| nano-12M | 12.41M | 6 | 384 | 6 | 1590 |
| 30M | 27.23M | 8 | 512 | 8 | 2048 |
| 75M | 73.88M | 10 | 768 | 12 | 3072 |
| 150M (data-limited) | 155M | 12 | 1024 | 16 | 4096 · GELU+LayerNorm |
| **147M (FINAL)** | **146.76M** | **14** | **928** | **16** | **≈2432 · SwiGLU+RMSNorm** |

All: context length 256 (147M: 224), RoPE, tied embeddings, dropout 0.15, trained on Apple-Silicon MPS (12M–75M) or T4/L4 with mixed precision (147M).

### Final 150M recipe

- **AdamW** optimizer (lr=3e-4, betas=(0.9, 0.95)).
- **Plain cross-entropy, no label smoothing** (label_smooth=0.0).
- **No curriculum** — full shuffle; dataset already balanced across L1–L5.
- **Cosine LR with 1e-5 floor** — schedule never decays to zero.
- **Full-GPU batch=32, no gradient checkpointing** — T4 has headroom; skipping activation recompute gives ~30% wall-clock speedup.

---

## 4. The data pipeline

Training data is **synthetic and execution-checked by construction**:

1. **Generate** — AI sub-agents (Claude Sonnet, for diversity) produce `(question, SQL)` pairs by curriculum bucket, given the exact schema and quality rules.
2. **Execution-check** — every SQL is run against `chinook.sqlite` with a per-query timeout; errors and timeouts are dropped (final error rate ≈ 0.2%).
3. **Quality filter** — no `SELECT *`, well-formed questions (≥5 words), minimal column lists matching the question.
4. **Empty-result drop** — pairs where the gold SQL returns zero rows are excluded (a silent accuracy sink).
5. **Dedup** — by normalized question.
6. **Structural holdout** — the frozen test set's query *templates* (values masked) are excluded from train/val, so the test measures generalization, not memorization.

**Curriculum buckets:**
| | Bucket | Example |
|---|---|---|
| L1 | single-table SELECT/WHERE | "tracks priced above 0.99" |
| L2 | aggregate + GROUP BY | "tracks per genre" |
| L3 | single JOIN | "album titles with artist names" |
| L4 | multi-JOIN + GROUP BY | "revenue per genre" |
| L5 | subquery / HAVING / self-join | "customers who spent above average" |

Final clean dataset: **~47k train**, balanced toward the hard buckets (L4/L5).

---

## 5. Evaluation — and the lie I caught

This is the most important section.

### Five honest lenses

Execution accuracy compares the predicted result set to the gold result set. Synthetic gold is sometimes ambiguous about *which columns* to return, so we report five nested metrics:

- **Strict** — exact match (column-permutation tolerant, multiset/bag semantics, float-tolerant, NULL-aware, `ORDER BY`-aware). **Headline metric.**
- **Superset (primary)** — credits answers that contain all the gold columns by value, plus extras; does **not** credit missing a requested column.
- **ID-tolerant superset** — additionally tolerates spurious surrogate ID columns in the gold (a known gold-generation artifact).
- **Order-tolerant superset** — additionally tolerates `ORDER BY` tie-breaking differences when there is no `LIMIT` clause (46 of 201 gold queries; a gold-generation artifact, not a model failure).
- **Lenient** — upper bound; forgives any column-count difference.

By construction `strict ≤ superset ≤ id-tolerant ≤ order-tolerant ≤ lenient`. **Strict is the headline; superset is the primary comparator.**

### The 66% leakage

An early configuration scored **59%** and looked like a triumph. A review prompted a single question: *is that number honest?*

The benchmark (`test_v2`) had been built from the full pool of generated pairs — **including pairs the model had already trained on**. An overlap audit found **133 of 201 test rows (66%) appeared verbatim in training data**. The per-bucket leak rate tracked the inflated accuracy almost one-to-one (L3 was 100% leaked → "85%" accuracy). The model wasn't generalizing; it was reciting.

**The fix:** freeze a benchmark whose query templates are *excluded from every model's training set*, and never reuse it. Honest accuracy dropped to ~30% — a worse number, but a true one. Every result below is on the leakage-safe frozen benchmark.

> **Lesson:** an unaudited metric is not a result. The most valuable engineering on this project was deleting a good-looking number.

---

## 6. Results (leakage-safe `test_v2`, 201 held-out examples)

| Model × data | val loss | strict | **superset** | id-tol | order-tol | lenient | syntactic |
|---|--:|--:|--:|--:|--:|--:|--:|
| 30M × 11k | 0.245 | 43.8% | **52.2%** | — | — | 55.2% | — |
| 75M × 27k | 0.165 | 54.2% | **64.2%** | 66.7% | 68.7% | 68.7% | — |
| 150M × 27k (data-limited) | — | — | **59.2%** | — | — | — | — |
| **145M × 47k (FINAL)** | — | **60.2%** | **68.7%** | **71.1%** | **71.6%** | **73.1%** | **100%** |

**145M per-bucket (superset):** L1=82.5% · L2=57.5% · L3=80.0% · L4=57.5% (72.5% order-tolerant) · L5=65.0%.

**75M per-bucket (superset):** L1=75% · L2=65% · L3=70% · L4=52% · L5=60%.

**Reading it:**
- Scaling the model **2.5×** (30M→75M) with matched data (**2.45×**) lifted superset accuracy **+12 points** — capacity-bound, not plateaued.
- **150M × 27k regressed to 59.2%**: same data, bigger model. A bigger model starved on the same 27k dataset. Data was the bottleneck.
- **145M × 47k broke through**: richer data (47k, with empty-result pairs dropped, sonnet-diverse generation), better architecture (SwiGLU+RMSNorm, deeper-wider shape), and a clean recipe (AdamW, no label smoothing, cosine LR with floor) → **+9.5 pp superset over 75M, +6 pp strict**.
- Weakest bucket: **L2 aggregate and L4 multi-JOIN** at 57.5% superset (genuine hard cases requiring multi-step reasoning or correct GROUP BY construction).
- **100% syntactic validity** via exec-guided beam search (k=5) — every predicted query executes without error.

---

## 7. Engineering notes & lessons

- **Build the eval harness first, debug it on hand-verified examples.** A broken metric still prints tidy per-bucket tables.
- **Hold out by structure, not by row.** Random splits leak templates; the model memorizes and the score lies.
- **Execution-check generated data at creation time** with a per-query timeout — the dataset is clean by construction, not by hope.
- **Empty-result pairs are a silent accuracy sink.** Drop them at generation time.
- **Watch the train/val gap.** A 150M model regressed on a 27k set; the same scale thrived once data grew to 47k. Capacity and data must scale together.
- **Report a band, not a point.** Strict/superset/id-tolerant/order-tolerant/lenient makes the metric's assumptions explicit instead of hidden.
- **High syntactic validity with low execution accuracy** has exactly two causes: tokenizer mismatch or undertraining. Teacher-forcing tells them apart within minutes.

---

## 8. Run it

```bash
cd text2sql-nano
# interactive REPL — streams SQL token-by-token, then executes it
.venv/bin/python3 scripts/chat.py --checkpoint data/checkpoints/best_r3_145m.pt
```
Ask Chinook-domain questions in plain English:
- "List all genre names"
- "Top 5 customers by total amount spent"
- "Find tracks whose composer contains Bach"
- "How many tracks are in each genre?"

It only knows this one music database — that's the whole point.

### Repo layout
```
src/                  schema · tokenizer · model · dataset · train · generate · evaluate
scripts/              active pipeline (see below)
scripts/legacy/       historical size-ladder training scripts (archive — paths may need adjustment)
scripts/diagnostics/  one-off diagnostic utilities (not part of main pipeline)
data/                 chinook.sqlite · raw_pairs/ · dataset/ (train/val/test_v2) · checkpoints/
docs/                 design spec · external-data-gen directive
docs/handoffs/        internal session handoff logs
```

### Quickstart (active pipeline scripts)
| Script | Purpose |
|---|---|
| `scripts/download_chinook.py` | Download Chinook SQLite DB |
| `scripts/validate_data.py` | Validate and inspect dataset splits |
| `scripts/train_r3_145m.py` | Train the final benchmark model |
| `scripts/eval_decode.py` | Run evaluation on `test_v2` benchmark |
| `scripts/chat.py` | Interactive REPL — ask questions, get SQL |

---

## Models — the nanoSQL family

The trained checkpoints are published on Hugging Face as the **nanoSQL** model family. All four variants are real, loadable, and paired with a vocab-4000 BPE tokenizer.

| Variant | Measured params | Superset accuracy | HF link |
|---|--:|--:|---|
| nanoSQL-12M | 12.41M | ~32% (est.; strict 27.9%) | `<HF-LINK>` |
| nanoSQL-30M | 27.23M | 52.2% | `<HF-LINK>` |
| nanoSQL-75M | 73.88M | 64.2% | `<HF-LINK>` |
| **nanoSQL-145M** | **146.76M** | **68.7%** (flagship) | `<HF-LINK>` |

Flagship is **nanoSQL-145M**: 14 layers, d_model=928, SwiGLU+RMSNorm, RoPE, vocab-4000 BPE, ctx 224, 60.2% strict / 68.7% superset / 100% syntactic validity.

**Live demo:** `<SPACES-LINK>`

---

## 9. Honest limitations

- **One schema.** This model knows Chinook and nothing else — by design.
- **Novel-template generalization is hard.** We test on query shapes never seen in training; in-distribution (typical) usage performs better than the headline.
- **Synthetic gold has conventions.** Ambiguity about which columns to return is why we report superset, not just strict.
- **Tiny by LLM standards.** 12–146M params, trained for hours on a laptop GPU or cloud T4 — the interesting question is *how far* that gets on a bounded task, not whether it beats a frontier model.
