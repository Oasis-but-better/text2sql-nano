# Text-to-SQL Nano-Model — Design Spec

**Date:** 2026-06-17
**Status:** Approved
**Owner:** Hiten Kataria

## Concept

Build and train a ~15M-parameter decoder-only Transformer **from scratch** whose sole job is database analyst: plain-English question in, valid SQLite SQL out, executed against a fixed schema.

- **Input:** `Show me the top 5 customers who spent the most.`
- **Output:** `SELECT c.FirstName, c.LastName, SUM(i.Total) AS spent FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId ORDER BY spent DESC LIMIT 5;`

Resume value: high industry relevance (text-to-SQL), **objective evaluation** (execution accuracy, no hallucination guessing), demonstrates semantic→formal-language mapping.

## Core Constraint — Fixed Schema

Train on ONE fixed schema: **Chinook** (digital music store, MIT license, prebuilt SQLite at github.com/lerocha/chinook-database). The model memorizes exact table/column names + FK relationships, collapsing the learning task enough for a tiny model to hit near-perfect execution accuracy.

Tables (11): Artist, Album, Track, Genre, MediaType, Playlist, PlaylistTrack, Invoice, InvoiceLine, Customer, Employee. ~6 carry analytical weight; rest are lookup/junction. If eval shows the model choking on the rarest tables, prune to a core subset and regenerate data.

## Architecture (Approach A — decoder-only)

- Decoder-only GPT-style stack, ~15M params. Target: ~6 layers, 6 heads, `d_model=384`, `d_ff=1536`, context length 256.
- Training sequence: `<BOS> <question tokens> <SEP> <sql tokens> <EOS>`.
- **Loss masked to the SQL span only** — model learns to *generate* SQL, not to model the question distribution.
- Positional encoding: **RoPE** (rotary). Learned absolute embeddings as fallback.
- Approach B (encoder-decoder seq2seq) is explicitly deferred to a future second project.

## Tokenizer

Custom **byte-level BPE**, vocab ~2–4k, trained on the project corpus (questions + SQL). Efficiently handles SQL punctuation (`(`, `)`, `,`, `.`, operators) and schema identifiers. Special tokens: `<BOS>`, `<SEP>`, `<EOS>`, `<PAD>`.

## Data Pipeline — subagent-generated, execution-checked

Generation runs via Claude Code **subagents** (haiku/sonnet) dispatched in-session (zero external API cost). Each agent receives the exact Chinook DDL + a difficulty bucket + diversity rules, and **writes its pairs directly to `data/raw_pairs/batch_<id>.jsonl`**, returning only a count (keeps orchestrator context lean).

**Curriculum buckets:**
- L1 — single-table `SELECT ... WHERE`
- L2 — aggregates, `ORDER BY`, `LIMIT`
- L3 — single `JOIN`
- L4 — multi-table `JOIN` + `GROUP BY`
- L5 — `HAVING`, subqueries, date filters, self-join (Employee.ReportsTo)

**Validation gate (`scripts/validate_data.py`):** every generated SQL is executed against `chinook.sqlite`; rows returning errors are dropped. Near-duplicate questions deduped (normalized text). Result: dataset clean by construction.

**Splits:** held-out test set (500 questions) generated in separate batches, never in train. Train/val from the remaining validated pool.

**Volume:** start ~5k validated pairs for fast iteration; scale toward 20k only if eval demands (per-bucket failure drives the next generation round). Buckets balanced.

## Training

PyTorch on Apple Silicon **MPS** backend. Cross-entropy loss, AdamW, cosine LR schedule with warmup, gradient clipping. Length-bucketed batches with padding masked out of loss. Checkpoint best validation loss. Target: a few hours.

Track train/val loss + periodic execution-accuracy on a small val sample.

## Evaluation Harness (centerpiece) — `src/evaluate.py`

500 held-out questions → model generates SQL (greedy/beam) → execute vs `chinook.sqlite`.

**Metrics:**
- **Execution accuracy** — result-set match vs gold SQL's result.
- **Syntactic-valid rate** — fraction that parse + execute without error.
- **Per-bucket breakdown** — pinpoints weak query classes → feeds next data-gen round.

### Comparison semantics (LOCKED — the metric is the project)

The "objective evaluation" pitch is only as good as the comparator. Decisions, explicit:
- **Bag vs set:** compare as multisets (bags) — duplicate rows matter unless gold uses `DISTINCT`. Do NOT silently dedupe.
- **Column order:** order-insensitive — compare the multiset of row *value-tuples* after sorting each row's columns? No — that loses tuple identity. Instead: align by comparing sorted lists of full rows; treat a row as a tuple of values in **select order**, but accept a model answer if its columns are a permutation that yields the same value-set per row. Default: require same set of columns by *value*, ignore column *labels/aliases*.
- **Aliases/labels:** compare values only, never column names.
- **Float tolerance:** numeric compare with `abs(a-b) <= 1e-6 * max(1, |a|,|b|)` (money SUM/AVG).
- **NULLs:** `NULL == NULL` for comparison purposes.
- **ORDER BY:** when gold has `ORDER BY`, comparison is order-sensitive (row sequence must match); otherwise order-insensitive.
- Crib conventions from **Spider test-suite execution accuracy** (Zhong et al.) rather than reinventing.

### Test-set gold integrity

Validation gate drops SQL that *errors* — it does NOT catch SQL that runs but answers the wrong question. For the **test set specifically**, gold must be verified-*correct*, not merely runnable: hand-verify a sample + second-model cross-check on the held-out 500.

### Honest holdout

Same model + prompts generate train and test → test is in-distribution. Hold out along a **structural axis** (whole question-templates / specific value-fillings), not a random row split, else "near-perfect" measures memorization. State plainly: metric measures **in-schema generalization**, not novel-schema transfer.

## Build Order (corrected per review — sequencing matters)

1. Scaffold repo + `CONTEXT.md`; download Chinook; `schema.py` (extract exact DDL).
2. **`evaluate.py` + result comparator FIRST** — debug against ~10 hand-authored, eye-verified `(question, SQL, expected rows)` triples. Lock comparison semantics here against known-correct data.
3. `tokenizer.py` — train BPE; **verify lossless round-trip on real Chinook queries** (newlines, spaces around `=`/`,`, quoted string literals) before any bulk generation.
4. `model.py`, `dataset.py`, `train.py`, `generate.py`.
5. THEN fan out data generation (structural-holdout test set first), validate, scale.

## Repo Structure

```
llm-training/
  CONTEXT.md                  # nav layer (routing matrix, file/model map)
  README.md
  requirements.txt
  data/
    chinook.sqlite
    raw_pairs/                # subagent batch output
    dataset/                  # train.jsonl, val.jsonl, test.jsonl
  src/
    schema.py                 # DDL extraction + schema string
    tokenizer.py              # train + load BPE
    model.py                  # decoder-only transformer + RoPE
    dataset.py                # load, mask, length-bucket, batch
    train.py                  # training loop
    generate.py               # inference / decoding
    evaluate.py               # execution-accuracy harness
  scripts/
    download_chinook.py       # fetch the SQLite file
    validate_data.py          # execute-check + dedup + split
  docs/
    specs/                    # this doc
  intents/
```

Each `src/` module = one purpose, independently unit-testable (tokenizer round-trip, schema extraction, dataset masking correctness, result-set comparison logic).

## Decisions Locked

- Approach A (decoder-only); B deferred.
- Schema = Chinook (full 11 tables; prune only if eval forces it).
- RoPE positional encoding.
- Byte-level BPE tokenizer.
- Start at ~5k validated pairs; scale to 20k on demand.
- Data generation via in-session subagents writing to disk.

## Success Criteria

- End-to-end pipeline runs: data → tokenizer → train → eval.
- Execution accuracy reported per-bucket on 500 held-out questions.
- Target: high execution accuracy on L1–L4; L5 best-effort, improved via targeted regeneration.
