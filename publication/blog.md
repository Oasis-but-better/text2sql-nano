# Teaching a 146M-Parameter Model to Write SQL — From Scratch

*A build log, a cautionary tale about trusting your own metrics, and an honest final result.*

---

## The Idea

The premise is deliberately constrained: train a decoder-only transformer, from scratch, to translate a plain-English question into a runnable SQLite query — but only for one fixed database. No pretraining. No foundation model. No schema in the prompt. The model has to memorize the entire schema structure in its weights.

That last sentence is the one trick that makes the problem tractable at small scale. A 12–146M-parameter model cannot learn all of SQL across arbitrary databases. But it can, in principle, memorize the exact tables, columns, and foreign keys of a single schema. So we pin the model to [Chinook](https://github.com/lerocha/chinook-database) — a sample digital music store, 11 tables, roughly 15,000 rows, the de-facto benchmark schema for text-to-SQL — and make that the whole task.

**Input:** `Show me the top 5 customers who spent the most.`  
**Output:** `SELECT c.FirstName, c.LastName, SUM(i.Total) AS spent FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId ORDER BY spent DESC LIMIT 5`

Evaluation is objective: run the predicted SQL against the real SQLite database, compare result rows to the gold query's rows. Right rows = correct. No vibes, no LLM-as-judge.

---

## The Architecture

The model is a vanilla decoder-only (GPT-style) transformer. Question and SQL form a single token sequence; the model is trained to continue it from the `<SEP>` marker onward.

```
<BOS> question … <SEP> sql … <EOS>
       └── prompt ──┘ └── model must produce this ──┘
```

The forward pass: Token Embedding → N × [RMSNorm → RoPE causal MHA → +residual → RMSNorm → SwiGLU MLP → +residual] → Final RMSNorm → tied LM head → softmax.

Key design choices in the final 146M model:

- **RoPE** rotary positional embeddings on Q, K — relative positions, generalizes across query lengths, near-zero extra parameters.
- **Pre-norm + residuals** — normalizes before each sub-layer, stable for from-scratch training.
- **Weight tying** — input embedding matrix = output projection; fewer parameters, better small-model generalization.
- **SwiGLU + RMSNorm** — the 12M–75M intermediate models used GELU + LayerNorm. The final model upgrades to SwiGLU (gated MLP, better expressivity per parameter) and RMSNorm (simpler, equally stable).
- **Custom byte-level BPE** (~4,000 vocab) trained on the project corpus — lossless round-trip on SQL punctuation and quoted literals, verified on 48 of 48 test cases.
- **Loss masked to the SQL span** — the model is scored only on generating SQL, not on modeling the English question.

The final configuration: n_layer=14, d_model=928, 16 heads (head_dim=58), SwiGLU d_ff≈2432, context length 224, 146.8M parameters.

I trained a progression of five models on the same task, growing depth and width together:

| Model | Params | Layers | d_model | Notes |
|---|---|---|---|---|
| nano-12M | 12.0M | 6 | 384 | prototype |
| 30M | 27.2M | 8 | 512 | |
| 75M | 73.9M | 10 | 768 | |
| 150M | 155M | 12 | 1024 | GELU+LayerNorm — data-limited, regressed |
| **146M (final)** | **146.8M** | **14** | **928** | **SwiGLU+RMSNorm** |

---

## The Data — and the Leakage Catch

This is the part that matters most.

Training data is synthetic and execution-checked by construction. Claude Sonnet sub-agents generate `(question, SQL)` pairs across five curriculum buckets (L1: single-table SELECT; L2: aggregates; L3: single JOIN; L4: multi-JOIN + GROUP BY; L5: subqueries / HAVING / self-joins). Every SQL runs against `chinook.sqlite` with a per-query timeout; errors and timeouts are dropped. The final error rate is approximately 0.2%. Empty-result pairs are excluded — they are a silent accuracy sink that inflates the appearance of a balanced dataset while contributing nothing learnable. After deduplication and quality filtering, the final training set holds approximately 47,000 clean, leakage-safe pairs.

That word — *leakage-safe* — is the one that cost the most engineering work.

### The 66% Leakage

An early run scored **59%** execution accuracy and felt like a milestone. A code review raised one question: *is that number honest?*

The answer was no. The benchmark had been constructed by pulling examples from the full pool of generated pairs — the same pool the model had trained on. An overlap audit found **133 of 201 test rows (66%) appeared verbatim in the training data**. The per-bucket leak rate tracked the inflated accuracy almost one-to-one: L3 was 100% leaked and showed "85%" accuracy; L5 was lightly leaked and showed modest accuracy. The model was not generalizing. It was reciting.

The fix was to build a frozen benchmark — `test_v2`, 201 held-out examples — whose query *templates* (values masked) are excluded from every model's training set, before the first training run that uses it. The honest accuracy reset to approximately **30%**. That is a worse number than 59%. It is also a true one.

> **The most valuable engineering on this project was deleting a good-looking number.**

Every result below is on `test_v2`.

---

## Metric Integrity

Execution accuracy compares the predicted result set to the gold result set. But synthetic gold has measurable defects, and silently picking one metric hides the measurement's assumptions. So I report five explicitly-labeled lenses, with strict as the headline:

- **Strict** — exact match (column-permutation tolerant, multiset/bag semantics, float-tolerant, NULL-aware, ORDER BY-aware). This is the headline.
- **Superset (primary)** — credits answers that contain all the gold columns by value, plus extras; does not credit missing a requested column.
- **ID-tolerant superset** — additionally tolerates spurious surrogate ID columns in the gold (a known gold-generation artifact).
- **Order-tolerant superset** — additionally tolerates ORDER BY tie-breaking differences when there is no LIMIT clause (46 of 201 gold queries have this artifact; it is a gold-generation failure, not a model failure).
- **Lenient** — upper bound; forgives any column-count difference.

By construction: strict ≤ superset ≤ id-tolerant ≤ order-tolerant ≤ lenient. Reporting only the highest would be dishonest. Reporting only the lowest would understate what the model actually gets right. The band makes the assumptions explicit.

---

## The Iteration Journey: 12M → 146M

**Prototype (12M, ~1,500 pairs):** ~32% superset on an early benchmark. Proof of concept — the architecture works, the tokenizer works, training is stable.

**30M × 11k:** 52.2% superset. First real scale step. JOINs became learnable once data grew.

**75M × 27k:** 64.2% superset, 54.2% strict. Scaling the model 2.5× with matched data (2.45× more pairs) lifted superset accuracy by 12 points. The model was capacity-bound, not plateaued.

**150M × 27k — the regression:** Superset dropped to 59.2%. Same data, 2× more parameters. A bigger model starved on the same 27,000 examples. This is the clearest lesson in the project: **data was the bottleneck, not model size.** Scaling compute without scaling data bought nothing.

**146M × 47k (final):** 68.7% superset / 60.2% strict / 100% syntactic validity. The fix was to scale data first: 47,000 clean pairs (empty-result pairs dropped, Sonnet-diverse generation, per-query-timeout-guarded validation), combined with the architectural upgrade (SwiGLU + RMSNorm, deeper-wider shape at n_layer=14 / d_model=928) and a clean training recipe (AdamW lr=3e-4, no label smoothing, cosine LR with 1e-5 floor, full-GPU batch=32 on a T4, no gradient checkpointing).

The 150M regression is instructive: more model weight without more high-quality data bought nothing. Feeding the same model size better data — and tuning the shape for depth over width — broke through.

---

## The Final Result

All numbers on `test_v2`, 201 leakage-safe held-out examples, exec-guided beam search (k=5):

| | strict | superset | id-tol | order-tol | lenient | syntactic |
|---|---|---|---|---|---|---|
| **146M × 47k** | **60.2%** | **68.7%** | **71.1%** | **71.6%** | **73.1%** | **100%** |

Per-bucket superset: L1=82.5%, L2=57.5%, L3=80.0%, L4=57.5% (72.5% order-tolerant), L5=65.0%.

100% syntactic validity via exec-guided decoding — every predicted query executes without error against the database.

The weakest buckets are L2 (aggregate + GROUP BY, 57.5%) and L4 (multi-JOIN + GROUP BY, 57.5%). Both require getting multi-step compositional reasoning right: the right GROUP BY column, the right join chain, the right aggregate expression. L1 (simple SELECT/WHERE) and L3 (single JOIN) sit at 82.5% and 80.0% respectively — strong evidence the model has genuinely memorized the schema structure.

---

## Honest Limitations

68.7% superset is not 80%. This model knows one database and nothing else — by design. Novel-template generalization is hard; in-distribution (typical Chinook questions) performs better than the headline number. The synthetic gold has conventions about which columns to return, which is why superset exists alongside strict, and why the 11.5-point gap between them is real.

The interesting question this project answers is not "can a tiny model beat a frontier model?" — obviously it cannot. The question is: *how far does 146M parameters, trained from scratch on 47k examples, get on a bounded task where the schema is fixed?* The answer is 68.7% superset on a frozen, leakage-safe benchmark, with 100% syntactic validity.

That number was earned the hard way: by catching a 66% data leak, rebuilding the benchmark from scratch, watching a 150M regression teach us that data beats model size, and reporting five metrics instead of one so the assumptions are visible.

---

*Final model: 146M params (n_layer=14, d_model=928, 16 heads, SwiGLU+RMSNorm, RoPE, tied embeddings, ctx=224, vocab=4,000 byte-level BPE). Trained on a T4 on 47k leakage-safe examples. Evaluated on a frozen 201-example benchmark. Code and weights in the repo.*
