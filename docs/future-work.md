# Future Work — Considered Approaches

The final model is the **146M** (68.7% superset / 60.2% strict on the frozen, leakage-safe benchmark). Before concluding, we investigated whether a **smaller, "denser" model** — more intelligence/reasoning per parameter — could match or beat it: specifically, could a ~75M model trained on the 146M's ~47k dataset reach 68.7% via architectural density (weight sharing, recurrence, chain-of-thought, etc.)?

We did **not** run this experiment. This document records what we considered and why we concluded at the 146M — the short version: **for this task the accuracy gap is data-bound, not parameter-bound**, a conclusion supported by both our own experiments (a 150M *regressed* on limited data; the 75M→146M gain came mostly from more data + a better recipe) and the literature below.

## Applicability verdict — for THIS task

The task is unusually narrow: a single fixed schema, schema memorized in weights, short (~13-token) deterministic SQL outputs, trained from scratch on a T4. That shape determines which "density" techniques are worth anything here.

| Technique | Applicable here? | Why |
|---|---|---|
| **Knowledge distillation** (146M→75M, reverse-KL) | **Yes — best bet** | Directly compresses the teacher; reverse-KL suits autoregressive generation. Expected ~65–67% (recovers most, not all, of the teacher). |
| Looped / recurrent (weight-shared depth) | Maybe | Adds "reasoning depth" cheaply, but fixed-schema SQL is pattern-regular (memorization-dominant, not reasoning-dominant), so the benefit may not materialize. Training is finicky. |
| More layers / depth | No | At fixed params, *wider ≥ deeper* for these algorithmic tasks. |
| Chain-of-thought / scratchpad | No | CoT helps multi-schema, complex-join SQL; for short single-schema outputs it adds tokens without the reasoning the task needs. |
| Mixture-of-Experts | No | No benefit sub-100M; router overhead without payoff. |
| Adaptive computation (ACT / PonderNet) | No | Unstable; 1–6 point accuracy loss; not justified for 13-token outputs. |

So the intuitive levers — chain-of-thought and "more layers" — are dead ends for this use case. **Distillation is the one real lever.**

## Ranked approaches (if revisited)

1. **Knowledge distillation, 146M → 75M, reverse-KL** — highest confidence, ~65–67% expected. A genuine *intelligence-per-param / efficiency* result (half the params, ~95% of the accuracy) — but it does **not** raise the headline number.
2. **Looped / recurrent ~75M** — research-y; uncertain payoff for pattern-regular SQL; training-stability risk.
3. **Wider-shallower 75M + recipe tuning** — the "boring" lever; ~66–67%; low effort.

## Honest verdict

A "dense" 75M matching the 146M is *plausible* (~65–67% via distillation) but unlikely to **beat** it or reach 80%. The decisive point: if the task is **data-ceiling-bound** — and our evidence says it is (47k examples on one fixed schema appears near-saturated) — then **no architecture trick closes the residual gap; that is a data problem, not a parameter problem.** The next real lever toward 80% is *more and better training data*, not a denser model. Hence we conclude at the 146M.

## References

- Depth-Width Tradeoffs in Algorithmic Reasoning of Graph Tasks with Transformers (2025) — https://arxiv.org/abs/2503.01805
- What Makes Looped Transformers Perform Better Than Non-Recursive Ones (2025) — https://arxiv.org/abs/2510.10089
- LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning (2025) — https://arxiv.org/abs/2602.11451
- Learning from Imperfect Data: Efficient KD of Autoregressive LMs for Text-to-SQL (EMNLP 2024) — https://arxiv.org/abs/2410.11371
- Text2SQL: Pure Fine-Tuning and Pure Knowledge Distillation (NAACL 2025) — https://aclanthology.org/2025.naacl-industry.5/
- PonderNet: Learning to Ponder (2021) — https://arxiv.org/abs/2107.05407
- Cheaper, Better, Faster, Stronger: Robust Text-to-SQL without Chain-of-Thought (2025) — https://arxiv.org/abs/2505.14174
