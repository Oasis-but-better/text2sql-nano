# Legacy Training Scripts

Historical size-ladder drivers from the iterative build-up to the final 145M model.
These are **not part of the active pipeline** and are archived here for reference.

| Script | Model | Notes |
|---|---|---|
| `train_r3.py` | early r3 prototype | initial round-3 experiment |
| `train_r3_12m.py` | 12M | smallest nano model |
| `train_r3_75m.py` | 75M | first model with strong generalization |
| `train_r3_150m.py` | 150M | data-limited regression run |
| `train_r3_250m.py` | 250M | over-parameterized experiment |
| `train_r3_250m_smallpass.py` | 250M | small-pass variant |
| `train_real.py` | early prototype | pre-r3 experiment |
| `train_round2.py` | round-2 prototype | pre-r3 experiment |

**Active script:** `scripts/train_r3_145m.py` (parent directory) — use that for training.

Note: sys.path assumptions in these scripts may need adjustment if run standalone.
