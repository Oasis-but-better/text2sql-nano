"""
diag_l1.py — L1 bucket diagnostic: per-example superset/strict/lenient + failure classification.
Run: python3 scripts/diag_l1.py
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generate import load_model, make_predict_fn_exec_guided
from src.evaluate import (
    run_query, is_order_sensitive,
    compare_results, compare_results_superset, compare_results_lenient,
)

CHECKPOINT = "data/checkpoints/best_r3_75m.pt"
TEST_JSONL  = "data/dataset/test_v2.jsonl"
DB_PATH     = "data/chinook.sqlite"
K           = 5
TEMPERATURE = 0.7

# --- Load model ---
print("Loading model...", flush=True)
model, tokenizer = load_model(CHECKPOINT, device="mps")
predict_fn = make_predict_fn_exec_guided(model, tokenizer, db_path=DB_PATH, k=K, temperature=TEMPERATURE, max_new_tokens=160)
print("Model loaded.", flush=True)

# --- Load L1 examples ---
examples = []
with open(TEST_JSONL) as f:
    for line in f:
        obj = json.loads(line.strip())
        if obj.get("bucket") == "L1":
            gold_sql = obj.get("gold_sql") or obj.get("sql")
            examples.append({"question": obj["question"], "gold_sql": gold_sql, "bucket": "L1"})

print(f"L1 examples: {len(examples)}", flush=True)

# --- Per-example eval ---
records = []
for i, ex in enumerate(examples):
    q = ex["question"]
    gold_sql = ex["gold_sql"]
    pred_sql = predict_fn(q)

    gold_rows, gold_err = run_query(DB_PATH, gold_sql)
    pred_rows, pred_err = run_query(DB_PATH, pred_sql)

    n_gold_cols = len(gold_rows[0]) if gold_rows else 0
    n_pred_cols = len(pred_rows[0]) if pred_rows else 0

    order_sens = is_order_sensitive(gold_sql)

    if gold_err:
        strict = superset = lenient = False
        verdict_tag = "GOLD_ERROR"
    elif pred_err:
        strict = superset = lenient = False
        verdict_tag = "PRED_ERROR"
    else:
        strict   = compare_results(gold_rows, pred_rows, order_sens)
        superset = strict or compare_results_superset(gold_rows, pred_rows, order_sens)
        lenient  = superset or compare_results_lenient(gold_rows, pred_rows, order_sens)

        if superset:
            verdict_tag = "PASS"
        elif lenient:
            verdict_tag = "EVAL_ARTIFACT"  # col-count FN: lenient recovers but superset doesn't
        else:
            # Deeper classification
            verdict_tag = "UNKNOWN_FAIL"

    records.append({
        "question": q,
        "gold_sql": gold_sql,
        "pred_sql": pred_sql,
        "gold_rows": gold_rows,
        "pred_rows": pred_rows,
        "n_gold_cols": n_gold_cols,
        "n_pred_cols": n_pred_cols,
        "gold_err": gold_err,
        "pred_err": pred_err,
        "strict": strict,
        "superset": superset,
        "lenient": lenient,
        "verdict": verdict_tag,
    })
    print(f"  [{i+1:2d}/{len(examples)}] {verdict_tag:16s}  ncols gold={n_gold_cols} pred={n_pred_cols}  q={q[:60]}", flush=True)

# --- Second-pass: classify UNKNOWN_FAIL further ---
for r in records:
    if r["verdict"] != "UNKNOWN_FAIL":
        continue

    gold_sql = r["gold_sql"].upper()
    pred_sql_u = r["pred_sql"].upper()

    # Check if gold returns empty (exec_guided non-empty bias)
    if r["gold_rows"] is not None and len(r["gold_rows"]) == 0:
        r["verdict"] = "EMPTY_GOLD_BIAS"  # exec_guided forced non-empty when gold is empty
        continue

    # Column count mismatch — wrong columns projected
    if r["n_gold_cols"] != r["n_pred_cols"] and not r["lenient"]:
        r["verdict"] = "WRONG_COLUMN"
        continue

    # If same col count but still wrong — check literal vs structural
    # Look for LIKE/= patterns with explicit literals from the question
    import re
    # Check if pred is syntactically valid and has right shape but wrong literal/value
    if r["pred_err"] is None and r["n_gold_cols"] == r["n_pred_cols"]:
        # Extract LIKE/WHERE literals from both
        gold_lit = re.findall(r"'([^']+)'", r["gold_sql"])
        pred_lit = re.findall(r"'([^']+)'", r["pred_sql"])
        if gold_lit or pred_lit:
            if set(gold_lit) != set(pred_lit):
                r["verdict"] = "LITERAL_MISMATCH"
                continue
        r["verdict"] = "GENUINELY_WRONG"
    elif r["pred_err"] is not None:
        r["verdict"] = "PRED_ERROR"
    else:
        r["verdict"] = "GENUINELY_WRONG"

# --- Summary ---
from collections import Counter
counts = Counter(r["verdict"] for r in records)
print("\n=== L1 FAILURE CLASSIFICATION ===")
for cat, n in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"  {cat:25s}: {n:3d}")
print(f"  {'TOTAL':25s}: {len(records):3d}")

superset_pct = sum(1 for r in records if r["superset"]) / len(records) * 100
strict_pct   = sum(1 for r in records if r["strict"]) / len(records) * 100
lenient_pct  = sum(1 for r in records if r["lenient"]) / len(records) * 100
print(f"\nStrict={strict_pct:.1f}%  Superset={superset_pct:.1f}%  Lenient={lenient_pct:.1f}%")

# Col-count distribution for failures
print("\n=== COLUMN COUNT DISTRIBUTION (failures only) ===")
fail_records = [r for r in records if not r["superset"]]
col_pairs = Counter((r["n_gold_cols"], r["n_pred_cols"]) for r in fail_records)
for (g,p), n in sorted(col_pairs.items(), key=lambda x: -x[1]):
    print(f"  gold_cols={g}  pred_cols={p}  count={n}")

# --- Verbatim examples per category ---
SHOW_CATS = ["EVAL_ARTIFACT", "LITERAL_MISMATCH", "WRONG_COLUMN", "GENUINELY_WRONG", "EMPTY_GOLD_BIAS", "PRED_ERROR"]
print("\n=== VERBATIM EXAMPLES PER CATEGORY ===")
for cat in SHOW_CATS:
    items = [r for r in records if r["verdict"] == cat]
    if not items:
        continue
    print(f"\n--- {cat} ({len(items)} total) ---")
    for r in items[:4]:
        print(f"  Q:    {r['question']}")
        print(f"  GOLD: {r['gold_sql']}")
        print(f"  PRED: {r['pred_sql']}")
        print(f"  gold_rows[:2]: {r['gold_rows'][:2] if r['gold_rows'] else r['gold_rows']}")
        print(f"  pred_rows[:2]: {r['pred_rows'][:2] if r['pred_rows'] else r['pred_rows']}")
        print(f"  ncols gold={r['n_gold_cols']} pred={r['n_pred_cols']}")
        print()

# Save full records as JSON for further inspection
import json as _json
out_path = "data/diag_l1_results.json"
with open(out_path, "w") as f:
    safe = []
    for r in records:
        safe.append({k: (list(v) if isinstance(v, (list, tuple)) and k.endswith("_rows") else v)
                     for k, v in r.items()
                     if k not in ("gold_rows", "pred_rows")})
        safe[-1]["gold_rows"] = [list(row) for row in (r["gold_rows"] or [])][:5]
        safe[-1]["pred_rows"] = [list(row) for row in (r["pred_rows"] or [])][:5]
_json.dump(safe, f, indent=2)
print(f"\nFull records saved to {out_path}")
