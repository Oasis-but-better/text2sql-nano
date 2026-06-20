"""
gap_analysis.py — Characterize strict↔lenient accuracy gap on frozen benchmark.

Usage:
    python3 src/gap_analysis.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import generate as gen_module
from src import evaluate as eval_module

CHECKPOINT = "data/checkpoints/best_r3.pt"
TEST_JSONL  = "data/dataset/test_v2.jsonl"
DB_PATH     = "data/chinook.sqlite"

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
model, tokenizer = gen_module.load_model(CHECKPOINT)
predict_fn = gen_module.make_predict_fn(model, tokenizer)

# ---------------------------------------------------------------------------
# Load examples
# ---------------------------------------------------------------------------
examples = []
with open(TEST_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        gold_sql = obj.get("gold_sql") or obj.get("sql")
        if gold_sql is None:
            continue
        examples.append({
            "question": obj["question"],
            "gold_sql": gold_sql,
            "bucket": obj.get("bucket", "unknown"),
        })

print(f"Loaded {len(examples)} examples")

# ---------------------------------------------------------------------------
# Per-example classification
# ---------------------------------------------------------------------------
buckets = ["L1", "L2", "L3", "L4", "L5"]

overall = {"strict": 0, "lenient": 0, "neither": 0, "gap": 0, "total": 0}
per_bucket = {b: {"strict": 0, "lenient": 0, "neither": 0, "gap": 0, "total": 0} for b in buckets}

gap_categories = {"SUPERSET": 0, "SUBSET": 0, "REORDER_ONLY": 0, "DISJOINT": 0}
gap_bucket_cats = {b: {"SUPERSET": 0, "SUBSET": 0, "REORDER_ONLY": 0, "DISJOINT": 0} for b in buckets}

gap_examples = []  # collect up to 10 for display

for ex in examples:
    question  = ex["question"]
    gold_sql  = ex["gold_sql"]
    bucket    = ex.get("bucket", "unknown")

    gold_rows, gold_err = eval_module.run_query(DB_PATH, gold_sql)
    if gold_err:
        continue  # skip bad gold

    pred_sql = predict_fn(question)
    pred_rows, pred_err = eval_module.run_query(DB_PATH, pred_sql)

    overall["total"] += 1
    if bucket in per_bucket:
        per_bucket[bucket]["total"] += 1

    if pred_err is not None:
        overall["neither"] += 1
        if bucket in per_bucket:
            per_bucket[bucket]["neither"] += 1
        continue

    order_sens = eval_module.is_order_sensitive(gold_sql)
    strict  = eval_module.compare_results(gold_rows, pred_rows, order_sens)
    lenient = strict or eval_module.compare_results_lenient(gold_rows, pred_rows, order_sens)

    if strict:
        overall["strict"] += 1
        if bucket in per_bucket:
            per_bucket[bucket]["strict"] += 1
    elif lenient:
        overall["lenient"] += 1
        if bucket in per_bucket:
            per_bucket[bucket]["lenient"] += 1
        overall["gap"] += 1
        if bucket in per_bucket:
            per_bucket[bucket]["gap"] += 1

        # Categorize gap
        n_gold = len(gold_rows[0]) if gold_rows else 0
        n_pred = len(pred_rows[0]) if pred_rows else 0

        if n_gold == n_pred:
            cat = "REORDER_ONLY"
        elif n_pred > n_gold:
            cat = "SUPERSET"   # pred returned MORE cols than gold
        else:
            cat = "SUBSET"     # pred returned FEWER cols than gold (missing some)

        # Edge: same col count but lenient caught it (shouldn't happen — flag DISJOINT)
        # Actually if n_gold==n_pred and strict=False, lenient delegates to compare_results
        # so lenient==strict for equal col counts. Means cat REORDER_ONLY shouldn't appear.
        # Mark as DISJOINT if it does slip through.
        if cat == "REORDER_ONLY":
            cat = "DISJOINT"

        gap_categories[cat] += 1
        if bucket in gap_bucket_cats:
            gap_bucket_cats[bucket][cat] += 1

        if len(gap_examples) < 10:
            gap_examples.append({
                "question": question,
                "pred_sql": pred_sql,
                "gold_sql": gold_sql,
                "pred_cols": n_pred,
                "gold_cols": n_gold,
                "cat": cat,
                "bucket": bucket,
            })
    else:
        overall["neither"] += 1
        if bucket in per_bucket:
            per_bucket[bucket]["neither"] += 1

# ---------------------------------------------------------------------------
# Print report
# ---------------------------------------------------------------------------
total  = overall["total"]
strict = overall["strict"]
gap    = overall["gap"]
nei    = overall["neither"]
lenient_total = strict + gap

print("\n=== STRICT / LENIENT / GAP SUMMARY ===")
print(f"Total           : {total}")
print(f"Strict-correct  : {strict}  ({strict/total*100:.1f}%)")
print(f"Lenient-correct : {lenient_total}  ({lenient_total/total*100:.1f}%)")
print(f"Gap (len-strict): {gap}  ({gap/total*100:.1f}%)")
print(f"Pure errors     : {nei}  ({nei/total*100:.1f}%)")

print("\n=== GAP CATEGORIES ===")
for cat, cnt in gap_categories.items():
    pct = cnt / gap * 100 if gap else 0
    print(f"  {cat:15s}: {cnt:4d}  ({pct:.1f}% of gap)")

print("\n=== PER-BUCKET ===")
print(f"  {'bucket':6}  {'strict':>7}  {'gap':>5}  {'SUPERSET':>9}  {'SUBSET':>7}  {'DISJOINT':>9}  {'neither':>7}  {'total':>6}")
for b in buckets:
    s = per_bucket[b]
    gc = gap_bucket_cats[b]
    print(f"  {b:6}  {s['strict']:7d}  {s['gap']:5d}  {gc['SUPERSET']:9d}  {gc['SUBSET']:7d}  {gc['DISJOINT']:9d}  {s['neither']:7d}  {s['total']:6d}")

print("\n=== 3 CONCRETE GAP EXAMPLES ===")
for i, ex in enumerate(gap_examples[:3]):
    print(f"\n--- Example {i+1} ({ex['cat']}, bucket={ex['bucket']}) ---")
    print(f"  Question : {ex['question']}")
    print(f"  pred_sql : {ex['pred_sql']}")
    print(f"  gold_sql : {ex['gold_sql']}")
    print(f"  pred_cols: {ex['pred_cols']}   gold_cols: {ex['gold_cols']}")

# ---------------------------------------------------------------------------
# Corrected accuracy crediting SUPERSET only
# ---------------------------------------------------------------------------
superset_credit = strict + gap_categories["SUPERSET"]
print(f"\n=== CORRECTED ACCURACY (credit SUPERSET only, not SUBSET/DISJOINT) ===")
print(f"  Strict                : {strict/total*100:.1f}%  ({strict}/{total})")
print(f"  +SUPERSET credit      : {superset_credit/total*100:.1f}%  ({superset_credit}/{total})")
print(f"  Full lenient          : {lenient_total/total*100:.1f}%  ({lenient_total}/{total})")
print(f"\n  Recommendation: credit SUPERSET = honest corrected exec-accuracy.")
print(f"  SUBSET answers miss requested columns → real errors, do NOT credit.")
