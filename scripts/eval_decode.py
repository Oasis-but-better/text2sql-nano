"""
eval_decode.py — Reusable benchmark CLI for SQL-generation decode strategies.

Usage:
    python3 scripts/eval_decode.py --method exec_guided --k 5
    python3 scripts/eval_decode.py --method greedy
    python3 scripts/eval_decode.py --method beam --k 5 --limit 20
"""

import argparse
import json
import os
import sys

# Allow running from repo root or scripts/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generate import load_model, make_predict_fn, make_predict_fn_exec_guided
from src import evaluate as evaluate_module


def load_examples(test_jsonl, limit=None):
    examples = []
    with open(test_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            gold_sql = obj.get("gold_sql") or obj.get("sql")
            if gold_sql is None:
                continue
            examples.append(
                {
                    "question": obj["question"],
                    "gold_sql": gold_sql,
                    "bucket": obj.get("bucket", "unknown"),
                }
            )
    if limit is not None:
        examples = examples[:limit]
    return examples


def print_results(results):
    print(f"\n=== Evaluation Results ===")
    print(f"Total examples        : {results['total']}")
    print(f"Correct (strict)      : {results['correct']}")
    print(f"Empty-gold examples   : {results['n_empty_gold']}")
    print(f"Nonempty-gold total   : {results['nonempty_gold_total']}")
    print(
        f"Strict accuracy       : {results['overall_accuracy']:.4f} "
        f"({results['overall_accuracy']*100:.1f}%)"
    )
    print(
        f"Nonempty-gold accuracy: {results['nonempty_gold_accuracy']:.4f} "
        f"({results['nonempty_gold_accuracy']*100:.1f}%)  *** PRIMARY METRIC ***"
    )
    print(
        f"Superset accuracy     : {results['superset_accuracy']:.4f} "
        f"({results['superset_accuracy']*100:.1f}%)"
    )
    print(
        f"Id-tolerant superset  : {results['id_tolerant_superset_accuracy']:.4f} "
        f"({results['id_tolerant_superset_accuracy']*100:.1f}%)  "
        f"[id-tolerant superset (drops unrequested gold surrogate-ID cols)]"
    )
    print(
        f"Order-tolerant superset: {results['order_tolerant_superset_accuracy']:.4f} "
        f"({results['order_tolerant_superset_accuracy']*100:.1f}%)  "
        f"[order-tolerant superset (ties within equal ORDER BY key unordered)]"
    )
    print(
        f"Lenient accuracy      : {results['lenient_accuracy']:.4f} "
        f"({results['lenient_accuracy']*100:.1f}%)"
    )
    print(
        f"Syntactic valid       : {results['syntactic_valid_rate']:.4f} "
        f"({results['syntactic_valid_rate']*100:.1f}%)"
    )

    print("\nPer-bucket:")
    header = (
        f"  {'bucket':10s}  {'strict':>7}  {'superset':>8}  {'id_tol_sup':>10}  "
        f"{'order_tol_sup':>13}  {'lenient':>7}  {'n_empty_gold':>12}  {'n_total':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for bucket, stats in sorted(results["per_bucket"].items()):
        print(
            f"  {bucket:10s}  "
            f"{stats['accuracy']:7.3f}  "
            f"{stats['superset_accuracy']:8.3f}  "
            f"{stats['id_tolerant_superset_accuracy']:10.3f}  "
            f"{stats['order_tolerant_superset_accuracy']:13.3f}  "
            f"{stats['lenient_accuracy']:7.3f}  "
            f"{stats['n_empty_gold']:12d}  "
            f"{stats['total']:7d}"
        )
    print("  " + "-" * (len(header) - 2))
    print(
        f"  {'OVERALL':10s}  "
        f"{results['overall_accuracy']:7.3f}  "
        f"{results['superset_accuracy']:8.3f}  "
        f"{results['id_tolerant_superset_accuracy']:10.3f}  "
        f"{results['order_tolerant_superset_accuracy']:13.3f}  "
        f"{results['lenient_accuracy']:7.3f}  "
        f"{results['n_empty_gold']:12d}  "
        f"{results['total']:7d}"
    )


def main():
    parser = argparse.ArgumentParser(description="SQL decode benchmark CLI")
    parser.add_argument(
        "--checkpoint",
        default="data/checkpoints/best_r3_75m.pt",
        help="Path to .pt checkpoint",
    )
    parser.add_argument(
        "--method",
        choices=["greedy", "exec_guided", "beam"],
        default="greedy",
        help="Decode method",
    )
    parser.add_argument("--k", type=int, default=5, help="Candidates (exec_guided) or beam width (beam)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (exec_guided)")
    parser.add_argument("--db", default="data/chinook.sqlite", help="SQLite DB path")
    parser.add_argument("--test", default="data/dataset/test_v2.jsonl", help="JSONL test file")
    parser.add_argument("--device", default="mps", help="Torch device (mps|cpu)")
    parser.add_argument("--out", default=None, help="Output JSON path (default: data/decode_<method>_results.json)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples (for smoke tests)")
    parser.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: use path from checkpoint)")
    args = parser.parse_args()

    out_path = args.out or f"data/decode_{args.method}_results.json"
    done_path = f"data/decode_{args.method}_DONE.txt"

    print(f"Method     : {args.method}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Test file  : {args.test}")
    print(f"DB         : {args.db}")
    print(f"Device     : {args.device}")
    print(f"Out        : {out_path}")
    if args.limit:
        print(f"Limit      : {args.limit}")

    results = {}
    error_msg = None

    try:
        model, tokenizer = load_model(args.checkpoint, device=args.device, tokenizer_path=args.tokenizer)

        if args.method == "greedy":
            predict_fn = make_predict_fn(model, tokenizer, max_new_tokens=160)
        elif args.method == "exec_guided":
            predict_fn = make_predict_fn_exec_guided(
                model,
                tokenizer,
                db_path=args.db,
                k=args.k,
                temperature=args.temperature,
                max_new_tokens=160,
            )
        elif args.method == "beam":
            try:
                from src.generate import make_predict_fn_beam
                predict_fn = make_predict_fn_beam(model, tokenizer, beam_width=args.k, max_new_tokens=160)
            except ImportError:
                parser.error("make_predict_fn_beam not found in src.generate")

        examples = load_examples(args.test, limit=args.limit)
        print(f"Examples   : {len(examples)}")

        results = evaluate_module.execution_accuracy(examples, predict_fn, args.db)
        print_results(results)

    except Exception as exc:
        error_msg = str(exc)
        print(f"\nERROR during evaluation: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()

    finally:
        # Always write results + DONE marker
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            payload = dict(results)
            if error_msg:
                payload["_error"] = error_msg
            json.dump(payload, f, indent=2)
        print(f"\nResults written to {out_path}")

        with open(done_path, "w", encoding="utf-8") as f:
            status = "ERROR" if error_msg else "OK"
            f.write(f"DONE status={status}\n")
            if error_msg:
                f.write(f"error={error_msg}\n")
        print(f"DONE marker written to {done_path}")


if __name__ == "__main__":
    main()
