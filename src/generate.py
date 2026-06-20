"""
generate.py — Inference and evaluation for the SQL-generation GPT.

Usage:
    python3 src/generate.py --checkpoint data/checkpoints/best.pt --question "List all genres."
    python3 src/generate.py --checkpoint data/checkpoints/best.pt --eval data/eval_handcheck.jsonl
"""

import argparse
import json
import os
import sys

import torch

# Allow running from repo root or src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GPT, ModelConfig
from src.tokenizer import load_tokenizer
from src import evaluate as evaluate_module


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device=None, tokenizer_path: str = None):
    """
    Restore GPT model and tokenizer from a checkpoint saved by train.py.

    Checkpoint keys: model_state_dict, model_config (dict), tokenizer_path (str).

    Parameters
    ----------
    checkpoint_path : str
        Path to .pt checkpoint file.
    device : torch.device | str | None
        Target device. Defaults to mps if available, else cpu.
    tokenizer_path : str | None
        Override tokenizer path from checkpoint. If None, uses stored path.

    Returns
    -------
    (model: GPT, tokenizer: TokenizerWrapper)
        model is in eval() mode on the target device.
    """
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    cfg = ModelConfig(**ckpt["model_config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Tokenizer resolution order:
    # a) explicit tokenizer_path arg (if given and exists)
    # b) checkpoint's stored tokenizer_path (if exists locally)
    # c) fallback: data/<basename> relative to repo root (catches Colab abs paths)
    # d) raise clear error listing all tried paths

    _tried = []

    def _resolve_tokenizer(ckpt_stored: str) -> str:
        # a) explicit override
        if tokenizer_path is not None:
            if os.path.exists(tokenizer_path):
                return tokenizer_path
            _tried.append(f"explicit arg: {tokenizer_path}")

        # b) stored path as-is
        if os.path.exists(ckpt_stored):
            return ckpt_stored
        _tried.append(f"checkpoint stored: {ckpt_stored}")

        # c) fallback: data/<basename> next to repo root (or cwd)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        basename = os.path.basename(ckpt_stored)
        fallback = os.path.join(repo_root, "data", basename)
        if os.path.exists(fallback):
            print(f"[load_model] tokenizer not at stored path; using fallback: {fallback}")
            return fallback
        _tried.append(f"fallback data/: {fallback}")

        raise FileNotFoundError(
            "load_model: could not find tokenizer. Paths tried:\n"
            + "\n".join(f"  {p}" for p in _tried)
            + "\nPass --tokenizer <path> to override."
        )

    tok_path = _resolve_tokenizer(ckpt.get("tokenizer_path", ""))
    tokenizer = load_tokenizer(tok_path)

    return model, tokenizer


# ---------------------------------------------------------------------------
# make_predict_fn
# ---------------------------------------------------------------------------

def make_predict_fn(model: GPT, tokenizer, max_new_tokens: int = 128):
    """
    Build a predict_fn(question: str) -> sql_string for use with execution_accuracy.

    Encodes prefix as [<BOS>, *question_tokens, <SEP>], runs model.generate() until
    <EOS>, then decodes ONLY the generated SQL span (tokens after <SEP>, before <EOS>).

    Parameters
    ----------
    model         : GPT in eval mode
    tokenizer     : TokenizerWrapper
    max_new_tokens: int, max tokens to generate after the prefix

    Returns
    -------
    predict_fn: Callable[[str], str]
    """
    device = next(model.parameters()).device

    def predict_fn(question: str) -> str:
        # Build prefix: [BOS] + question tokens + [SEP]
        q_ids = tokenizer.encode(question)
        prefix = [tokenizer.bos_id] + q_ids + [tokenizer.sep_id]

        idx = torch.tensor([prefix], dtype=torch.long, device=device)  # (1, T)

        # Generate — returns (1, T + generated_len)
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            eos_id=tokenizer.eos_id,
            greedy=True,
        )

        # Slice generated span (tokens after prefix)
        generated = out[0, len(prefix):].tolist()

        # Truncate at first EOS
        if tokenizer.eos_id in generated:
            generated = generated[: generated.index(tokenizer.eos_id)]

        sql = tokenizer.decode(generated).strip()
        return sql

    return predict_fn


# ---------------------------------------------------------------------------
# make_predict_fn_beam
# ---------------------------------------------------------------------------

def make_predict_fn_beam(model: GPT, tokenizer, beam_width: int = 5, max_new_tokens: int = 160):
    """
    Build a predict_fn(question: str) -> sql_string using beam-search decoding.

    Mirrors make_predict_fn but calls model.generate_beam() instead of model.generate().
    Decodes only the SQL span after <SEP>, before first <EOS>.

    Parameters
    ----------
    model          : GPT in eval mode
    tokenizer      : TokenizerWrapper
    beam_width     : int, beam width (default 5)
    max_new_tokens : int, max tokens to generate after the prefix (default 160)

    Returns
    -------
    predict_fn: Callable[[str], str]
    """
    device = next(model.parameters()).device

    def predict_fn(question: str) -> str:
        q_ids = tokenizer.encode(question)
        prefix = [tokenizer.bos_id] + q_ids + [tokenizer.sep_id]

        idx = torch.tensor([prefix], dtype=torch.long, device=device)  # (1, T)

        out = model.generate_beam(
            idx,
            max_new_tokens=max_new_tokens,
            eos_id=tokenizer.eos_id,
            beam_width=beam_width,
        )

        generated = out[0, len(prefix):].tolist()

        if tokenizer.eos_id in generated:
            generated = generated[: generated.index(tokenizer.eos_id)]

        sql = tokenizer.decode(generated).strip()
        return sql

    return predict_fn


# ---------------------------------------------------------------------------
# make_predict_fn_exec_guided
# ---------------------------------------------------------------------------

def make_predict_fn_exec_guided(
    model: GPT,
    tokenizer,
    db_path: str,
    k: int = 5,
    temperature: float = 0.7,
    max_new_tokens: int = 160,
):
    """
    Build a predict_fn(question: str) -> sql_string using execution-guided decoding.

    Generates K candidate SQLs by temperature sampling, executes each, then
    selects the best via majority vote on result-set signature.

    Parameters
    ----------
    model          : GPT in eval mode
    tokenizer      : TokenizerWrapper
    db_path        : str, path to SQLite database for execution
    k              : int, number of candidates to sample (default 5)
    temperature    : float, sampling temperature (default 0.7)
    max_new_tokens : int, max tokens to generate per candidate (default 160)

    Returns
    -------
    predict_fn: Callable[[str], str]
    """
    device = next(model.parameters()).device
    torch.manual_seed(0)

    def _result_signature(rows):
        """Hashable canonical signature for a result set (for majority voting)."""
        return tuple(sorted(tuple(repr(c) for c in row) for row in rows))

    def predict_fn(question: str) -> str:
        # Build prefix: [BOS] + question tokens + [SEP]
        q_ids = tokenizer.encode(question)
        prefix = [tokenizer.bos_id] + q_ids + [tokenizer.sep_id]
        idx = torch.tensor([prefix], dtype=torch.long, device=device)  # (1, T)

        candidates = []
        for _ in range(k):
            out = model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                eos_id=tokenizer.eos_id,
                greedy=False,
                temperature=temperature,
            )
            generated = out[0, len(prefix):].tolist()
            if tokenizer.eos_id in generated:
                generated = generated[: generated.index(tokenizer.eos_id)]
            sql = tokenizer.decode(generated).strip()
            candidates.append(sql)

        # Execute all candidates and partition
        group_a = []  # runs + non-empty rows
        group_b = []  # runs + empty rows
        # group_c = errors (implicit fallback)

        for sql in candidates:
            rows, err = evaluate_module.run_query(db_path, sql)
            if err is not None:
                continue
            if len(rows) > 0:
                group_a.append((sql, rows))
            else:
                group_b.append((sql, rows))

        def majority_pick(group):
            """Pick SQL from group by majority vote on result signature; tie-break shortest."""
            sig_to_sqls = {}
            for sql, rows in group:
                sig = _result_signature(rows)
                if sig not in sig_to_sqls:
                    sig_to_sqls[sig] = []
                sig_to_sqls[sig].append(sql)
            # Largest group
            best_sig = max(sig_to_sqls, key=lambda s: len(sig_to_sqls[s]))
            # Tie-break: shortest SQL
            return min(sig_to_sqls[best_sig], key=len)

        if group_a:
            return majority_pick(group_a)
        if group_b:
            return majority_pick(group_b)
        # All errored — return first candidate
        return candidates[0] if candidates else ""

    return predict_fn


# ---------------------------------------------------------------------------
# run_eval
# ---------------------------------------------------------------------------

def run_eval(
    checkpoint_path: str,
    test_jsonl: str,
    db_path: str = "data/chinook.sqlite",
) -> dict:
    """
    Load model, run execution_accuracy on test_jsonl, print results, return dict.

    Parameters
    ----------
    checkpoint_path : str
    test_jsonl      : str  — JSONL with {question, sql/gold_sql, bucket}
    db_path         : str

    Returns
    -------
    dict from evaluate.execution_accuracy
    """
    model, tokenizer = load_model(checkpoint_path)
    predict_fn = make_predict_fn(model, tokenizer)

    # Load examples, normalizing sql/gold_sql → gold_sql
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

    results = evaluate_module.execution_accuracy(examples, predict_fn, db_path)

    # Print summary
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
        f"({results['superset_accuracy']*100:.1f}%)  (pred contains all gold cols)"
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
        f"({results['lenient_accuracy']*100:.1f}%)  (upper bound)"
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

    # Overall row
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

    print(
        f"\nHonest headline: nonempty-gold accuracy = "
        f"{results['nonempty_gold_accuracy']*100:.1f}% "
        f"(excludes {results['n_empty_gold']} vacuous both-empty matches; "
        f"superset = {results['superset_accuracy']*100:.1f}%; "
        f"id-tolerant superset = {results['id_tolerant_superset_accuracy']*100:.1f}%; "
        f"order-tolerant superset = {results['order_tolerant_superset_accuracy']*100:.1f}%; "
        f"lenient upper bound = {results['lenient_accuracy']*100:.1f}%)"
    )

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SQL-generation GPT inference")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--question", default=None, help="Single question → print SQL")
    parser.add_argument("--eval", default=None, metavar="TEST_JSONL", help="JSONL to evaluate")
    parser.add_argument("--db_path", default="data/chinook.sqlite")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parser.parse_args()

    if args.question:
        model, tokenizer = load_model(args.checkpoint)
        predict_fn = make_predict_fn(model, tokenizer, max_new_tokens=args.max_new_tokens)
        sql = predict_fn(args.question)
        print(sql)

    elif args.eval:
        run_eval(args.checkpoint, args.eval, db_path=args.db_path)

    else:
        parser.error("Provide --question or --eval")


if __name__ == "__main__":
    main()
