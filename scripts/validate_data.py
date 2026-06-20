"""
validate_data.py — Clean raw subagent-generated text-to-SQL pairs into train/val/test splits.

STRUCTURAL HOLDOUT HEURISTIC:
    Template key = normalize(question + " ||| " + sql) where normalize replaces
    every run of digits with <NUM> and every single-quoted string literal with <STR>,
    then lowercases and collapses whitespace. Each unique template is assigned WHOLE
    to one split (no template crosses splits), preventing train/test memorization leakage.
    ~10% of templates → test, ~10% → val, rest → train. Assignment uses sorted
    template-key list + modular bucketing for determinism (no random seed needed).

QUALITY FILTERS (Round 3) — applied to every raw pair BEFORE execution-check/split:
    1. SELECT* filter: DROP any pair whose SQL matches /SELECT\\s+\\*/i (wildcard SELECT
       is schema-brittle and leaks column-order into training signal).
    2. Malformed question filter: DROP if any of:
       a) word count < 4 (too short to encode a valid natural-language query),
       b) question does not start with a recognized question word OR imperative verb
          (list: what/which/who/where/when/how/why/list/show/find/give/get/count/
          return/display/tell/name/identify/provide/calculate/report/fetch/select),
       c) last non-whitespace character is not a letter, '?', or '"'
          (heuristic for mid-token truncation or malformed generation).
       Each drop reason counted separately in the summary.

SPLIT PRECEDENCE (Round 3):
    - If data/dataset/test_v2.jsonl EXISTS → frozen v2 benchmark; exclude its templates
      from train/val; write train.jsonl + val.jsonl only.
    - elif data/dataset/test_frozen.jsonl EXISTS → legacy round-2 frozen test; same
      exclusion logic; write train.jsonl + val.jsonl only.
    - else → build test_v2.jsonl fresh: ~200 examples, non-empty gold required,
      balanced across L1-L5 (~40 each), template-based holdout; freeze (write once).

Usage:
    python3 scripts/validate_data.py [--raw-dir PATH] [--test-dir PATH] [--db PATH] [--out-dir PATH]

Defaults:
    --raw-dir   data/raw_pairs
    --test-dir  data/raw_pairs_test   (skipped if absent)
    --db        data/chinook.sqlite
    --out-dir   data/dataset
"""

import argparse
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve project root so we can import run_query from src/evaluate.py
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluate import run_query  # noqa: E402


# ---------------------------------------------------------------------------
# Quality-filter constants
# ---------------------------------------------------------------------------

# Regex: SQL contains SELECT * (catches SELECT *, SELECT t.*, etc.)
_SELECT_STAR_RE = re.compile(r"SELECT\s+\*", re.IGNORECASE)

# Recognized question-starters and imperative verbs (first token of question)
_QUESTION_STARTERS = frozenset({
    "what", "which", "who", "where", "when", "how", "why",
    "list", "show", "find", "give", "get", "count",
    "return", "display", "tell", "name", "identify",
    "provide", "calculate", "report", "fetch", "select",
})

# Last char of question must be alphanumeric or common terminal punctuation
_VALID_LAST_CHAR_RE = re.compile(r'[A-Za-z0-9?.\'\")%]$')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_template(text: str) -> str:
    """Replace digit-runs with <NUM> and single-quoted string literals with <STR>."""
    text = re.sub(r"'[^']*'", "<STR>", text)
    text = re.sub(r"\b\d+\b", "<NUM>", text)
    text = re.sub(r"\s+", " ", text.lower().strip())
    return text


def _template_key(question: str, sql: str) -> str:
    combined = question + " ||| " + sql
    return _normalize_template(combined)


def _load_jsonl_dir(directory: Path) -> tuple[list[dict], int]:
    """Load all *.jsonl files in directory. Return (records, malformed_count)."""
    records = []
    malformed = 0
    if not directory.exists():
        return records, malformed
    for fpath in sorted(directory.glob("*.jsonl")):
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError("not a dict")
                    if "question" not in obj or "sql" not in obj:
                        raise ValueError("missing question or sql")
                    records.append(obj)
                except Exception:
                    malformed += 1
    return records, malformed


def _quality_filter(records: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """
    Apply round-3 quality filters to every raw pair.

    Filters (in order, each applied independently — a record may hit multiple):
      1. SELECT*   — SQL matches /SELECT\\s+\\*/i
      2. too_short — question word count < 4
      3. mid_token — last non-whitespace char not in {letter, ?, "}

    Note: first-token intent-word filter (no_intent) was removed — it wrongly
    dropped valid noun-initial questions ("Tracks priced above 0.99", etc.).

    Returns (kept_records, drop_counts_by_reason).
    """
    kept = []
    drops: dict[str, int] = {
        "select_star": 0,
        "too_short": 0,
        "no_intent": 0,  # kept for summary compatibility; will always be 0
        "mid_token": 0,
    }

    for rec in records:
        sql = rec.get("sql", "")
        question = rec.get("question", "").strip()
        words = question.split()

        drop = False

        # Filter 1: SELECT *
        if _SELECT_STAR_RE.search(sql):
            drops["select_star"] += 1
            drop = True

        # Filter 2: word count < 4
        if len(words) < 4:
            drops["too_short"] += 1
            drop = True

        # Filter 3: mid-token truncation (last non-whitespace char invalid)
        stripped_q = question.rstrip()
        if stripped_q and not _VALID_LAST_CHAR_RE.search(stripped_q):
            drops["mid_token"] += 1
            drop = True

        if not drop:
            kept.append(rec)

    return kept, drops


_QUERY_WALL_BUDGET = 3.0   # seconds per query
_QUERY_OP_BUDGET   = 20_000_000  # sqlite VM opcodes per query
_PROGRESS_N        = 100_000     # call handler every N opcodes


def _run_query_with_timeout(
    db_path: str, sql: str
) -> tuple[list[tuple] | None, str | None]:
    """Like run_query() but aborts via sqlite progress handler after ~3s or ~20M ops.

    Returns (rows, None) on success, or (None, error_string) on failure/timeout.
    Never raises.
    """
    # Mutable holder so the nested handler can read/write start time.
    _state = [0.0, 0]  # [wall_start, op_count]

    def _handler():
        _state[1] += _PROGRESS_N
        if _state[1] >= _QUERY_OP_BUDGET:
            return 1  # non-zero → abort
        if time.monotonic() - _state[0] >= _QUERY_WALL_BUDGET:
            return 1  # non-zero → abort
        return 0

    try:
        con = sqlite3.connect(db_path)
        con.row_factory = None
        con.set_progress_handler(_handler, _PROGRESS_N)
        cur = con.cursor()
        _state[0] = time.monotonic()  # reset timer right before execute
        _state[1] = 0
        cur.execute(sql)
        rows = cur.fetchall()
        con.close()
        return rows, None
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            return None, f"timeout: {msg}"
        return None, msg
    except Exception as exc:
        return None, str(exc)


def _execution_check(
    records: list[dict], db_path: str, drop_empty: bool = False
) -> tuple[list[dict], int, int, int, int]:
    """
    Run each SQL against db. Annotates each kept record with _nonempty=True/False.
    Returns (kept, dropped_error_count, empty_result_count, dropped_empty_count,
             dropped_timeout_count).
    If drop_empty=True, pairs whose gold SQL returns 0 rows are dropped instead of kept-flagged.
    Queries exceeding ~3s / 20M VM ops are aborted and counted as dropped_timeout.
    """
    kept = []
    dropped_error = 0
    dropped_timeout = 0
    empty_result = 0
    dropped_empty = 0
    for rec in records:
        rows, err = _run_query_with_timeout(db_path, rec["sql"])
        if err is not None:
            if err.startswith("timeout:"):
                dropped_timeout += 1
            else:
                dropped_error += 1
        else:
            nonempty = bool(rows)
            if not nonempty:
                empty_result += 1
                if drop_empty:
                    dropped_empty += 1
                    continue
            rec = dict(rec)  # shallow copy — don't mutate caller's dict
            rec["_nonempty"] = nonempty
            kept.append(rec)
    return kept, dropped_error, empty_result, dropped_empty, dropped_timeout


def _dedup(records: list[dict]) -> tuple[list[dict], int]:
    """
    Dedup by normalized question (keeps first occurrence).
    Also drops exact (question, sql) duplicates.
    Returns (deduped_list, dropped_dup_count).
    """
    seen_q: set[str] = set()
    seen_pair: set[tuple[str, str]] = set()
    kept = []
    dropped = 0
    for rec in records:
        q_norm = re.sub(r"\s+", " ", rec["question"].lower().strip())
        pair = (rec["question"].strip(), rec["sql"].strip())
        if q_norm in seen_q or pair in seen_pair:
            dropped += 1
            continue
        seen_q.add(q_norm)
        seen_pair.add(pair)
        kept.append(rec)
    return kept, dropped


def _structural_split(
    records: list[dict],
    val_frac: float = 0.10,
    test_frac: float = 0.10,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Assign whole templates to splits deterministically.
    Sorted template keys bucketed by index mod 10:
      bucket 0   → test   (~10%)
      bucket 1   → val    (~10%)
      buckets 2-9 → train (~80%)
    No template appears in more than one split.
    """
    template_to_records: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        key = _template_key(rec["question"], rec["sql"])
        template_to_records[key].append(rec)

    sorted_keys = sorted(template_to_records.keys())

    train, val, test = [], [], []
    for i, key in enumerate(sorted_keys):
        bucket = i % 10
        if bucket == 0:
            test.extend(template_to_records[key])
        elif bucket == 1:
            val.extend(template_to_records[key])
        else:
            train.extend(template_to_records[key])

    return train, val, test


def _structural_split_2way(
    records: list[dict],
    frozen_test_keys: set[str],
) -> tuple[list[dict], list[dict], int]:
    """
    2-way split (train/val only) when frozen test set exists.
    Excludes any record whose template key is in frozen_test_keys.
    Remaining records bucketed by sorted template key index mod 9:
      bucket 0   → val   (~11%)
      buckets 1-8 → train (~89%)
    Returns (train, val, excluded_count).
    """
    excluded = 0
    filtered: list[dict] = []
    for rec in records:
        key = _template_key(rec["question"], rec["sql"])
        if key in frozen_test_keys:
            excluded += 1
        else:
            filtered.append(rec)

    template_to_records: dict[str, list[dict]] = defaultdict(list)
    for rec in filtered:
        key = _template_key(rec["question"], rec["sql"])
        template_to_records[key].append(rec)

    sorted_keys = sorted(template_to_records.keys())

    train, val = [], []
    for i, key in enumerate(sorted_keys):
        bucket = i % 9
        if bucket == 0:
            val.extend(template_to_records[key])
        else:
            train.extend(template_to_records[key])

    return train, val, excluded


def _build_test_v2(
    records: list[dict],
    target_per_bucket: int = 40,
) -> tuple[list[dict], set[str]]:
    """
    Build a clean frozen test set (test_v2) from quality-filtered, execution-checked,
    deduped records.

    Requirements:
      - Only records where _nonempty=True (gold query returns >=1 row).
      - Balanced across L1-L5 buckets (~target_per_bucket each, capped at available).
      - Whole-template assignment: once any record from a template is selected for test_v2,
        ALL records sharing that template key go to test_v2 (preserving structural holdout).
      - Templates iterated in sorted key order for determinism.

    Returns (test_v2_records, test_v2_template_keys).
    """
    # Only consider non-empty gold pairs
    candidates = [r for r in records if r.get("_nonempty", False)]

    # Group candidates by bucket
    bucket_to_templates: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for rec in candidates:
        b = rec.get("bucket", "unknown")
        key = _template_key(rec["question"], rec["sql"])
        bucket_to_templates[b][key].append(rec)

    test_v2: list[dict] = []
    test_v2_keys: set[str] = set()

    # Derive buckets from data (sorted for determinism)
    all_buckets = sorted(bucket_to_templates.keys())

    for bkt in all_buckets:
        template_map = bucket_to_templates[bkt]
        sorted_tmpl_keys = sorted(template_map.keys())
        bucket_count = 0
        for tkey in sorted_tmpl_keys:
            if bucket_count >= target_per_bucket:
                break
            recs = template_map[tkey]
            test_v2.extend(recs)
            test_v2_keys.add(tkey)
            bucket_count += len(recs)

    return test_v2, test_v2_keys


def _load_frozen_test(path: Path) -> tuple[list[dict], set[str]]:
    """Load a frozen test file (test_v2.jsonl or test_frozen.jsonl). Return (records, template_keys)."""
    records: list[dict] = []
    keys: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "question" in obj and "sql" in obj:
                    records.append(obj)
                    keys.add(_template_key(obj["question"], obj["sql"]))
            except Exception:
                pass
    return records, keys


def _bucket_breakdown(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for rec in records:
        counts[rec.get("bucket", "unknown")] += 1
    return dict(counts)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps({
                "question": rec["question"],
                "sql": rec["sql"],
                "bucket": rec.get("bucket", "unknown"),
            }) + "\n")


def _verify_no_template_overlap(
    train: list[dict], val: list[dict], test: list[dict]
) -> bool:
    train_keys = {_template_key(r["question"], r["sql"]) for r in train}
    val_keys   = {_template_key(r["question"], r["sql"]) for r in val}
    test_keys  = {_template_key(r["question"], r["sql"]) for r in test}
    overlap = (train_keys & val_keys) | (train_keys & test_keys) | (val_keys & test_keys)
    return len(overlap) == 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and split raw text-to-SQL pairs.")
    parser.add_argument("--raw-dir",  default=str(PROJECT_ROOT / "data" / "raw_pairs"))
    parser.add_argument("--test-dir", default=str(PROJECT_ROOT / "data" / "raw_pairs_test"))
    parser.add_argument("--db",       default=str(PROJECT_ROOT / "data" / "chinook.sqlite"))
    parser.add_argument("--out-dir",  default=str(PROJECT_ROOT / "data" / "dataset"))
    parser.add_argument(
        "--drop-empty-result",
        action="store_true",
        default=False,
        help="Drop train/val pairs whose gold SQL returns 0 rows (default: keep flagged).",
    )
    args = parser.parse_args()

    raw_dir  = Path(args.raw_dir)
    test_dir = Path(args.test_dir)
    db_path  = args.db
    out_dir  = Path(args.out_dir)

    test_v2_path     = out_dir / "test_v2.jsonl"
    frozen_test_path = out_dir / "test_frozen.jsonl"

    # ---- Load ---------------------------------------------------------------
    print(f"\n[1] Loading raw pairs from {raw_dir} ...")
    raw_records, malformed = _load_jsonl_dir(raw_dir)
    print(f"    Loaded {len(raw_records)} records, {malformed} malformed lines skipped.")

    explicit_test_records, explicit_test_malformed = [], 0
    if test_dir.exists():
        print(f"    Loading explicit test set from {test_dir} ...")
        explicit_test_records, explicit_test_malformed = _load_jsonl_dir(test_dir)
        malformed += explicit_test_malformed
        print(f"    Explicit test: {len(explicit_test_records)} records, {explicit_test_malformed} malformed.")

    total_input = len(raw_records) + len(explicit_test_records)
    print(f"    Total input: {total_input}")

    # ---- Quality filter (Round 3) — applied BEFORE execution-check ----------
    print(f"\n[2] Applying quality filters (Round 3) ...")
    raw_records, qf_drops = _quality_filter(raw_records)
    total_qf_dropped = sum(qf_drops.values())
    print(f"    Dropped (SELECT*)    : {qf_drops['select_star']}")
    print(f"    Dropped (too short)  : {qf_drops['too_short']}")
    print(f"    Dropped (no intent)  : {qf_drops['no_intent']}")
    print(f"    Dropped (mid-token)  : {qf_drops['mid_token']}")
    print(f"    Total quality drops  : {total_qf_dropped}")
    print(f"    Remaining            : {len(raw_records)}")

    # ---- Execution-check (annotates _nonempty flag) -------------------------
    print(f"\n[3] Execution-checking against {db_path} ...")
    raw_records, dropped_err_raw, empty_raw, dropped_empty_raw, timeout_raw = _execution_check(
        raw_records, db_path, drop_empty=args.drop_empty_result
    )
    # Never drop empty results from explicit test records (frozen; not train/val)
    exp_test_records, dropped_err_exp, empty_exp, _, timeout_exp = _execution_check(
        explicit_test_records, db_path, drop_empty=False
    )
    dropped_error   = dropped_err_raw + dropped_err_exp
    dropped_timeout = timeout_raw + timeout_exp
    empty_count     = empty_raw + empty_exp
    dropped_empty   = dropped_empty_raw
    print(f"    Dropped (SQL error): {dropped_error}")
    print(f"    Dropped (timeout)  : {dropped_timeout}")
    if args.drop_empty_result:
        print(f"    Dropped (empty result): {dropped_empty}")
    else:
        print(f"    Kept with empty result (flagged, not dropped): {empty_count}")

    # ---- Dedup raw pairs (before split) -------------------------------------
    print(f"\n[4] Deduplicating ...")
    raw_records, dropped_dup = _dedup(raw_records)
    exp_test_records, dropped_dup_exp = _dedup(exp_test_records)
    total_dropped_dup = dropped_dup + dropped_dup_exp
    print(f"    Dropped (duplicates): {total_dropped_dup}")

    # ---- Determine test set and split mode ----------------------------------
    # Precedence: test_v2 > test_frozen > build test_v2 fresh
    test: list[dict] = []
    test_keys: set[str] = set()
    excluded_frozen = 0
    built_v2 = False

    if test_v2_path.exists():
        # Round-3 frozen benchmark already exists — use it
        print(f"\n[5] test_v2.jsonl detected (round-3 benchmark): {test_v2_path}")
        test, test_keys = _load_frozen_test(test_v2_path)
        print(f"    Loaded {len(test)} test_v2 records ({len(test_keys)} unique template keys).")
        print(f"\n[5b] 2-way structural split (train/val), excluding test_v2 templates ...")
        train, val, excluded_frozen = _structural_split_2way(raw_records, test_keys)
        print(f"    Excluded from train/val (matched test_v2 templates): {excluded_frozen}")

    elif frozen_test_path.exists():
        # Legacy round-2 frozen test
        print(f"\n[5] test_frozen.jsonl detected (round-2 legacy): {frozen_test_path}")
        test, test_keys = _load_frozen_test(frozen_test_path)
        print(f"    Loaded {len(test)} frozen-test records ({len(test_keys)} unique template keys).")
        print(f"\n[5b] 2-way structural split (train/val), excluding frozen-test templates ...")
        train, val, excluded_frozen = _structural_split_2way(raw_records, test_keys)
        print(f"    Excluded from train/val (matched frozen-test templates): {excluded_frozen}")

    else:
        # Build test_v2 fresh from quality-filtered + exec-checked + deduped pool
        print(f"\n[5] No frozen test set found — building test_v2.jsonl ...")
        all_candidates = raw_records + exp_test_records
        test, test_keys = _build_test_v2(all_candidates, target_per_bucket=40)
        built_v2 = True
        print(f"    Built test_v2: {len(test)} records ({len(test_keys)} template keys)")
        bd_v2 = _bucket_breakdown(test)
        print(f"    Bucket breakdown: {dict(sorted(bd_v2.items()))}")

        # Write test_v2 once (freeze)
        _write_jsonl(test_v2_path, test)
        print(f"    Written (frozen): {test_v2_path}")

        # 2-way split of remaining (excluding test_v2 templates)
        print(f"\n[5b] 2-way structural split (train/val), excluding test_v2 templates ...")
        train, val, excluded_frozen = _structural_split_2way(raw_records, test_keys)
        print(f"    Excluded from train/val (matched test_v2 templates): {excluded_frozen}")

    # ---- Write train/val outputs --------------------------------------------
    print(f"\n[6] Writing train/val splits to {out_dir} ...")
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "val.jsonl",   val)

    # ---- Verify no template overlap -----------------------------------------
    no_overlap = _verify_no_template_overlap(train, val, test)

    # ---- Summary ------------------------------------------------------------
    total_dropped = malformed + total_qf_dropped + dropped_error + total_dropped_dup + dropped_empty
    total_kept = len(train) + len(val) + len(test)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Input pairs total       : {total_input}")
    print(f"  Malformed (skipped)     : {malformed}")
    print(f"  Quality drops (total)   : {total_qf_dropped}")
    print(f"    SELECT*               : {qf_drops['select_star']}")
    print(f"    Too short (<4 words)  : {qf_drops['too_short']}")
    print(f"    No intent form        : {qf_drops['no_intent']}")
    print(f"    Mid-token truncation  : {qf_drops['mid_token']}")
    print(f"  Dropped SQL errors      : {dropped_error}")
    print(f"  Dropped duplicates      : {total_dropped_dup}")
    print(f"  Excluded (test template overlap): {excluded_frozen}")
    if args.drop_empty_result:
        print(f"  Dropped (empty result)  : {dropped_empty}")
    else:
        print(f"  Empty-result pairs      : {empty_count}  (kept, not dropped)")
    print(f"  Total dropped           : {total_dropped}")
    print(f"  Final kept              : {total_kept}")
    print(f"    Train                 : {len(train)}")
    print(f"    Val                   : {len(val)}")
    if test_v2_path.exists():
        label = "Test v2 (round-3 benchmark)" if (test_v2_path.exists() and not (frozen_test_path.exists() and not built_v2 and not test_v2_path.exists())) else "Test v2 (round-3 benchmark)"
        print(f"    Test v2               : {len(test)}")
    else:
        print(f"    Test (frozen)         : {len(test)}")
    print(f"  Zero template overlap   : {no_overlap}")

    print("\n  Per-bucket breakdown:")
    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        bd = _bucket_breakdown(split_data)
        print(f"    {split_name}: {dict(sorted(bd.items()))}")

    if not no_overlap:
        print("\n  WARNING: Template overlap detected between splits!")
        sys.exit(1)


if __name__ == "__main__":
    main()
