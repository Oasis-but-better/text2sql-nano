"""
evaluate.py — Execution-accuracy evaluation harness for text-to-SQL.

Key semantics locked in compare_results:
  - Column-permutation tolerant (one permutation applied to ALL rows).
  - Multiset (bag) comparison — duplicates matter, no deduplication.
  - Value equality: None==None; numeric with 1e-6 relative tolerance; strings exact.
  - If column count > 6, permutation search is skipped (log fallback).

Additional metrics (non-breaking additions):
  - nonempty_gold_accuracy: accuracy over examples whose gold query returns >0 rows.
  - lenient_accuracy: strict-correct PLUS column-count FN recovery (projection-match
    upper bound). compare_results verdict logic is UNCHANGED.
  - superset_accuracy: strict-correct PLUS superset-credit (pred result CONTAINS all
    gold columns by value with matching rows; extra pred columns allowed; missing gold
    column NOT credited). Satisfies strict ≤ superset ≤ lenient.
  - id_tolerant_superset_accuracy: superset_accuracy PLUS credit when prediction omits
    unrequested surrogate-ID gold columns (those ending in 'Id' not mentioned in the
    question). Labeled "id-tolerant superset (drops unrequested gold surrogate-ID cols)".
    Monotone: id_tolerant_superset_accuracy ≥ superset_accuracy always holds.
  - order_tolerant_superset_accuracy: superset_accuracy PLUS credit when gold has
    ORDER BY but pred returns identical row VALUES in a different order only due to
    genuine ties (equal ORDER BY key values). For each tie group in gold (contiguous
    rows with equal key values), pred rows at those positions are compared as an
    unordered multiset. Singleton groups (distinct key) stay positional (strict). When
    gold has NO ORDER BY, order_tolerant == superset for that example.
    Monotone: order_tolerant_superset_accuracy ≥ superset_accuracy always holds.
"""

import sqlite3
import itertools
import logging
import math
import re
from typing import Any, Callable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. run_query
# ---------------------------------------------------------------------------

def run_query(db_path: str, sql: str) -> tuple[list[tuple] | None, str | None]:
    """Execute SQL against db_path.

    Returns (list_of_tuples, None) on success, or (None, error_string) on failure.
    Never raises.
    """
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = None  # plain tuples
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        return rows, None
    except Exception as exc:
        return None, str(exc)


def run_query_with_cols(
    db_path: str, sql: str
) -> tuple[list[tuple] | None, list[str] | None, str | None]:
    """Execute SQL against db_path, also returning output column names.

    Returns (rows, col_names, None) on success, or (None, None, error_string) on failure.
    col_names is derived from cursor.description (same source as the id-tolerant heuristic).
    Never raises. Backward-compatible addition — existing callers use run_query unchanged.
    """
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = None  # plain tuples
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        col_names = [desc[0] for desc in cur.description] if cur.description else []
        conn.close()
        return rows, col_names, None
    except Exception as exc:
        return None, None, str(exc)


# ---------------------------------------------------------------------------
# 1b. Surrogate-ID heuristic helpers (id-tolerant superset metric)
# ---------------------------------------------------------------------------

_STANDALONE_ID_RE = re.compile(r'\bid\b', re.IGNORECASE)


def flagged_id_indices(col_names: list[str], question: str) -> list[int]:
    """Return indices of gold columns satisfying the unrequested-surrogate-ID heuristic.

    A column is flagged iff ALL three hold:
      (a) col name ends in 'Id' (Chinook camelCase PK/FK convention);
      (b) col name (lowercased) NOT in question.lower(), AND 'id' not a
          standalone token in question;
      (c) at least one non-flagged column remains after removal
          (never strip all columns; guard enforced here).

    Returns empty list if nothing to flag (safe no-op).
    """
    q_lower = question.lower()
    has_standalone_id = bool(_STANDALONE_ID_RE.search(q_lower))

    flagged = []
    for i, name in enumerate(col_names):
        # (a) ends in 'Id'
        if not name.endswith('Id'):
            continue
        # (b) not referenced in question
        if name.lower() in q_lower:
            continue
        if has_standalone_id:
            continue
        flagged.append(i)

    # (c) must leave at least one column
    if len(flagged) >= len(col_names):
        return []

    return flagged


def reduce_gold_rows(gold_rows: list[tuple], drop_indices: list[int]) -> list[tuple]:
    """Drop columns at drop_indices from every gold row."""
    keep = [i for i in range(len(gold_rows[0])) if i not in drop_indices]
    return [tuple(row[i] for i in keep) for row in gold_rows]


# ---------------------------------------------------------------------------
# 2. compare_results
# ---------------------------------------------------------------------------

def _values_equal(a: Any, b: Any) -> bool:
    """Value equality with tolerance for numerics."""
    # Both None
    if a is None and b is None:
        return True
    # One None
    if a is None or b is None:
        return False
    # Both numeric (int or float, but NOT str)
    a_num = isinstance(a, (int, float)) and not isinstance(a, bool)
    b_num = isinstance(b, (int, float)) and not isinstance(b, bool)
    if a_num and b_num:
        diff = abs(a - b)
        tol = 1e-6 * max(1, abs(a), abs(b))
        return diff <= tol
    # Mixed numeric / string → not equal
    if a_num != b_num:
        return False
    # Both strings (or other types) — exact equality
    return a == b


def _rows_equal(row_a: tuple, row_b: tuple) -> bool:
    """Element-wise row equality under _values_equal."""
    if len(row_a) != len(row_b):
        return False
    return all(_values_equal(a, b) for a, b in zip(row_a, row_b))


def _apply_permutation(row: tuple, perm: tuple[int, ...]) -> tuple:
    """Reorder tuple columns by permutation index list."""
    return tuple(row[i] for i in perm)


def _multiset_match(gold_rows: list[tuple], pred_rows: list[tuple]) -> bool:
    """Greedy multiset match (O(n²)); avoids hashing to preserve float tolerance."""
    if len(gold_rows) != len(pred_rows):
        return False
    unmatched = list(pred_rows)
    for g in gold_rows:
        found = False
        for idx, p in enumerate(unmatched):
            if _rows_equal(g, p):
                unmatched.pop(idx)
                found = True
                break
        if not found:
            return False
    return True


def compare_results(
    gold_rows: list[tuple],
    pred_rows: list[tuple],
    order_sensitive: bool,
) -> bool:
    """Compare gold and predicted result sets.

    Semantics:
      - Column-permutation tolerant: tries all permutations of pred columns.
        ONE permutation is applied consistently to ALL pred rows.
        If column_count > 6, permutation search is skipped (original order required).
      - Multiset: duplicate rows count.
      - order_sensitive=True: row sequence must match under the chosen permutation.
      - order_sensitive=False: multiset equality.
    """
    # Guard: both empty
    if not gold_rows and not pred_rows:
        return True
    # Guard: one empty, one not
    if not gold_rows or not pred_rows:
        return False

    n_gold_cols = len(gold_rows[0])
    n_pred_cols = len(pred_rows[0])

    # Different column counts → no match
    if n_gold_cols != n_pred_cols:
        return False

    ncols = n_gold_cols

    # Determine permutations to try
    if ncols > 6:
        logger.warning(
            "compare_results: column count %d > 6, skipping permutation search "
            "(requires original column order).",
            ncols,
        )
        perms = [tuple(range(ncols))]
    else:
        perms = list(itertools.permutations(range(ncols)))

    for perm in perms:
        # Apply this permutation to every pred row
        permuted_pred = [_apply_permutation(r, perm) for r in pred_rows]

        if order_sensitive:
            if len(gold_rows) != len(permuted_pred):
                continue
            if all(_rows_equal(g, p) for g, p in zip(gold_rows, permuted_pred)):
                return True
        else:
            if _multiset_match(gold_rows, permuted_pred):
                return True

    return False


# ---------------------------------------------------------------------------
# 3. is_order_sensitive
# ---------------------------------------------------------------------------

_STRING_LITERAL_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


def is_order_sensitive(sql: str) -> bool:
    """Return True if SQL contains ORDER BY outside string literals.

    Heuristic: strip all single- and double-quoted string literals, then search
    for the token ORDER BY. Does NOT reason about ORDER BY inside subqueries that
    only affect intermediate ordering (not the final result set) — those are rare
    and treated conservatively as order-sensitive.
    """
    stripped = _STRING_LITERAL_RE.sub("''", sql)
    return bool(_ORDER_BY_RE.search(stripped))


# ---------------------------------------------------------------------------
# 4. compare_results_lenient — column-count FN recovery (upper bound)
# ---------------------------------------------------------------------------

def compare_results_lenient(
    gold_rows: list[tuple],
    pred_rows: list[tuple],
    order_sensitive: bool,
) -> bool:
    """Upper-bound correctness: strict match OR column-projection match.

    Handles the case where gold and pred return the same *rows* but differ only
    in column count (one is a column-subset/superset of the other).

    - If column counts are EQUAL, delegates to compare_results (unchanged semantics).
    - If column counts DIFFER and both are nonempty, tries all choose-k projections
      of the wider result set onto narrower column count, then compares via
      _multiset_match / row-order. Guards: wider>6 skips permutation search.
    - Both-empty → True (mirrors compare_results).
    - One-empty-one-not → False.
    """
    # Both empty
    if not gold_rows and not pred_rows:
        return True
    # One empty
    if not gold_rows or not pred_rows:
        return False

    n_gold_cols = len(gold_rows[0])
    n_pred_cols = len(pred_rows[0])

    # Same column count → use existing locked comparator
    if n_gold_cols == n_pred_cols:
        return compare_results(gold_rows, pred_rows, order_sensitive)

    # Different column counts — try projection of wider onto narrower
    if n_gold_cols > n_pred_cols:
        wider_rows, narrower_rows = gold_rows, pred_rows
        wider_w, narrower_w = n_gold_cols, n_pred_cols
    else:
        wider_rows, narrower_rows = pred_rows, gold_rows
        wider_w, narrower_w = n_pred_cols, n_gold_cols

    if wider_w > 6:
        logger.warning(
            "compare_results_lenient: wider column count %d > 6, skipping projection search.",
            wider_w,
        )
        return False

    # Try all choose-k permutations (covers both column selection and ordering)
    for col_perm in itertools.permutations(range(wider_w), narrower_w):
        projected = [tuple(r[i] for i in col_perm) for r in wider_rows]
        if order_sensitive:
            if len(projected) != len(narrower_rows):
                continue
            if all(_rows_equal(g, p) for g, p in zip(narrower_rows, projected)):
                return True
        else:
            if _multiset_match(narrower_rows, projected):
                return True

    return False


# ---------------------------------------------------------------------------
# 5. compare_results_superset — superset-credit metric
# ---------------------------------------------------------------------------

def compare_results_superset(
    gold_rows: list[tuple],
    pred_rows: list[tuple],
    order_sensitive: bool,
) -> bool:
    """Superset-credit correctness: pred result CONTAINS all gold columns by value.

    A prediction is credited if there exists an injective mapping from each gold
    column to some pred column such that projecting pred rows onto those mapped
    columns produces a row multiset equal to gold's (same value-equality, float
    tolerance, NULL==NULL, and order_sensitive semantics as compare_results).

    Extra pred columns are ignored. If pred has FEWER columns than gold → False.
    If gold has >6 columns, falls back to compare_results (permutation-guard).
    """
    # Both empty
    if not gold_rows and not pred_rows:
        return True
    # One empty
    if not gold_rows or not pred_rows:
        return False

    n_gold = len(gold_rows[0])
    n_pred = len(pred_rows[0])

    # Pred has fewer columns than gold → cannot be a superset
    if n_pred < n_gold:
        return False

    # Guard factorial blowup: gold >6 → fall back to strict compare_results
    if n_gold > 6:
        logger.warning(
            "compare_results_superset: gold column count %d > 6, falling back to "
            "compare_results.",
            n_gold,
        )
        return compare_results(gold_rows, pred_rows, order_sensitive)

    # Try all injective mappings: choose n_gold columns from n_pred (with ordering)
    for col_map in itertools.permutations(range(n_pred), n_gold):
        projected = [tuple(r[i] for i in col_map) for r in pred_rows]
        if order_sensitive:
            if len(projected) == len(gold_rows) and all(
                _rows_equal(g, p) for g, p in zip(gold_rows, projected)
            ):
                return True
        else:
            if _multiset_match(gold_rows, projected):
                return True

    return False


# ---------------------------------------------------------------------------
# 5b. order_tolerant_superset helpers
# ---------------------------------------------------------------------------

_ORDER_BY_CLAUSE_RE = re.compile(
    r"\bORDER\s+BY\b(.*?)(?:\bLIMIT\b|\bFETCH\b|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_TERM_SPLIT_RE = re.compile(r",")
_DIRECTION_RE = re.compile(
    r"\b(ASC|DESC|NULLS\s+FIRST|NULLS\s+LAST)\b", re.IGNORECASE
)


def order_by_key_indices(sql: str, gold_col_names: list[str]) -> list[int] | None:
    """Parse ORDER BY key column indices in gold_col_names from the gold SQL.

    Returns a list of 0-based indices into gold_col_names for each ORDER BY term.
    Returns None if any term cannot be resolved (expression, alias not in output,
    or parse error) — callers treat None as "fall back to superset (no extra credit)".

    Algorithm per term:
      1. Strip string literals, grab the ORDER BY ... (LIMIT|FETCH|end) clause.
      2. Per term: remove ASC/DESC/NULLS; if integer literal → position-1 index;
         else strip table qualifier (t.Col → Col) and match case-insensitively
         against gold_col_names.
      3. Any term unresolvable → return None (conservative, preserves monotonicity).
    """
    try:
        stripped = _STRING_LITERAL_RE.sub("''", sql)
        m = _ORDER_BY_CLAUSE_RE.search(stripped)
        if not m:
            return None
        clause_text = m.group(1).strip()
        if not clause_text:
            return None

        col_lower = [c.lower() for c in gold_col_names]
        indices = []
        for raw_term in _TERM_SPLIT_RE.split(clause_text):
            term = _DIRECTION_RE.sub("", raw_term).strip()
            if not term:
                return None
            # Integer positional reference (1-based)
            if term.isdigit():
                pos = int(term) - 1
                if pos < 0 or pos >= len(gold_col_names):
                    return None
                indices.append(pos)
                continue
            # Strip table qualifier: "t.ColName" → "ColName"
            if "." in term:
                term = term.split(".")[-1].strip()
            # Match case-insensitively against output column names
            term_lower = term.lower()
            if term_lower in col_lower:
                indices.append(col_lower.index(term_lower))
            else:
                # Unresolvable (expression, alias not selected, etc.)
                return None

        return indices if indices else None
    except Exception:
        return None


def _compare_order_tolerant_projected(
    gold_rows: list[tuple],
    pred_proj: list[tuple],
    key_indices: list[int],
) -> bool:
    """Compare gold vs pred_proj (already projected onto gold columns) using
    tie-group semantics: gold's ORDER BY order is authoritative; rows within a
    contiguous tie group (equal on all key_indices values) are compared as an
    unordered multiset; singleton groups compare positionally.

    pred_proj must have the same length as gold_rows (checked by caller).
    """
    n = len(gold_rows)
    if n != len(pred_proj):
        return False
    i = 0
    while i < n:
        # Extend tie run: find j such that gold[i:j] all share equal key values
        gold_key_i = tuple(gold_rows[i][k] for k in key_indices)
        j = i + 1
        while j < n:
            gold_key_j = tuple(gold_rows[j][k] for k in key_indices)
            if all(_values_equal(gold_key_i[ki], gold_key_j[ki]) for ki in range(len(key_indices))):
                j += 1
            else:
                break
        # Compare [i:j] window as multiset
        if not _multiset_match(gold_rows[i:j], pred_proj[i:j]):
            return False
        i = j
    return True


def compare_results_order_tolerant_superset(
    gold_rows: list[tuple],
    pred_rows: list[tuple],
    key_indices: list[int],
) -> bool:
    """Order-tolerant superset credit: pred contains all gold columns by value;
    tie groups within the ORDER BY key are compared as unordered multisets.

    Shares the same injective column-mapping loop as compare_results_superset.
    If gold has >6 columns, falls back to compare_results_superset semantics.

    key_indices: 0-based indices into gold_col_names of the ORDER BY key columns.
    Must only be called when gold is order-sensitive and key_indices is not None.
    """
    # Both empty
    if not gold_rows and not pred_rows:
        return True
    # One empty
    if not gold_rows or not pred_rows:
        return False

    n_gold = len(gold_rows[0])
    n_pred = len(pred_rows[0])

    if n_pred < n_gold:
        return False

    if n_gold > 6:
        logger.warning(
            "compare_results_order_tolerant_superset: gold column count %d > 6, "
            "falling back to superset.",
            n_gold,
        )
        return compare_results_superset(gold_rows, pred_rows, order_sensitive=True)

    if len(gold_rows) != len(pred_rows):
        return False

    # Try all injective mappings: choose n_gold columns from n_pred (with ordering)
    for col_map in itertools.permutations(range(n_pred), n_gold):
        pred_proj = [tuple(r[i] for i in col_map) for r in pred_rows]
        if _compare_order_tolerant_projected(gold_rows, pred_proj, key_indices):
            return True

    return False


# ---------------------------------------------------------------------------
# 6. execution_accuracy
# ---------------------------------------------------------------------------

def execution_accuracy(
    examples: list[dict],
    predict_fn: Callable[[str], str],
    db_path: str,
) -> dict:
    """Compute execution accuracy over examples.

    Args:
        examples:   list of {question, gold_sql, bucket}
        predict_fn: callable(question: str) -> sql: str  (pluggable, no model needed)
        db_path:    path to SQLite database

    Returns dict with keys:
        overall_accuracy                    float  (strict correct / total)
        syntactic_valid_rate                float  (pred executed without error / total)
        nonempty_gold_accuracy              float  (strict correct on nonempty-gold / n_nonempty_gold)
        superset_accuracy                   float  (superset-credit correct / total)
        id_tolerant_superset_accuracy       float  (superset OR reduced-gold superset; monotone ≥ superset)
        order_tolerant_superset_accuracy    float  (superset OR tie-group tolerant; monotone ≥ superset)
        lenient_accuracy                    float  (lenient correct / total — upper bound)
        n_empty_gold                        int    (examples where gold returned 0 rows)
        per_bucket                          dict[bucket -> {
                                                accuracy, syntactic_valid_rate, total,
                                                nonempty_gold_accuracy, n_empty_gold,
                                                superset_accuracy, id_tolerant_superset_accuracy,
                                                order_tolerant_superset_accuracy,
                                                lenient_accuracy, nonempty_gold_total
                                            }]
    """
    total = len(examples)
    correct = 0
    valid = 0
    nonempty_gold_correct = 0
    nonempty_gold_total = 0
    superset_correct = 0
    id_tolerant_superset_correct = 0
    order_tolerant_superset_correct = 0
    lenient_correct = 0
    n_empty_gold = 0

    bucket_stats: dict[str, dict] = {}

    for ex in examples:
        question = ex["question"]
        gold_sql = ex["gold_sql"]
        bucket = ex.get("bucket", "unknown")

        if bucket not in bucket_stats:
            bucket_stats[bucket] = {
                "correct": 0,
                "valid": 0,
                "total": 0,
                "nonempty_gold_correct": 0,
                "nonempty_gold_total": 0,
                "superset_correct": 0,
                "id_tolerant_superset_correct": 0,
                "order_tolerant_superset_correct": 0,
                "lenient_correct": 0,
                "n_empty_gold": 0,
            }
        bucket_stats[bucket]["total"] += 1

        # Run gold — also fetch column names for id-tolerant heuristic
        gold_rows, gold_col_names, gold_err = run_query_with_cols(db_path, gold_sql)
        if gold_err:
            logger.warning("Gold SQL failed for question %r: %s", question, gold_err)
            # Skip — can't evaluate without gold result
            total -= 1
            bucket_stats[bucket]["total"] -= 1
            continue

        # Classify gold result: empty vs nonempty (AFTER gold_err guard)
        gold_is_empty = len(gold_rows) == 0
        if gold_is_empty:
            n_empty_gold += 1
            bucket_stats[bucket]["n_empty_gold"] += 1
        else:
            nonempty_gold_total += 1
            bucket_stats[bucket]["nonempty_gold_total"] += 1

        # Predict (single call — metrics share the same pred_rows)
        pred_sql = predict_fn(question)

        # Run pred
        pred_rows, pred_err = run_query(db_path, pred_sql)

        if pred_err is None:
            valid += 1
            bucket_stats[bucket]["valid"] += 1

            order_sens = is_order_sensitive(gold_sql)

            # Strict (locked semantics — UNCHANGED)
            strict_match = compare_results(gold_rows, pred_rows, order_sens)
            if strict_match:
                correct += 1
                bucket_stats[bucket]["correct"] += 1
                if not gold_is_empty:
                    nonempty_gold_correct += 1
                    bucket_stats[bucket]["nonempty_gold_correct"] += 1

            # Superset-credit (pred contains all gold columns; extra pred cols allowed)
            superset_match = strict_match or compare_results_superset(
                gold_rows, pred_rows, order_sens
            )
            if superset_match:
                superset_correct += 1
                bucket_stats[bucket]["superset_correct"] += 1

            # Id-tolerant superset: superset OR superset with surrogate-ID cols dropped
            # from gold. Uses verbatim heuristic from eval_artifact_probe.py.
            # Monotone invariant: id_tolerant_match >= superset_match (asserted).
            flag_idx = []
            if gold_col_names and gold_rows:
                flag_idx = flagged_id_indices(gold_col_names, question)

            if flag_idx:
                reduced_gold = reduce_gold_rows(gold_rows, flag_idx)
                id_tolerant_match = superset_match or compare_results_superset(
                    reduced_gold, pred_rows, order_sens
                )
            else:
                id_tolerant_match = superset_match

            # Monotone invariant guard
            assert id_tolerant_match >= superset_match, (
                f"id_tolerant monotone violation: superset={superset_match} "
                f"id_tolerant={id_tolerant_match} question={question!r}"
            )

            if id_tolerant_match:
                id_tolerant_superset_correct += 1
                bucket_stats[bucket]["id_tolerant_superset_correct"] += 1

            # Order-tolerant superset: superset OR tie-group tolerant when gold has ORDER BY.
            # When gold is NOT order-sensitive, order_tolerant == superset (no extra credit).
            # key_indices=None when ORDER BY terms are unresolvable → fall back to superset.
            if order_sens and not superset_match and gold_col_names and pred_rows is not None:
                key_idx = order_by_key_indices(gold_sql, gold_col_names)
                if key_idx is not None:
                    order_tol_extra = compare_results_order_tolerant_superset(
                        gold_rows, pred_rows, key_idx
                    )
                else:
                    order_tol_extra = False
            else:
                order_tol_extra = False

            order_tol_match = superset_match or order_tol_extra

            # Monotone invariant guard
            assert order_tol_match >= superset_match, (
                f"order_tolerant monotone violation: superset={superset_match} "
                f"order_tol={order_tol_match} question={question!r}"
            )

            if order_tol_match:
                order_tolerant_superset_correct += 1
                bucket_stats[bucket]["order_tolerant_superset_correct"] += 1

            # Lenient (column-count FN recovery — upper bound)
            lenient_match = superset_match or compare_results_lenient(
                gold_rows, pred_rows, order_sens
            )
            if lenient_match:
                lenient_correct += 1
                bucket_stats[bucket]["lenient_correct"] += 1

        else:
            logger.debug("Pred SQL error for question %r: %s", question, pred_err)

    overall_accuracy = correct / total if total > 0 else 0.0
    syntactic_valid_rate = valid / total if total > 0 else 0.0
    nonempty_gold_accuracy = (
        nonempty_gold_correct / nonempty_gold_total if nonempty_gold_total > 0 else 0.0
    )
    superset_accuracy = superset_correct / total if total > 0 else 0.0
    id_tolerant_superset_accuracy = (
        id_tolerant_superset_correct / total if total > 0 else 0.0
    )
    order_tolerant_superset_accuracy = (
        order_tolerant_superset_correct / total if total > 0 else 0.0
    )
    lenient_accuracy = lenient_correct / total if total > 0 else 0.0

    per_bucket = {}
    for bkt, stats in bucket_stats.items():
        n = stats["total"]
        ng = stats["nonempty_gold_total"]
        per_bucket[bkt] = {
            "accuracy": stats["correct"] / n if n > 0 else 0.0,
            "syntactic_valid_rate": stats["valid"] / n if n > 0 else 0.0,
            "total": n,
            "nonempty_gold_accuracy": (
                stats["nonempty_gold_correct"] / ng if ng > 0 else 0.0
            ),
            "nonempty_gold_total": ng,
            "n_empty_gold": stats["n_empty_gold"],
            "superset_accuracy": stats["superset_correct"] / n if n > 0 else 0.0,
            "id_tolerant_superset_accuracy": (
                stats["id_tolerant_superset_correct"] / n if n > 0 else 0.0
            ),
            "order_tolerant_superset_accuracy": (
                stats["order_tolerant_superset_correct"] / n if n > 0 else 0.0
            ),
            "lenient_accuracy": stats["lenient_correct"] / n if n > 0 else 0.0,
        }

    return {
        "overall_accuracy": overall_accuracy,
        "syntactic_valid_rate": syntactic_valid_rate,
        "nonempty_gold_accuracy": nonempty_gold_accuracy,
        "superset_accuracy": superset_accuracy,
        "id_tolerant_superset_accuracy": id_tolerant_superset_accuracy,
        "order_tolerant_superset_accuracy": order_tolerant_superset_accuracy,
        "lenient_accuracy": lenient_accuracy,
        "n_empty_gold": n_empty_gold,
        "nonempty_gold_total": nonempty_gold_total,
        "per_bucket": per_bucket,
        "total": total,
        "correct": correct,
        "valid": valid,
        "superset_correct": superset_correct,
        "id_tolerant_superset_correct": id_tolerant_superset_correct,
        "order_tolerant_superset_correct": order_tolerant_superset_correct,
        "lenient_correct": lenient_correct,
        "nonempty_gold_correct": nonempty_gold_correct,
    }
