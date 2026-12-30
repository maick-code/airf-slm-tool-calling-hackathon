"""Official exact-match scoring and error analysis for tool-calling predictions.

Scoring follows the benchmark rules from ``data/README.md``:

- text comparison ignores case, punctuation and extra spaces;
- numbers are compared as numbers (``5000`` matches ``5000.0``, ``"5000"`` does not);
- a parameter left out counts as ``null``, and ``null`` parameters are dropped;
- a one-call list is equivalent to the call object itself;
- multi-call answers must match in the requested order.

Pure Python: no ML dependency is required.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data_loader import answer_from_training_row, read_jsonl

ERROR_TYPES = (
    "invalid_format",
    "wrong_call_count",
    "wrong_tool",
    "missed_value",
    "invented_value",
    "wrong_value",
)


def normalise(value: Any) -> Any:
    """Normalise one parameter value the same way as the official starter scorer."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", value.lower())).strip()
    return value


def calls_of(answer: Any) -> list[Mapping[str, Any]] | None:
    """Return the answer as a list of call mappings, or ``None`` if malformed."""
    if isinstance(answer, Mapping):
        if "tool_calls" in answer and "tool" not in answer:
            raw = answer["tool_calls"]
            calls = raw if isinstance(raw, list) else None
        else:
            calls = [answer]
    elif isinstance(answer, list):
        calls = answer
    else:
        return None
    if not calls or not all(isinstance(call, Mapping) for call in calls):
        return None
    return list(calls)


def canonical(answer: Any) -> tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] | None:
    """Comparable form of an answer, or ``None`` when it is malformed."""
    calls = calls_of(answer)
    if calls is None:
        return None
    canonical_calls: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
    for call in calls:
        tool = call.get("tool")
        if not isinstance(tool, str):
            return None
        parameters = call.get("parameters")
        if parameters is None:
            parameters = {}
        if not isinstance(parameters, Mapping):
            return None
        normalised = tuple(
            sorted((str(key), normalise(value)) for key, value in parameters.items() if value is not None)
        )
        canonical_calls.append((tool, normalised))
    return tuple(canonical_calls)


def exact_match(prediction: Any, reference: Any) -> bool:
    """Return ``True`` when ``prediction`` exactly matches ``reference``."""
    pred = canonical(prediction)
    ref = canonical(reference)
    return pred is not None and ref is not None and pred == ref


def classify_error(prediction: Any, reference: Any) -> str | None:
    """Return ``None`` for a match, otherwise the first differing error category."""
    if exact_match(prediction, reference):
        return None
    pred_calls = calls_of(prediction)
    if pred_calls is None:
        return "invalid_format"
    for call in pred_calls:
        if not isinstance(call.get("tool"), str):
            return "invalid_format"
        parameters = call.get("parameters")
        if parameters is not None and not isinstance(parameters, Mapping):
            return "invalid_format"

    ref_calls = calls_of(reference)
    if ref_calls is None:
        raise ValueError("reference answer is malformed")
    if len(pred_calls) != len(ref_calls):
        return "wrong_call_count"
    if [call.get("tool") for call in pred_calls] != [call.get("tool") for call in ref_calls]:
        return "wrong_tool"

    for pred_call, ref_call in zip(pred_calls, ref_calls):
        pred_params = pred_call.get("parameters") or {}
        ref_params = ref_call.get("parameters") or {}
        for key in sorted(set(pred_params) | set(ref_params)):
            p_value = pred_params.get(key)
            r_value = ref_params.get(key)
            if normalise(p_value) == normalise(r_value):
                continue
            if p_value is None:
                return "missed_value"
            if r_value is None:
                return "invented_value"
            return "wrong_value"
    return "wrong_value"  # defensive; canonical mismatch implies a parameter mismatch


def _rates(buckets: Mapping[str, list[int]]) -> dict[str, dict[str, Any]]:
    rates: dict[str, dict[str, Any]] = {}
    for key in sorted(buckets):
        correct, total = buckets[key]
        rates[key] = {"n": total, "correct": correct, "accuracy": correct / total if total else 0.0}
    return rates


def analyze_predictions(
    rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute exact-match metrics and per-example diagnostics.

    ``rows`` must be labelled (train format, or contain an ``"answer"`` key).
    ``predictions`` maps ``str(row["id"])`` to a prediction answer.
    """
    groups: dict[str, defaultdict[str, list[int]]] = {
        name: defaultdict(lambda: [0, 0])
        for name in ("category", "country", "style", "kind", "tool", "n_calls")
    }
    errors: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    n_correct = 0
    n_valid = 0
    n_tool_sequence = 0

    for row in rows:
        row_id = str(row["id"])
        reference = row["answer"] if "answer" in row else answer_from_training_row(row)
        prediction = predictions.get(row_id)
        correct = exact_match(prediction, reference)
        valid = canonical(prediction) is not None
        pred_calls = calls_of(prediction)
        ref_calls = calls_of(reference)
        tool_sequence_ok = (
            pred_calls is not None
            and ref_calls is not None
            and [call.get("tool") for call in pred_calls]
            == [call.get("tool") for call in ref_calls]
        )

        n_correct += int(correct)
        n_valid += int(valid)
        n_tool_sequence += int(tool_sequence_ok)
        error_type = None
        if not correct:
            error_type = classify_error(prediction, reference)
            errors[error_type] += 1

        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        keys = {
            "category": str(meta.get("category", "unknown")),
            "country": str(meta.get("country", "unknown")),
            "style": str(meta.get("style", "unknown")),
            "kind": str(meta.get("kind", "unknown")),
            "tool": str(ref_calls[0]["tool"]) if ref_calls else "unknown",
            "n_calls": str(len(ref_calls)) if ref_calls else "0",
        }
        for name, value in keys.items():
            bucket = groups[name][value]
            bucket[0] += int(correct)
            bucket[1] += 1

        details.append(
            {
                "id": row_id,
                "request": row.get("request"),
                "expected": reference,
                "predicted": prediction,
                "correct": bool(correct),
                "error_type": error_type,
            }
        )

    n = len(details)
    metrics: dict[str, Any] = {
        "n": n,
        "n_correct": n_correct,
        "overall": n_correct / n if n else 0.0,
        "valid_format_fraction": n_valid / n if n else 0.0,
        "tool_sequence_accuracy": n_tool_sequence / n if n else 0.0,
        "by_category": _rates(groups["category"]),
        "by_country": _rates(groups["country"]),
        "by_style": _rates(groups["style"]),
        "by_kind": _rates(groups["kind"]),
        "by_tool": _rates(groups["tool"]),
        "by_n_calls": _rates(groups["n_calls"]),
        "error_breakdown": dict(sorted(errors.items())),
    }
    return metrics, details


def score_predictions(
    rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Any],
) -> dict[str, Any]:
    """Return only the exact-match metrics (see :func:`analyze_predictions`)."""
    metrics, _details = analyze_predictions(rows, predictions)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exact-match scoring for tool-calling predictions.")
    parser.add_argument("--rows", required=True, help="Labelled JSONL rows (answer fields required).")
    parser.add_argument("--predictions", required=True, help="JSON mapping id -> predicted answer.")
    parser.add_argument("--output", help="Optional path to write the metrics JSON.")
    args = parser.parse_args(argv)

    rows = read_jsonl(args.rows)
    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    metrics = score_predictions(rows, predictions)
    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
