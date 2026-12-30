"""Dataset loading, validation and split utilities for the tool-calling benchmark.

This module only uses the Python standard library, so it can be imported from
notebooks, scripts and the test suite without installing torch or transformers.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

MIN_TOOLS_PER_EXAMPLE = 4
MAX_TOOLS_PER_EXAMPLE = 6
LABEL_KEYS = frozenset({"tool", "parameters", "tool_calls"})


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines and reporting the failing line."""
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(obj)
    return rows


def load_tools(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load ``tools.json`` and return an ordered mapping ``name -> schema``."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected a non-empty JSON list of tool schemas")

    schemas: dict[str, dict[str, Any]] = {}
    for index, tool in enumerate(raw):
        if not isinstance(tool, Mapping):
            raise ValueError(f"{path}: tool #{index} must be an object")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}: tool #{index} has no valid 'name'")
        if name in schemas:
            raise ValueError(f"{path}: duplicate tool {name!r}")
        parameters = tool.get("parameters")
        if not isinstance(parameters, Mapping) or not parameters:
            raise ValueError(f"{path}: tool {name!r} must declare parameters")
        for param, value_type in parameters.items():
            if value_type not in {"string", "number"}:
                raise ValueError(
                    f"{path}: tool {name!r} parameter {param!r} has unsupported type {value_type!r}"
                )
        schemas[name] = dict(tool)
    return schemas


def answer_from_training_row(row: Mapping[str, Any]) -> Any:
    """Return the benchmark answer of a labelled row.

    A one-call answer is returned as a single object; a multi-call answer is
    returned as an ordered list of call objects.
    """
    row_id = row.get("id", "<unknown>")
    if "tool_calls" in row:
        calls = row["tool_calls"]
        if not isinstance(calls, list) or not calls:
            raise ValueError(f"{row_id}: 'tool_calls' must be a non-empty list")
        return calls[0] if len(calls) == 1 else list(calls)
    if "tool" in row and "parameters" in row:
        return {"tool": row["tool"], "parameters": row["parameters"]}
    raise ValueError(f"{row_id}: no answer fields ('tool_calls' or 'tool'+'parameters')")


def _validate_common(row: Any, index: int, schemas: Mapping[str, Any]) -> str:
    if not isinstance(row, Mapping):
        raise ValueError(f"row {index}: expected an object")
    row_id = row.get("id")
    if not isinstance(row_id, str) or not row_id:
        raise ValueError(f"row {index}: missing string 'id'")
    request = row.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ValueError(f"{row_id}: missing 'request'")
    tools = row.get("tools")
    if not isinstance(tools, list) or not all(isinstance(tool, str) for tool in tools):
        raise ValueError(f"{row_id}: 'tools' must be a list of tool names")
    if not MIN_TOOLS_PER_EXAMPLE <= len(tools) <= MAX_TOOLS_PER_EXAMPLE:
        raise ValueError(
            f"{row_id}: expected {MIN_TOOLS_PER_EXAMPLE}-{MAX_TOOLS_PER_EXAMPLE} offered tools, got {len(tools)}"
        )
    if len(set(tools)) != len(tools):
        raise ValueError(f"{row_id}: duplicate offered tools")
    unknown = [tool for tool in tools if tool not in schemas]
    if unknown:
        raise ValueError(f"{row_id}: unknown offered tool(s) {unknown}")
    return row_id


def _validate_call(call: Any, row: Mapping[str, Any], schemas: Mapping[str, Any]) -> None:
    row_id = row["id"]
    if not isinstance(call, Mapping):
        raise ValueError(f"{row_id}: each call must be an object")
    name = call.get("tool")
    if name not in row["tools"] or name not in schemas:
        raise ValueError(f"{row_id}: tool {name!r} is not offered in this example")
    parameters = call.get("parameters")
    if not isinstance(parameters, Mapping):
        raise ValueError(f"{row_id}: parameters for {name!r} must be an object")
    schema = schemas[name]["parameters"]
    if set(parameters) != set(schema):
        raise ValueError(
            f"{row_id}: parameters for {name!r} must match schema keys {sorted(schema)}"
        )
    for key, value_type in schema.items():
        value = parameters[key]
        if value is None:
            continue
        if value_type == "number":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"{row_id}: parameter {key!r} of {name!r} must be a finite number or null"
                )
        elif value_type == "string" and not isinstance(value, str):
            raise ValueError(
                f"{row_id}: parameter {key!r} of {name!r} must be a string or null"
            )


def validate_training_rows(
    rows: Sequence[Mapping[str, Any]], schemas: Mapping[str, Any]
) -> None:
    """Raise ``ValueError`` on the first malformed or inconsistent training row."""
    seen: set[str] = set()
    for index, row in enumerate(rows):
        row_id = _validate_common(row, index, schemas)
        if row_id in seen:
            raise ValueError(f"duplicate id {row_id!r}")
        seen.add(row_id)

        has_calls = "tool_calls" in row
        has_pair = "tool" in row or "parameters" in row
        if has_calls == has_pair:
            raise ValueError(
                f"{row_id}: exactly one of 'tool_calls' or 'tool'+'parameters' is required"
            )
        if has_calls:
            calls = row["tool_calls"]
            if not isinstance(calls, list) or not calls:
                raise ValueError(f"{row_id}: 'tool_calls' must be a non-empty list")
            for call in calls:
                _validate_call(call, row, schemas)
        else:
            if "tool" not in row or "parameters" not in row:
                raise ValueError(
                    f"{row_id}: both 'tool' and 'parameters' are required together"
                )
            _validate_call({"tool": row["tool"], "parameters": row["parameters"]}, row, schemas)


def validate_evaluation_rows(
    rows: Sequence[Mapping[str, Any]], schemas: Mapping[str, Any]
) -> None:
    """Validate unlabelled rows (dev/test) and reject leaked label fields."""
    seen: set[str] = set()
    for index, row in enumerate(rows):
        row_id = _validate_common(row, index, schemas)
        if row_id in seen:
            raise ValueError(f"duplicate id {row_id!r}")
        seen.add(row_id)
        leaked = sorted(LABEL_KEYS & set(row))
        if leaked:
            raise ValueError(f"{row_id}: evaluation rows must not contain labels ({leaked})")


def load_train(path: str | Path, schemas: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Load and validate labelled training rows."""
    rows = read_jsonl(path)
    validate_training_rows(rows, schemas)
    return rows


def load_dev(path: str | Path, schemas: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Load and validate unlabelled dev/test rows."""
    rows = read_jsonl(path)
    validate_evaluation_rows(rows, schemas)
    return rows


def split_validation(
    rows: Sequence[Mapping[str, Any]],
    per_category: int = 100,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out a stratified, deterministic validation split from training rows.

    Returns ``(train_pool, validation)``. Both lists keep the original dataset
    order. Rows whose ``meta.category`` is missing are grouped under
    ``"unknown"``.
    """
    if not isinstance(per_category, int) or isinstance(per_category, bool) or per_category < 1:
        raise ValueError("per_category must be a positive integer")

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        meta = row.get("meta")
        category = meta.get("category", "unknown") if isinstance(meta, Mapping) else "unknown"
        by_category[str(category)].append(dict(row))

    rng = random.Random(seed)
    held_ids: set[str] = set()
    for category in sorted(by_category):
        group = by_category[category]
        picked = rng.sample(group, min(per_category, len(group)))
        held_ids.update(str(row["id"]) for row in picked)

    train_pool = [dict(row) for row in rows if str(row["id"]) not in held_ids]
    validation = [dict(row) for row in rows if str(row["id"]) in held_ids]
    return train_pool, validation


def dataset_summary(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics for the training (and optionally dev) rows."""
    categories: Counter[str] = Counter()
    countries: Counter[str] = Counter()
    styles: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    null_params: Counter[str] = Counter()
    calls_per_example: Counter[str] = Counter()
    tools_per_example: Counter[str] = Counter()
    rows_with_meta = 0

    for row in train_rows:
        tools_per_example[str(len(row.get("tools", [])))] += 1
        answer = answer_from_training_row(row)
        calls = answer if isinstance(answer, list) else [answer]
        calls_per_example[str(len(calls))] += 1
        for call in calls:
            tools[str(call["tool"])] += 1
            for key, value in call.get("parameters", {}).items():
                if value is None:
                    null_params[f"{call['tool']}.{key}"] += 1
        meta = row.get("meta")
        if isinstance(meta, Mapping):
            rows_with_meta += 1
            categories[str(meta.get("category"))] += 1
            countries[str(meta.get("country"))] += 1
            styles[str(meta.get("style"))] += 1
            kinds[str(meta.get("kind"))] += 1

    summary: dict[str, Any] = {
        "n_train": len(train_rows),
        "n_rows_with_meta": rows_with_meta,
        "categories": dict(sorted(categories.items())),
        "countries": dict(sorted(countries.items())),
        "styles": dict(sorted(styles.items())),
        "kinds": dict(sorted(kinds.items())),
        "tool_calls": dict(sorted(tools.items())),
        "null_parameters": dict(sorted(null_params.items())),
        "calls_per_example": dict(sorted(calls_per_example.items())),
        "tools_per_example": dict(sorted(tools_per_example.items())),
    }
    if dev_rows is not None:
        summary["n_dev"] = len(dev_rows)
        summary["dev_tools_per_example"] = dict(
            sorted(Counter(str(len(row.get("tools", []))) for row in dev_rows).items())
        )
    return summary
