"""Prompt construction and target serialisation for the tool-calling task.

Two prompt styles are supported so that the report can include a prompt-style
ablation:

- ``structured``: the detailed extraction rules used for QLoRA fine-tuning.
- ``minimal``: a short instruction used as a prompt-only baseline.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

STYLES = ("structured", "minimal")

RULES = """You convert an English request into tool calls. Use only tools listed for this request.
Output JSON only, with no markdown or explanation. Return one call object for one action;
return a JSON array of call objects in the order requested for multiple actions. Every call
has exactly two keys: "tool" (the tool name as a string) and "parameters" (an object). Include
every parameter in the selected tool's schema. Use JSON null whenever the request does not explicitly state a value. Never infer a
value from the country, city, name, provider, context, or a default. Do not add parameters.

Extraction rules:
- Keep names, places, crops, providers, networks, and reminder tasks as written, except for
  the required formats below. Drop titles/relationship words from a person's name.
- Use the most specific place for each action. A market name omits the word "market".
- Amounts are JSON numbers without currency (5k = 5000; 1.5 million = 1500000); words for numbers
  are also amounts. For airtime/data, amount is money spent, not a bundle size. Keep phone/meter numbers as strings, remove spaces
  and hyphens, and keep a leading plus sign.
- For send_money and buy_electricity_token, currency is an ISO code only when the currency is
  written with the amount; otherwise currency is null. Never infer it from location or provider.
  Currency words/symbols (case-insensitive) map as follows: naira/₦/N = NGN; Ghana cedi/GH₵/GHC = GHS;
  Kenyan shilling/KSh/bob = KES; Ugandan shilling/USh = UGX; Tanzanian shilling/TSh = TZS;
  Rwandan franc/Frw = RWF; rand/R = ZAR; Zambian kwacha/K = ZMW; birr = ETB;
  dollar/$ = USD; euro/€ = EUR; pound/£ = GBP. For convert_currency, from_currency is the
  money owned and to_currency the requested money; both must be named. A rate request may
  have a null amount.
- For reminders, keep the task wording but remove the reminder phrase and date/time. Dates use
  today, tomorrow, lowercase weekday, or D Month; times use 24-hour HH:MM. Morning alone is
  not a time. Keep actions in request order; propagate a shared value only to actions it applies to.
- Greetings and background information are not parameter values.
"""

MINIMAL_INSTRUCTION = (
    "Reply with a JSON list of the tool calls for the request, with null for values not given.\n"
)


def _offered_tool_lines(row: Mapping[str, Any], schemas: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for name in row["tools"]:
        if name not in schemas:
            raise KeyError(f"Unknown tool {name!r} in row {row.get('id', '<unknown>')}")
        schema = schemas[name]
        params = ", ".join(f"{key}: {value_type}" for key, value_type in schema["parameters"].items())
        lines.append(f"- {name}: {schema['description']} Parameters: {params}")
    return lines


def build_messages(
    row: Mapping[str, Any],
    schemas: Mapping[str, Any],
    style: str = "structured",
) -> list[dict[str, str]]:
    """Build the system/user chat messages for one request."""
    if style not in STYLES:
        raise ValueError(f"Unknown prompt style {style!r}; expected one of {STYLES}")
    offered = "\n".join(_offered_tool_lines(row, schemas))
    if style == "structured":
        system = RULES + "\nAvailable tools for this request:\n" + offered
    else:
        system = (
            MINIMAL_INSTRUCTION
            + "Use only these tools; include every parameter of the chosen tool:\n"
            + offered
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": row["request"]},
    ]


def build_chat_prompt(
    tokenizer: Any,
    row: Mapping[str, Any],
    schemas: Mapping[str, Any],
    style: str = "structured",
) -> str:
    """Render :func:`build_messages` with the tokenizer's chat template."""
    messages = build_messages(row, schemas, style=style)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def target_answer(row: Mapping[str, Any]) -> Any:
    """Serialisable gold answer: one call object, or an ordered list of calls."""
    if "tool_calls" in row:
        calls = row["tool_calls"]
    elif "tool" in row and "parameters" in row:
        calls = [{"tool": row["tool"], "parameters": row["parameters"]}]
    else:
        raise ValueError(f"Row {row.get('id', '<unknown>')} has no answer fields")
    if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes)) or not calls:
        raise ValueError(f"Row {row.get('id', '<unknown>')} has an empty answer")
    return calls[0] if len(calls) == 1 else list(calls)


def target_text(row: Mapping[str, Any], compact: bool = True) -> str:
    """JSON string used as the assistant target during supervised fine-tuning."""
    separators = (",", ":") if compact else None
    return json.dumps(target_answer(row), ensure_ascii=False, separators=separators)
