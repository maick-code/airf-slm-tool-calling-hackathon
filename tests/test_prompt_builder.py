import json

import pytest

from src.prompt_builder import (
    RULES,
    build_chat_prompt,
    build_messages,
    target_answer,
    target_text,
)


class RecordingTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        self.last_call = (messages, tokenize, add_generation_prompt)
        return "RENDERED"


def test_structured_messages_include_only_offered_tools(schemas):
    row = {
        "id": "train-1",
        "request": "Buy 1,000 naira airtime for 08031234567 on Airtel.",
        "tools": ["buy_airtime", "buy_data", "send_money", "check_balance"],
    }
    messages = build_messages(row, schemas, style="structured")
    assert [m["role"] for m in messages] == ["system", "user"]
    system = messages[0]["content"]
    assert RULES in system
    assert "- buy_airtime:" in system
    assert "- send_money:" in system
    assert "- get_weather:" not in system
    assert "phone: string" in system and "amount: number" in system
    assert messages[1]["content"] == row["request"]


def test_minimal_style_is_valid_and_shorter(schemas):
    row = {
        "id": "train-1",
        "request": "Check my balance.",
        "tools": ["check_balance", "send_money", "buy_airtime", "buy_data"],
    }
    structured = build_messages(row, schemas, style="structured")
    minimal = build_messages(row, schemas, style="minimal")
    assert len(minimal[0]["content"]) < len(structured[0]["content"])
    assert "- check_balance:" in minimal[0]["content"]
    assert "get_weather" not in minimal[0]["content"]


def test_unknown_style_raises(schemas):
    row = {"id": "train-1", "request": "Hi", "tools": ["check_balance", "send_money", "buy_airtime", "buy_data"]}
    with pytest.raises(ValueError, match="Unknown prompt style"):
        build_messages(row, schemas, style="chain-of-thought")


def test_unknown_offered_tool_raises(schemas):
    row = {"id": "train-1", "request": "Hi", "tools": ["not_a_tool", "send_money", "buy_airtime", "buy_data"]}
    with pytest.raises(KeyError, match="Unknown tool"):
        build_messages(row, schemas)


def test_target_text_single_call_is_object():
    row = {
        "id": "train-1",
        "tool": "send_money",
        "parameters": {"recipient": "Tunde", "amount": 5000, "currency": "NGN", "provider": "MTN MoMo"},
    }
    answer = json.loads(target_text(row))
    assert isinstance(answer, dict)
    assert answer == {"tool": "send_money", "parameters": row["parameters"]}
    assert " " not in target_text(row).replace("Tunde", "").replace("MTN MoMo", "")


def test_target_text_multi_call_preserves_order():
    row = {
        "id": "train-2",
        "tool_calls": [
            {"tool": "check_balance", "parameters": {"provider": "M-Pesa"}},
            {"tool": "send_money", "parameters": {"recipient": "Otieno", "amount": 500, "currency": "KES", "provider": "M-Pesa"}},
        ],
    }
    answer = json.loads(target_text(row))
    assert [call["tool"] for call in answer] == ["check_balance", "send_money"]
    assert target_answer(row) == row["tool_calls"]


def test_target_answer_rejects_rows_without_answer():
    with pytest.raises(ValueError, match="no answer fields"):
        target_answer({"id": "dev-1", "request": "Hi", "tools": []})


def test_build_chat_prompt_delegates_to_tokenizer(schemas):
    tokenizer = RecordingTokenizer()
    row = {"id": "train-1", "request": "Check my balance.", "tools": ["check_balance", "send_money", "buy_airtime", "buy_data"]}
    prompt = build_chat_prompt(tokenizer, row, schemas, style="minimal")
    assert prompt == "RENDERED"
    messages, tokenize, add_generation_prompt = tokenizer.last_call
    assert tokenize is False and add_generation_prompt is True
    assert messages[1]["content"] == row["request"]
