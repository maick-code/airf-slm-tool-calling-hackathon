import copy

import pytest

from src.data_loader import (
    answer_from_training_row,
    dataset_summary,
    load_dev,
    load_tools,
    load_train,
    read_jsonl,
    split_validation,
    validate_evaluation_rows,
    validate_training_rows,
)
from tests.conftest import DATA_DIR


def test_load_tools_real_schema():
    schemas = load_tools(DATA_DIR / "tools.json")
    assert len(schemas) == 10
    assert schemas["send_money"]["parameters"] == {
        "recipient": "string",
        "amount": "number",
        "currency": "string",
        "provider": "string",
    }


def test_read_jsonl_skips_blank_lines_and_reports_bad_json(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text('{"id": "1"}\n\n{"id": "2"}\n', encoding="utf-8")
    assert [row["id"] for row in read_jsonl(good)] == ["1", "2"]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id":\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        read_jsonl(bad)


def test_real_official_dataset_validates():
    schemas = load_tools(DATA_DIR / "tools.json")
    train = load_train(DATA_DIR / "train.jsonl", schemas)
    dev = load_dev(DATA_DIR / "dev.jsonl", schemas)
    assert len(train) == 15_000
    assert len(dev) == 2_000
    assert not ({"tool", "parameters", "tool_calls"} & set(dev[0]))


def test_answer_from_training_row_collapses_single_call_list():
    row = {
        "id": "train-1",
        "tool_calls": [{"tool": "check_balance", "parameters": {"provider": None}}],
    }
    assert answer_from_training_row(row) == {
        "tool": "check_balance",
        "parameters": {"provider": None},
    }


def test_validate_training_rows_accepts_fixture(sample_train_rows, schemas):
    validate_training_rows(sample_train_rows, schemas)


def test_validation_rejects_duplicate_ids(sample_train_rows, schemas):
    rows = copy.deepcopy(sample_train_rows)
    rows[1]["id"] = rows[0]["id"]
    with pytest.raises(ValueError, match="duplicate id"):
        validate_training_rows(rows, schemas)


def test_validation_rejects_unoffered_tool(sample_train_rows, schemas):
    rows = copy.deepcopy(sample_train_rows)
    rows[0]["tool"] = "get_weather"
    with pytest.raises(ValueError, match="not offered"):
        validate_training_rows(rows, schemas)


def test_validation_rejects_missing_parameter_key(sample_train_rows, schemas):
    rows = copy.deepcopy(sample_train_rows)
    del rows[0]["parameters"]["provider"]
    with pytest.raises(ValueError, match="must match schema keys"):
        validate_training_rows(rows, schemas)


def test_validation_rejects_wrong_parameter_type(sample_train_rows, schemas):
    rows = copy.deepcopy(sample_train_rows)
    rows[0]["parameters"]["amount"] = "2000"
    with pytest.raises(ValueError, match="finite number"):
        validate_training_rows(rows, schemas)


def test_validation_rejects_both_answer_formats(sample_train_rows, schemas):
    rows = copy.deepcopy(sample_train_rows)
    rows[0]["tool_calls"] = [{"tool": "send_money", "parameters": rows[0]["parameters"]}]
    with pytest.raises(ValueError, match="exactly one"):
        validate_training_rows(rows, schemas)


def test_validation_rejects_empty_request(sample_train_rows, schemas):
    rows = copy.deepcopy(sample_train_rows)
    rows[0]["request"] = "   "
    with pytest.raises(ValueError, match="missing 'request'"):
        validate_training_rows(rows, schemas)


def test_validate_evaluation_rows_rejects_label_leak(schemas):
    row = {
        "id": "dev-1",
        "request": "Will it rain in Kumasi tomorrow?",
        "tools": ["get_weather", "get_crop_price", "convert_currency", "set_reminder"],
        "tool": "get_weather",
    }
    with pytest.raises(ValueError, match="must not contain labels"):
        validate_evaluation_rows([row], schemas)


def test_split_validation_is_stratified_and_deterministic(schemas):
    rows = []
    categories = ["single", "missing_info", "multiple"]
    for index in range(30):
        rows.append(
            {
                "id": f"train-{index}",
                "request": "Check my balance.",
                "tools": ["check_balance", "send_money", "buy_airtime", "buy_data"],
                "tool": "check_balance",
                "parameters": {"provider": "M-Pesa"},
                "meta": {"category": categories[index % 3]},
            }
        )
    train_pool, validation = split_validation(rows, per_category=3, seed=7)
    assert len(validation) == 9
    assert len(train_pool) == 21
    assert {row["meta"]["category"] for row in validation} == set(categories)
    for category in categories:
        assert sum(row["meta"]["category"] == category for row in validation) == 3
    assert not ({row["id"] for row in validation} & {row["id"] for row in train_pool})

    again_pool, again_validation = split_validation(rows, per_category=3, seed=7)
    assert [row["id"] for row in again_validation] == [row["id"] for row in validation]
    assert [row["id"] for row in again_pool] == [row["id"] for row in train_pool]


def test_split_validation_rejects_non_positive_per_category(sample_train_rows):
    with pytest.raises(ValueError, match="positive integer"):
        split_validation(sample_train_rows, per_category=0)


def test_dataset_summary_counts(sample_train_rows):
    summary = dataset_summary(sample_train_rows)
    assert summary["n_train"] == 3
    assert summary["n_rows_with_meta"] == 3
    assert summary["categories"] == {"missing_info": 1, "multiple": 1, "single": 1}
    assert summary["tool_calls"]["send_money"] == 2
    assert summary["tool_calls"]["check_balance"] == 1
    assert summary["null_parameters"] == {"send_money.provider": 1}
    assert summary["calls_per_example"] == {"1": 2, "2": 1}
