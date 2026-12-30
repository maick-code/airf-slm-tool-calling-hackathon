import pytest

from src.evaluate import (
    analyze_predictions,
    canonical,
    classify_error,
    exact_match,
    normalise,
    score_predictions,
)

REF_SEND = {
    "tool": "send_money",
    "parameters": {"recipient": "Tunde", "amount": 5000, "currency": "NGN", "provider": "MTN MoMo"},
}


def test_normalise_text_and_numbers():
    assert normalise("M-Pesa") == "mpesa"
    assert normalise("m-pesa") == normalise("M-Pesa")
    assert normalise("  Maize   price ") == "maize price"
    assert normalise(5000) == 5000.0
    assert normalise(5000.0) == 5000.0
    assert isinstance(normalise(5000), float)


def test_exact_match_text_rules_and_types():
    assert exact_match(
        {"tool": "check_balance", "parameters": {"provider": "m-pesa"}},
        {"tool": "check_balance", "parameters": {"provider": "M-Pesa"}},
    )
    assert exact_match(
        {"tool": "send_money", "parameters": {"recipient": " Tunde ", "amount": 5000.0, "currency": "NGN", "provider": "MTN MoMo"}},
        REF_SEND,
    )
    assert not exact_match(
        {"tool": "send_money", "parameters": {"recipient": "Tunde", "amount": "5000", "currency": "NGN", "provider": "MTN MoMo"}},
        REF_SEND,
    )


def test_null_and_missing_parameters_are_equivalent():
    reference = {
        "tool": "send_money",
        "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN", "provider": None},
    }
    omitted = {"tool": "send_money", "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN"}}
    explicit_null = {"tool": "send_money", "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN", "provider": None}}
    assert exact_match(omitted, reference)
    assert exact_match(explicit_null, reference)
    assert not exact_match(
        {"tool": "send_money", "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN", "provider": "MTN MoMo"}},
        reference,
    )


def test_single_call_list_equals_object_and_multi_call_order_matters():
    ref_multi = [
        {"tool": "check_balance", "parameters": {"provider": "M-Pesa"}},
        {"tool": "send_money", "parameters": {"recipient": "Otieno", "amount": 500, "currency": "KES", "provider": "M-Pesa"}},
    ]
    assert exact_match([REF_SEND], REF_SEND)
    assert exact_match(ref_multi, ref_multi)
    assert not exact_match(list(reversed(ref_multi)), ref_multi)


def test_canonical_rejects_malformed_answers():
    assert canonical(None) is None
    assert canonical("not json") is None
    assert canonical([]) is None
    assert canonical([{"parameters": {}}]) is None
    assert canonical({"tool": "check_balance", "parameters": "not-a-mapping"}) is None


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        (REF_SEND, None),
        (None, "invalid_format"),
        ({"parameters": {}}, "invalid_format"),
        ("garbage", "invalid_format"),
        ([REF_SEND, REF_SEND], "wrong_call_count"),
        ({"tool": "check_balance", "parameters": {"provider": "MTN MoMo"}}, "wrong_tool"),
        ({**REF_SEND, "parameters": {**REF_SEND["parameters"], "provider": None}}, "missed_value"),
        ({**REF_SEND, "parameters": {**REF_SEND["parameters"], "provider": "Airtel Money"}}, "wrong_value"),
        ({**REF_SEND, "parameters": {**REF_SEND["parameters"], "amount": 500}}, "wrong_value"),
    ],
)
def test_classify_error_categories(prediction, expected):
    assert classify_error(prediction, REF_SEND) == expected


def test_invented_value_is_distinct_from_wrong_value():
    reference = {"tool": "send_money", "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN", "provider": None}}
    predicted = {"tool": "send_money", "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN", "provider": "MTN MoMo"}}
    assert classify_error(predicted, reference) == "invented_value"


def test_analyze_predictions_aggregates_metrics_and_details(sample_train_rows):
    predictions = {
        "train-1": {
            "tool": "send_money",
            "parameters": {"recipient": "Tunde", "amount": 2000, "currency": "NGN", "provider": None},
        },
        "train-2": [
            {"tool": "check_balance", "parameters": {"provider": "M-Pesa"}},
            {"tool": "send_money", "parameters": {"recipient": "Otieno", "amount": 500, "currency": "KES", "provider": "M-Pesa"}},
        ],
        # train-3 missing -> counted as invalid_format
    }
    metrics, details = analyze_predictions(sample_train_rows, predictions)
    assert metrics["n"] == 3
    assert metrics["n_correct"] == 2
    assert metrics["overall"] == pytest.approx(2 / 3)
    assert metrics["valid_format_fraction"] == pytest.approx(2 / 3)
    assert metrics["tool_sequence_accuracy"] == pytest.approx(2 / 3)
    assert metrics["error_breakdown"] == {"invalid_format": 1}
    assert metrics["by_category"]["missing_info"]["accuracy"] == 1.0
    assert metrics["by_category"]["single"]["accuracy"] == 0.0
    assert metrics["by_tool"]["get_crop_price"]["correct"] == 0
    assert metrics["by_n_calls"]["2"]["accuracy"] == 1.0
    assert len(details) == 3
    assert details[2]["error_type"] == "invalid_format"
    assert details[2]["predicted"] is None


def test_score_predictions_returns_metrics_only(sample_train_rows):
    predictions = {"train-1": sample_train_rows[0]["parameters"]}  # wrong shape on purpose
    metrics = score_predictions(sample_train_rows, predictions)
    assert "overall" in metrics and "details" not in metrics
