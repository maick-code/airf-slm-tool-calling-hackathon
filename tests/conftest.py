from pathlib import Path

import pytest

from src.data_loader import load_tools

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(scope="session")
def schemas():
    return load_tools(DATA_DIR / "tools.json")


@pytest.fixture
def sample_train_rows():
    return [
        {
            "id": "train-1",
            "request": "Send 2,000 naira to Tunde.",
            "tools": ["send_money", "check_balance", "buy_airtime", "convert_currency"],
            "tool": "send_money",
            "parameters": {
                "recipient": "Tunde",
                "amount": 2000,
                "currency": "NGN",
                "provider": None,
            },
            "meta": {
                "category": "missing_info",
                "country": "NG",
                "style": "formal",
                "kind": "missing_1",
            },
        },
        {
            "id": "train-2",
            "request": "Check my M-Pesa balance, then send 500 bob to Otieno.",
            "tools": ["check_balance", "send_money", "buy_airtime", "buy_data"],
            "tool_calls": [
                {"tool": "check_balance", "parameters": {"provider": "M-Pesa"}},
                {
                    "tool": "send_money",
                    "parameters": {
                        "recipient": "Otieno",
                        "amount": 500,
                        "currency": "KES",
                        "provider": "M-Pesa",
                    },
                },
            ],
            "meta": {
                "category": "multiple",
                "country": "KE",
                "style": "casual",
                "kind": "same_tool",
            },
        },
        {
            "id": "train-3",
            "request": "What's the maize price around Nakuru today?",
            "tools": ["get_crop_price", "get_weather", "convert_currency", "set_reminder"],
            "tool": "get_crop_price",
            "parameters": {"crop": "maize", "location": "Nakuru"},
            "meta": {
                "category": "single",
                "country": "KE",
                "style": "local",
                "kind": "complete",
            },
        },
    ]
