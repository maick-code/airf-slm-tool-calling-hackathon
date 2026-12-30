import contextlib
import json
import sys
import types
import zipfile

import pytest

from src.inference import _stop_token_ids, generate_predictions, write_predictions


class FakeIDs:
    def __init__(self, rows, width):
        self.shape = (len(rows), width)

    def to(self, device):
        return self


class FakeGenerated:
    def __init__(self, prompt_len, texts):
        self.prompt_len = prompt_len
        self.texts = texts

    def __getitem__(self, key):
        assert isinstance(key, tuple)
        assert isinstance(key[1], slice) and key[1].start == self.prompt_len
        return list(self.texts)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = None

    def __init__(self, answers, prompt_width=5):
        self.answers = answers
        self.prompt_width = prompt_width
        self.padding_side = "right"
        self.last_prompts = []

    def convert_tokens_to_ids(self, token):
        return 2 if token == "<end_of_turn>" else None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True
        return "PROMPT::" + messages[1]["content"]

    def __call__(self, prompts, return_tensors="pt", padding=True, add_special_tokens=False):
        self.last_prompts = list(prompts)
        return {"input_ids": FakeIDs(prompts, self.prompt_width)}

    def batch_decode(self, continuation, skip_special_tokens=True):
        return continuation


class FakeModel:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.config = types.SimpleNamespace(use_cache=False)
        self.generated_kwargs = None
        self.eval_called = False

    def parameters(self):
        return iter([types.SimpleNamespace(device="cpu")])

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        self.generated_kwargs = kwargs
        prompt_len = kwargs["input_ids"].shape[1]
        answers = [
            self.tokenizer.answers[prompt.split("PROMPT::", 1)[1]]
            for prompt in self.tokenizer.last_prompts
        ]
        return FakeGenerated(prompt_len, answers)


@pytest.fixture
def fake_torch(monkeypatch):
    torch_stub = types.SimpleNamespace(inference_mode=lambda: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    return torch_stub


def _rows():
    return [
        {
            "id": "row-long",
            "request": "A much longer request for the second row in the original order.",
            "tools": ["check_balance", "send_money", "buy_airtime", "buy_data"],
        },
        {
            "id": "row-short",
            "request": "Short one.",
            "tools": ["send_money", "check_balance", "buy_airtime", "buy_data"],
        },
    ]


def test_stop_token_ids_deduplicates_and_handles_missing_unk():
    class Tokenizer:
        eos_token_id = 1
        unk_token_id = None

        def convert_tokens_to_ids(self, token):
            return 2 if token == "<end_of_turn>" else None

    assert _stop_token_ids(Tokenizer()) == [1, 2]

    class NoStopTokenizer:
        eos_token_id = None
        unk_token_id = None

        def convert_tokens_to_ids(self, token):
            return None

    with pytest.raises(ValueError, match="no usable stop token"):
        _stop_token_ids(NoStopTokenizer())


def test_generate_predictions_restores_order_and_counts_fallbacks(fake_torch, schemas):
    rows = _rows()
    answers = {
        rows[1]["request"]: json.dumps(
            {
                "tool": "send_money",
                "parameters": {"recipient": "Ada", "amount": 5000, "currency": "NGN", "provider": None},
            }
        ),
        rows[0]["request"]: "not valid json",
    }
    tokenizer = FakeTokenizer(answers)
    model = FakeModel(tokenizer)

    predictions, fallback_count = generate_predictions(
        model, tokenizer, rows, schemas, batch_size=1, max_new_tokens=64, max_sequence_length=128
    )

    assert list(predictions) == ["row-long", "row-short"]
    assert predictions["row-short"] == {
        "tool": "send_money",
        "parameters": {"recipient": "Ada", "amount": 5000, "currency": "NGN", "provider": None},
    }
    assert predictions["row-long"] == {
        "tool": "check_balance",
        "parameters": {"provider": None},
    }
    assert fallback_count == 1
    assert tokenizer.padding_side == "left"
    assert model.eval_called is True
    assert model.config.use_cache is True
    assert model.generated_kwargs["do_sample"] is False
    assert model.generated_kwargs["max_new_tokens"] == 64
    assert model.generated_kwargs["eos_token_id"] == [1, 2]
    assert model.generated_kwargs["pad_token_id"] == 0


def test_generate_predictions_empty_rows_returns_empty(fake_torch, schemas):
    tokenizer = FakeTokenizer({})
    model = FakeModel(tokenizer)
    predictions, fallback_count = generate_predictions(model, tokenizer, [], schemas)
    assert predictions == {}
    assert fallback_count == 0


def test_generate_predictions_rejects_overlong_prompt(fake_torch, schemas):
    rows = _rows()
    tokenizer = FakeTokenizer(answers={}, prompt_width=50)
    model = FakeModel(tokenizer)
    with pytest.raises(ValueError, match="max_sequence_length"):
        generate_predictions(model, tokenizer, rows, schemas, max_sequence_length=10)


def test_write_predictions_creates_valid_zip(tmp_path, schemas):
    rows = _rows()
    predictions = {
        "row-long": {"tool": "check_balance", "parameters": {"provider": None}},
        "row-short": {
            "tool": "send_money",
            "parameters": {"recipient": "Ada", "amount": 5000, "currency": "NGN", "provider": None},
        },
    }
    json_path, zip_path = write_predictions(rows, predictions, schemas, output_dir=tmp_path)
    assert json_path == tmp_path / "predictions.json"
    assert zip_path == tmp_path / "submission.zip"
    assert json.loads(json_path.read_text(encoding="utf-8")) == predictions
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == ["predictions.json"]
        assert json.loads(archive.read("predictions.json")) == predictions


def test_write_predictions_rejects_unoffered_tool(tmp_path, schemas):
    rows = _rows()
    predictions = {
        "row-long": {"tool": "get_weather", "parameters": {"location": None, "date": None}},
        "row-short": {
            "tool": "send_money",
            "parameters": {"recipient": "Ada", "amount": 5000, "currency": "NGN", "provider": None},
        },
    }
    with pytest.raises(ValueError, match="not offered"):
        write_predictions(rows, predictions, schemas, output_dir=tmp_path)
