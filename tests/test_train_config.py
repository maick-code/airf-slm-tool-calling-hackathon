import pytest

from src.train import QLoRAConfig, encode_dataset, load_config
from tests.conftest import REPO_ROOT


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def _encode(self, text):
        return [(ord(char) % 50) + 5 for char in text]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        assert tokenize is True
        last_is_assistant = messages[-1]["role"] == "assistant"
        history = messages[:-1] if last_is_assistant else messages
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in history]
        text = "".join(parts) + "<model>"
        if not add_generation_prompt and last_is_assistant:
            text += messages[-1]["content"] + "<end>"
        return self._encode(text)


class BrokenTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        return ids[1:] if not add_generation_prompt else ids


def test_load_config_reads_repository_yaml():
    config = load_config(REPO_ROOT / "configs" / "qlora_gemma_1b.yaml")
    assert config.model_name == "google/gemma-3-1b-it"
    assert config.lora_r == 8
    assert config.learning_rate == pytest.approx(1e-4)
    assert config.seed == 2026
    assert config.style == "structured"
    assert config.gradient_checkpointing is True


def test_config_rejects_unknown_key():
    with pytest.raises(ValueError, match="Unknown configuration key"):
        QLoRAConfig.from_mapping({"learning_rate": 1e-4, "typo_key": 1})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lora_r", 0),
        ("lora_r", True),
        ("learning_rate", -1.0),
        ("lora_dropout", 1.0),
        ("warmup_ratio", 1.5),
        ("style", "unknown"),
        ("save_strategy", "sometimes"),
        ("seed", -3),
        ("model_name", ""),
        ("gradient_checkpointing", "yes"),
    ],
)
def test_config_rejects_invalid_values(field, value):
    values = {field: value}
    with pytest.raises(ValueError):
        QLoRAConfig.from_mapping(values)


def test_config_yaml_roundtrip_fields():
    from dataclasses import asdict, fields

    config = load_config(REPO_ROOT / "configs" / "qlora_gemma_1b.yaml")
    payload = asdict(config)
    assert set(payload) == {field.name for field in fields(QLoRAConfig)}
    assert QLoRAConfig.from_mapping(payload) == config


def test_encode_dataset_masks_prompt_tokens(schemas, sample_train_rows):
    tokenizer = FakeTokenizer()
    items, longest = encode_dataset(
        sample_train_rows, tokenizer, schemas, max_sequence_length=4096
    )
    assert len(items) == len(sample_train_rows)
    assert longest == max(len(item["input_ids"]) for item in items)
    for item in items:
        labels = item["labels"]
        assert len(labels) == len(item["input_ids"])
        masked_prefix = 0
        while masked_prefix < len(labels) and labels[masked_prefix] == -100:
            masked_prefix += 1
        assert masked_prefix > 0
        assert all(label != -100 for label in labels[masked_prefix:])
        assert labels[-1] != -100


def test_encode_dataset_rejects_truncation(schemas, sample_train_rows):
    with pytest.raises(ValueError, match="exceeds max_sequence_length"):
        encode_dataset(sample_train_rows, FakeTokenizer(), schemas, max_sequence_length=10)


def test_encode_dataset_rejects_non_prefix_chat_template(schemas, sample_train_rows):
    with pytest.raises(RuntimeError, match="prefix-compatible"):
        encode_dataset(sample_train_rows, BrokenTokenizer(), schemas, max_sequence_length=4096)


def test_encode_dataset_rejects_unknown_style(schemas, sample_train_rows):
    with pytest.raises(ValueError, match="Unknown prompt style"):
        encode_dataset(sample_train_rows, FakeTokenizer(), schemas, style="unknown")
