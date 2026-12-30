"""Configurable QLoRA fine-tuning for the tool-calling task (Colab T4 friendly).

Heavy dependencies (torch, transformers, peft, bitsandbytes) are imported lazily
inside the functions so that config loading, dataset encoding and the light test
suite can run without a GPU.

The pipeline mirrors the validated ``train_colab_qlora.ipynb`` recipe:
NF4 4-bit base model, LoRA on attention + MLP projections, loss on the assistant
answer tokens only, greedy decoding at inference time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.prompt_builder import STYLES, build_messages, target_text
from src.seeding import set_seed

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(frozen=True)
class QLoRAConfig:
    """Hyper-parameters of one QLoRA run, serialisable to/from YAML."""

    model_name: str = "google/gemma-3-1b-it"
    max_sequence_length: int = 1536
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 0.3
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    logging_steps: int = 25
    save_strategy: str = "epoch"
    save_total_limit: int = 1
    seed: int = 2026
    output_dir: str = "results/gemma3-1b-toolcall-qlora"
    style: str = "structured"

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name:
            raise ValueError("model_name must be a non-empty string")
        positive_ints = (
            "max_sequence_length",
            "lora_r",
            "lora_alpha",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "logging_steps",
            "save_total_limit",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.lora_dropout, bool) or not isinstance(self.lora_dropout, (int, float)):
            raise ValueError("lora_dropout must be a number")
        if not 0.0 <= float(self.lora_dropout) < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        for name in ("num_train_epochs", "learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{name} must be a positive number")
        for name in ("warmup_ratio", "weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        if float(self.warmup_ratio) > 1.0:
            raise ValueError("warmup_ratio must be in [0, 1]")
        if not isinstance(self.gradient_checkpointing, bool):
            raise ValueError("gradient_checkpointing must be a boolean")
        if self.style not in STYLES:
            raise ValueError(f"Unknown prompt style {self.style!r}; expected one of {STYLES}")
        if self.save_strategy not in {"epoch", "steps", "no"}:
            raise ValueError("save_strategy must be one of 'epoch', 'steps' or 'no'")
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ValueError("output_dir must be a non-empty string")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "QLoRAConfig":
        if not isinstance(values, Mapping):
            raise ValueError("configuration must be a mapping")
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown configuration key(s): {unknown}")
        return cls(**dict(values))


def load_config(path: str | Path) -> QLoRAConfig:
    """Load and validate a YAML QLoRA configuration file."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: configuration must be a YAML mapping")
    return QLoRAConfig.from_mapping(data)


def load_tokenizer(model_name: str, token: bool | str | None = True) -> Any:
    """Load the tokenizer configured for right-padded training."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_dataset(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    schemas: Mapping[str, Any],
    max_sequence_length: int = 1536,
    style: str = "structured",
) -> tuple[list[dict[str, Any]], int]:
    """Tokenise rows with labels computed on the assistant answer only.

    Raises when the chat template is not prefix-compatible or when a row
    exceeds ``max_sequence_length`` (no silent truncation of labels).
    """
    if style not in STYLES:
        raise ValueError(f"Unknown prompt style {style!r}; expected one of {STYLES}")
    items: list[dict[str, Any]] = []
    longest = 0
    for row in rows:
        messages = build_messages(row, schemas, style=style)
        prefix_ids = list(
            tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )
        full_ids = list(
            tokenizer.apply_chat_template(
                messages + [{"role": "assistant", "content": target_text(row)}],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise RuntimeError(
                f"Chat template is not prefix-compatible for row {row.get('id', '<unknown>')}"
            )
        if len(full_ids) > max_sequence_length:
            raise ValueError(
                f"Row {row.get('id', '<unknown>')} exceeds max_sequence_length "
                f"({len(full_ids)} > {max_sequence_length}); increase the limit instead of truncating labels"
            )
        labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
        if not any(label != -100 for label in labels):
            raise ValueError(f"No target tokens for row {row.get('id', '<unknown>')}")
        items.append(
            {
                "id": row.get("id"),
                "input_ids": [int(token_id) for token_id in full_ids],
                "labels": [int(label) for label in labels],
            }
        )
        longest = max(longest, len(full_ids))
    return items, longest


def make_collator(tokenizer: Any, pad_to_multiple_of: int = 8):
    """Return a padding collator compatible with ``transformers.Trainer``."""
    import torch

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("tokenizer.pad_token_id must be set before building the collator")

    def collate(features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        width = max(len(feature["input_ids"]) for feature in features)
        width = ((width + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        input_ids, attention_masks, labels = [], [], []
        for feature in features:
            ids = list(feature["input_ids"])
            target = list(feature["labels"])
            padding = width - len(ids)
            input_ids.append(ids + [pad_id] * padding)
            attention_masks.append([1] * len(ids) + [0] * padding)
            labels.append(target + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def train_qlora(
    train_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    schemas: Mapping[str, Any],
    config: QLoRAConfig,
):
    """Fine-tune a 4-bit Gemma model with LoRA and save the adapter.

    Returns ``(trainer, encoded_items)``. Requires a CUDA GPU with bitsandbytes.
    """
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training is intended for a CUDA GPU (e.g. a Colab T4).")

    set_seed(config.seed)
    items, longest = encode_dataset(
        train_rows, tokenizer, schemas, config.max_sequence_length, config.style
    )
    print(f"{len(items):,} sequences encoded; longest = {longest} tokens")

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        token=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=config.gradient_checkpointing
    )
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        optim=config.optim,
        fp16=compute_dtype == torch.float16,
        bf16=compute_dtype == torch.bfloat16,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=config.logging_steps,
        save_strategy=config.save_strategy,
        save_total_limit=config.save_total_limit,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=config.seed,
        data_seed=config.seed,
    )

    class _EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, encoded: list[dict[str, Any]]) -> None:
            self.encoded = encoded

        def __len__(self) -> int:
            return len(self.encoded)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.encoded[index]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=_EncodedDataset(items),
        data_collator=make_collator(tokenizer),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "training_log.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "qlora_config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return trainer, items
