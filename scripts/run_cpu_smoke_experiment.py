#!/usr/bin/env python3
"""Exploratory CPU-only LoRA smoke experiment with a small open model.

IMPORTANT: this is **not** the official Gemma 3 1B QLoRA protocol defined in
``configs/qlora_gemma_1b.yaml``. It exists to validate the full pipeline
(data validation -> prompting -> zero-shot baseline -> LoRA fine-tuning ->
exact-match scoring) on a machine without a CUDA GPU, using a small
non-gated model and a reduced subset.

Artifacts are written to ``results/cpu_smoke/`` and must be reported
separately from the main experiment (never merged into the official tables).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_tools, read_jsonl, split_validation, validate_training_rows
from src.evaluate import analyze_predictions
from src.inference import generate_predictions, load_model_for_inference
from src.seeding import set_seed
from src.train import LORA_TARGET_MODULES, encode_dataset, make_collator


def balanced_subset(
    rows: Sequence[Mapping[str, Any]], size: int, seed: int
) -> list[dict[str, Any]]:
    """Return ``size`` rows balanced across ``meta.category`` (deterministic)."""
    if size <= 0:
        raise ValueError("size must be positive")
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
        by_category[str(meta.get("category", "unknown"))].append(dict(row))
    rng = random.Random(seed)
    categories = sorted(by_category)
    for category in categories:
        rng.shuffle(by_category[category])

    picked: list[dict[str, Any]] = []
    index = 0
    while len(picked) < size:
        added = False
        for category in categories:
            if index < len(by_category[category]) and len(picked) < size:
                picked.append(by_category[category][index])
                added = True
        if not added:
            break
        index += 1
    return picked


def train_lora_cpu(
    train_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    schemas: Mapping[str, Any],
    config: Mapping[str, Any],
):
    """Fine-tune a small model with LoRA in fp32 on CPU (no 4-bit quantisation)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    set_seed(int(config["seed"]))
    items, longest = encode_dataset(
        train_rows,
        tokenizer,
        schemas,
        int(config["max_sequence_length"]),
        str(config["style"]),
    )
    print(f"[train] {len(items)} sequences encoded; longest = {longest} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        str(config["model"]),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    output_dir = Path(str(config["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(config["epochs"]),
        per_device_train_batch_size=int(config["batch_size"]),
        gradient_accumulation_steps=int(config["grad_accum"]),
        learning_rate=float(config["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=int(config["seed"]),
        data_seed=int(config["seed"]),
        use_cpu=True,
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
    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    log_path = output_dir / "training_log.json"
    log_path.write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    return trainer, items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--train-size", type=int, default=150)
    parser.add_argument("--val-per-category", type=int, default=10)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--style", default="minimal", choices=("structured", "minimal"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "cpu_smoke"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    set_seed(args.seed)

    schemas = load_tools(ROOT / "data" / "tools.json")
    all_train = read_jsonl(ROOT / "data" / "train.jsonl")
    validate_training_rows(all_train, schemas)

    train_pool, validation = split_validation(
        all_train, per_category=args.val_per_category, seed=args.seed
    )
    train_subset = balanced_subset(train_pool, args.train_size, args.seed)
    print(
        f"Validation: {len(validation)} examples · training subset: {len(train_subset)} examples · "
        f"style: {args.style}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Zero-shot baseline
    # ------------------------------------------------------------------
    start = time.time()
    model, tokenizer = load_model_for_inference(args.model, load_in_4bit=False, token=None)
    baseline_predictions, baseline_fallback = generate_predictions(
        model,
        tokenizer,
        validation,
        schemas,
        batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        max_sequence_length=args.max_sequence_length,
        style=args.style,
    )
    baseline_seconds = time.time() - start
    baseline_metrics, baseline_details = analyze_predictions(validation, baseline_predictions)
    print(
        f"[baseline] exact match {baseline_metrics['overall']:.3f} "
        f"({baseline_metrics['n_correct']}/{baseline_metrics['n']}) in {baseline_seconds:.1f}s",
        flush=True,
    )
    del model
    gc.collect()

    # ------------------------------------------------------------------
    # LoRA fine-tuning on CPU
    # ------------------------------------------------------------------
    train_start = time.time()
    train_config = dict(config)
    train_config["output_dir"] = str(output_dir)
    trainer, _ = train_lora_cpu(train_subset, tokenizer, schemas, train_config)
    train_seconds = time.time() - train_start

    eval_start = time.time()
    finetuned_predictions, finetuned_fallback = generate_predictions(
        trainer.model,
        tokenizer,
        validation,
        schemas,
        batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        max_sequence_length=args.max_sequence_length,
        style=args.style,
    )
    eval_seconds = time.time() - eval_start
    finetuned_metrics, finetuned_details = analyze_predictions(validation, finetuned_predictions)
    print(
        f"[lora] exact match {finetuned_metrics['overall']:.3f} "
        f"({finetuned_metrics['n_correct']}/{finetuned_metrics['n']}) · "
        f"train {train_seconds:.1f}s · eval {eval_seconds:.1f}s",
        flush=True,
    )

    summary = {
        "protocol": "exploratory_cpu_smoke",
        "warning": (
            "Exploratory CPU smoke run with a small non-gated model on a reduced subset. "
            "NOT the official Gemma 3 1B QLoRA protocol and not comparable to the leaderboard."
        ),
        "config": config,
        "n_validation": len(validation),
        "n_train_subset": len(train_subset),
        "baseline": {
            "fallback_count": baseline_fallback,
            "seconds": baseline_seconds,
            "metrics": baseline_metrics,
        },
        "lora_smoke": {
            "fallback_count": finetuned_fallback,
            "train_seconds": train_seconds,
            "eval_seconds": eval_seconds,
            "metrics": finetuned_metrics,
        },
    }
    (output_dir / "local_cpu_smoke_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "baseline_zero_shot_predictions.json").write_text(
        json.dumps(baseline_predictions, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "lora_smoke_predictions.json").write_text(
        json.dumps(finetuned_predictions, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "lora_smoke_details.json").write_text(
        json.dumps(
            {"baseline": baseline_details, "lora_smoke": finetuned_details},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Saved", output_dir / "local_cpu_smoke_results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
