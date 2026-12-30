#!/usr/bin/env python3
"""Evaluation-only stage for the exploratory CPU smoke experiment.

Loads the already trained LoRA adapter from ``results/cpu_smoke/adapter`` so the
30-minute training is not repeated. Evaluates (1) the base model zero-shot and
(2) the LoRA adapter on the same reduced validation split, writing each
artifact as soon as it is available.

Exploratory only: NOT the official Gemma 3 1B QLoRA protocol.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_tools, read_jsonl, split_validation, validate_training_rows
from src.evaluate import analyze_predictions
from src.inference import generate_predictions, load_model_for_inference
from src.seeding import set_seed
from scripts.run_cpu_smoke_experiment import balanced_subset


def _write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", path, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--train-size", type=int, default=150)
    parser.add_argument("--val-per-category", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--style", default="minimal", choices=("structured", "minimal"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "cpu_smoke"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"No trained adapter found in {adapter_dir}")

    set_seed(args.seed)
    schemas = load_tools(ROOT / "data" / "tools.json")
    all_train = read_jsonl(ROOT / "data" / "train.jsonl")
    validate_training_rows(all_train, schemas)
    train_pool, validation = split_validation(
        all_train, per_category=args.val_per_category, seed=args.seed
    )
    train_subset = balanced_subset(train_pool, args.train_size, args.seed)
    print(f"Validation: {len(validation)} examples · training subset: {len(train_subset)}", flush=True)

    results_path = output_dir / "local_cpu_smoke_results.json"
    summary = {
        "protocol": "exploratory_cpu_smoke",
        "warning": (
            "Exploratory CPU smoke run with a small non-gated model on a reduced subset. "
            "NOT the official Gemma 3 1B QLoRA protocol and not comparable to the leaderboard."
        ),
        "config": vars(args).copy(),
        "n_validation": len(validation),
        "n_train_subset": len(train_subset),
    }
    training_log = json.loads((output_dir / "training_log.json").read_text(encoding="utf-8"))
    final_entry = training_log[-1]
    summary["training"] = {
        "train_runtime_seconds": final_entry.get("train_runtime"),
        "train_loss": final_entry.get("train_loss"),
        "epochs": final_entry.get("epoch"),
        "log_entries": len(training_log),
    }

    # ------------------------------------------------------------------
    # 1. Zero-shot baseline (base weights)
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
    _write(output_dir / "baseline_zero_shot_predictions.json", baseline_predictions)
    _write(output_dir / "baseline_details.json", baseline_details)
    summary["baseline"] = {
        "fallback_count": baseline_fallback,
        "seconds": baseline_seconds,
        "metrics": baseline_metrics,
    }
    _write(results_path, summary)
    del model
    gc.collect()

    # ------------------------------------------------------------------
    # 2. LoRA adapter (reloaded from disk)
    # ------------------------------------------------------------------
    lora_model, lora_tokenizer = load_model_for_inference(
        args.model, adapter_dir=adapter_dir, load_in_4bit=False, token=None
    )
    start = time.time()
    lora_predictions, lora_fallback = generate_predictions(
        lora_model,
        lora_tokenizer,
        validation,
        schemas,
        batch_size=args.eval_batch_size,
        max_new_tokens=args.max_new_tokens,
        max_sequence_length=args.max_sequence_length,
        style=args.style,
    )
    lora_seconds = time.time() - start
    lora_metrics, lora_details = analyze_predictions(validation, lora_predictions)
    print(
        f"[lora] exact match {lora_metrics['overall']:.3f} "
        f"({lora_metrics['n_correct']}/{lora_metrics['n']}) in {lora_seconds:.1f}s",
        flush=True,
    )
    _write(output_dir / "lora_smoke_predictions.json", lora_predictions)
    _write(output_dir / "lora_details.json", lora_details)
    _write(
        output_dir / "error_details.json",
        {"baseline": baseline_details, "lora_smoke": lora_details},
    )
    summary["lora_smoke"] = {
        "fallback_count": lora_fallback,
        "eval_seconds": lora_seconds,
        "metrics": lora_metrics,
    }
    summary["comparison"] = {
        "exact_match_baseline": baseline_metrics["overall"],
        "exact_match_lora": lora_metrics["overall"],
        "absolute_gain": round(lora_metrics["overall"] - baseline_metrics["overall"], 4),
    }
    _write(results_path, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
