"""Model loading, greedy inference and Codabench submission writing.

Heavy dependencies (torch, transformers, peft, bitsandbytes) and the root-level
``submission_utils`` module are imported lazily inside functions so that this
module can be imported by the light test suite.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from src.prompt_builder import build_messages


def _stop_token_ids(tokenizer: Any) -> list[int]:
    stop_ids: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    candidates = [getattr(tokenizer, "eos_token_id", None)]
    try:
        candidates.append(tokenizer.convert_tokens_to_ids("<end_of_turn>"))
    except Exception:  # pragma: no cover - tokenizer without that token
        pass
    for token_id in candidates:
        if token_id is not None and token_id != unk_id and token_id not in stop_ids:
            stop_ids.append(int(token_id))
    if not stop_ids:
        raise ValueError("Tokenizer has no usable stop token (eos_token_id is missing)")
    return stop_ids


def load_model_for_inference(
    model_name: str,
    adapter_dir: str | Path | None = None,
    load_in_4bit: bool = True,
    token: bool | str | None = True,
) -> tuple[Any, Any]:
    """Load a causal LM (optionally 4-bit) and its tokenizer for generation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quant_config,
                torch_dtype=dtype,
                device_map="auto",
                attn_implementation="eager",
                low_cpu_mem_usage=True,
                token=token,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                attn_implementation="eager",
                low_cpu_mem_usage=True,
                token=token,
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
            token=token,
        )

    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def generate_predictions(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    schemas: Mapping[str, Any],
    *,
    batch_size: int = 2,
    max_new_tokens: int = 384,
    max_sequence_length: int = 1536,
    style: str = "structured",
) -> tuple[dict[str, Any], int]:
    """Run greedy decoding and return ``(predictions, fallback_count)``.

    Predictions are schema-coerced with ``submission_utils.coerce_prediction``
    and returned in the original row order.
    """
    import torch

    from submission_utils import coerce_prediction

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not rows:
        return {}, 0

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()

    stop_ids = _stop_token_ids(tokenizer)
    try:
        device = next(model.parameters()).device
    except StopIteration:  # pragma: no cover - parameter-less mock model
        device = getattr(model, "device", "cpu")

    ordered = sorted(rows, key=lambda row: len(str(row["request"])))
    predictions: dict[str, Any] = {}
    fallback_count = 0

    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                build_messages(row, schemas, style=style),
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        if encoded["input_ids"].shape[1] > max_sequence_length:
            raise ValueError(
                "A prompt exceeds max_sequence_length; increase the limit instead of truncating"
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        continuation = generated[:, encoded["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(continuation, skip_special_tokens=True)
        for row, text in zip(batch, texts):
            answer, used_fallback = coerce_prediction(text, row["tools"], schemas)
            predictions[str(row["id"])] = answer
            fallback_count += int(used_fallback)

    predictions = {str(row["id"]): predictions[str(row["id"])] for row in rows}
    return predictions, fallback_count


def write_predictions(
    rows: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Any],
    schemas: Mapping[str, Any],
    output_dir: str | Path = "results",
) -> tuple[Path, Path]:
    """Write ``predictions.json`` and the Codabench ``submission.zip``."""
    from submission_utils import write_submission_zip

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return write_submission_zip(
        rows,
        predictions,
        schemas,
        zip_path=out / "submission.zip",
        json_path=out / "predictions.json",
    )
