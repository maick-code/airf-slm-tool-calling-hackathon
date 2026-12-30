"""Reproducible tool-calling pipeline for the African SLM benchmark.

The package is split into small, testable modules:

- :mod:`src.data_loader`: JSONL loading, schema validation and validation splits.
- :mod:`src.prompt_builder`: prompt styles and target serialisation.
- :mod:`src.evaluate`: official exact-match scoring and error analysis.
- :mod:`src.seeding`: deterministic random seeds.
- :mod:`src.train`: QLoRA fine-tuning (heavy ML imports are lazy).
- :mod:`src.inference`: greedy generation and submission writing (lazy imports).
"""

__all__ = [
    "data_loader",
    "evaluate",
    "inference",
    "prompt_builder",
    "seeding",
    "train",
]
