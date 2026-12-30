"""Deterministic seeding helpers shared by the notebooks and scripts."""

from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (when installed) for reproducibility.

    Only the Python standard library is required; NumPy, PyTorch and
    transformers are seeded when they are importable.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    try:
        from transformers import set_seed as _transformers_set_seed  # type: ignore

        _transformers_set_seed(seed)
    except ImportError:
        pass
