import os
import random

import pytest

from src.seeding import set_seed


def test_set_seed_makes_python_random_deterministic():
    set_seed(123)
    first = [random.random() for _ in range(5)]
    set_seed(123)
    second = [random.random() for _ in range(5)]
    assert first == second
    assert os.environ["PYTHONHASHSEED"] == "123"


@pytest.mark.parametrize("bad_seed", [-1, 1.5, "42", True])
def test_set_seed_rejects_invalid_seed(bad_seed):
    with pytest.raises(ValueError):
        set_seed(bad_seed)
