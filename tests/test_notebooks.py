import importlib
import json
import re
from pathlib import Path

import pytest

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
IMPORT_RE = re.compile(r"^from\s+(src(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\s+import\s+(.+)$", re.MULTILINE)


def _notebook_text(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in payload["cells"])


def test_expected_notebooks_exist():
    assert [path.name for path in NOTEBOOKS] == [
        "01_data_exploration.ipynb",
        "02_baseline_prompting.ipynb",
        "03_qlora_training.ipynb",
        "04_evaluation_and_error_analysis.ipynb",
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_code_cells_compile_and_imports_resolve(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    for cell in payload["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"{path.name}:{cell.get('id')}", "exec")
        for module_name, imported in IMPORT_RE.findall(source):
            imported = imported.split("#", 1)[0].strip()
            names = [name.strip().split(" as ")[0] for name in imported.strip("()").split(",")]
            module = importlib.import_module(module_name)
            for name in names:
                if not name:
                    continue
                assert hasattr(module, name), f"{path.name}: {module_name} has no symbol {name}"


def test_notebooks_share_result_filenames():
    baseline = _notebook_text(NOTEBOOK_DIR / "02_baseline_prompting.ipynb")
    qlora = _notebook_text(NOTEBOOK_DIR / "03_qlora_training.ipynb")
    evaluation = _notebook_text(NOTEBOOK_DIR / "04_evaluation_and_error_analysis.ipynb")
    assert "baseline_zero_shot_predictions.json" in baseline
    assert "baseline_zero_shot_predictions.json" in evaluation
    assert "qlora_validation_predictions.json" in qlora
    assert "qlora_validation_predictions.json" in evaluation
