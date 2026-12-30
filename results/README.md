# Results folder

This folder stores lightweight, human-readable experiment outputs produced by
the notebooks. Large model artifacts are ignored by `.gitignore`; after a
Colab run, record the exact resolved package versions here:

```bash
python -m pip freeze > results/environment.lock.txt
```

Expected artifacts (created when the notebooks are executed on Colab T4):

| File | Produced by | Content |
|---|---|---|
| `dataset_summary.json` | `notebooks/01_data_exploration.ipynb` | Counts by category, country, style, tool and null parameter |
| `baseline_zero_shot_validation.json` | `notebooks/02_baseline_prompting.ipynb` | Exact-match metrics for Gemma 3 1B zero-shot on the 300-example validation split |
| `baseline_zero_shot_predictions.json` | `notebooks/02_baseline_prompting.ipynb` | Schema-coerced predicted answers on the validation split |
| `qlora_validation.json` | `notebooks/03_qlora_training.ipynb` | Exact-match metrics, training time and config for the QLoRA adapter |
| `qlora_validation_predictions.json` | `notebooks/03_qlora_training.ipynb` | Schema-coerced predicted answers on the validation split |
| `submission_dev/predictions.json`, `submission_dev/submission.zip` | `notebooks/03_qlora_training.ipynb` | Codabench-format dev submission |

## Exploratory CPU smoke run (`results/cpu_smoke/`)

These files come from a reduced **non-official** CPU-only run (`scripts/run_cpu_smoke_experiment.py`
and `scripts/eval_cpu_smoke.py`) with `HuggingFaceTB/SmolLM2-135M-Instruct`, 150 training
examples and 30 validation examples. They validate the pipeline without a GPU and must not be
reported as the Gemma 3 1B protocol:

| File | Content |
|---|---|
| `local_cpu_smoke_results.json` | Config, training cost, baseline/LoRA metrics and error breakdown |
| `baseline_zero_shot_predictions.json`, `baseline_details.json` | Zero-shot schema-coerced predictions and per-example details |
| `lora_smoke_predictions.json`, `lora_details.json` | LoRA predictions and per-example details |
| `error_details.json` | Combined baseline + LoRA per-example details |
| `training_log.json` | Trainer log of the CPU LoRA run |

The adapter directory (`cpu_smoke/adapter/`) and run logs are ignored by `.gitignore`.

No result file is committed before the corresponding notebook has actually
been run; the report tables in `docs/report.md` must be filled from real runs.
