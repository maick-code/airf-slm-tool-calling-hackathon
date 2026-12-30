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
| `baseline_zero_shot_predictions.json` | `notebooks/02_baseline_prompting.ipynb` | Raw predicted answers on the validation split |
| `qlora_validation.json` | `notebooks/03_qlora_training.ipynb` | Exact-match metrics, training time and config for the QLoRA adapter |
| `qlora_validation_predictions.json` | `notebooks/03_qlora_training.ipynb` | Raw predicted answers on the validation split |
| `submission_dev/predictions.json`, `submission_dev/submission.zip` | `notebooks/03_qlora_training.ipynb` | Codabench-format dev submission |

No result file is committed before the corresponding notebook has actually
been run; the report tables in `docs/report.md` must be filled from real runs.
