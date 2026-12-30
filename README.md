# African Context Tool Calling with Small Language Models

**A reproducible QLoRA study of Gemma 3 1B on the African SLM Tool Calling benchmark**

> Research portfolio project prepared for an application to the **AIMS Master's programme**.
> Original benchmark and data: [African SLM Tool Calling Hackathon](https://github.com/aims-ai-research-foundations/airf-slm-tool-calling-hackathon) (AIMS AI Research Foundations).

---

## Research question

Can a **1B-parameter open-weight language model** learn to turn everyday requests from across
Africa into **exact, structured tool calls** when fine-tuned with 4-bit QLoRA on a single
consumer GPU (Colab T4)?

The project studies three narrower questions:

1. How accurate is **prompt-only (zero-shot) inference** with Gemma 3 1B?
2. How much does **QLoRA fine-tuning** improve exact-match accuracy on unseen requests?
3. **Where do errors remain** (wrong tool, missed value, invented value, wrong call count)?

## Repository layout

```text
.
├── README.md                       # this file
├── LICENSE                         # MIT (code)
├── CITATION.cff                    # citation metadata
├── requirements.txt                # runtime dependencies (Colab-compatible ranges)
├── requirements-dev.txt            # lightweight test dependencies
├── configs/
│   └── qlora_gemma_1b.yaml         # single source of truth for the QLoRA run
├── data/                           # official benchmark data (see data/README.md)
│   ├── tools.json                  # 10 tool schemas
│   ├── train.jsonl                 # 15,000 labelled examples
│   ├── dev.jsonl                   # 2,000 unlabelled examples
│   └── sample_submission.json
├── src/
│   ├── data_loader.py              # JSONL loading, schema validation, stratified split
│   ├── prompt_builder.py           # structured and minimal chat prompts, target JSON
│   ├── evaluate.py                 # official exact-match scorer + error taxonomy
│   ├── seeding.py                  # deterministic seeds (Python/NumPy/PyTorch)
│   ├── train.py                    # QLoRA config, tokenisation, Trainer pipeline
│   └── inference.py                # model loading, greedy decoding, submission writing
├── notebooks/
│   ├── 01_data_exploration.ipynb   # CPU  – dataset validation and statistics
│   ├── 02_baseline_prompting.ipynb # T4   – Gemma 3 1B zero-shot baseline
│   ├── 03_qlora_training.ipynb     # T4   – QLoRA training, validation, dev submission
│   └── 04_evaluation_and_error_analysis.ipynb # CPU – comparison and error analysis
├── scripts/
│   ├── run_cpu_smoke_experiment.py # exploratory CPU-only LoRA smoke run (no GPU)
│   └── eval_cpu_smoke.py           # resume / evaluation-only stage of the smoke run
├── tests/                          # pytest suite (no GPU / torch needed)
├── docs/
│   ├── report.md                   # scientific report draft (English)
│   ├── statement_of_purpose.md     # AIMS statement of purpose draft (English)
│   ├── POSTER.md                   # poster / slides outline (English)
│   └── original_readme.md          # original hackathon README (preserved)
├── results/                        # lightweight run artifacts (see results/README.md)
├── submission_utils.py             # official schema-safe helpers (root-level, unchanged)
├── starter_notebook.ipynb          # original hackathon starter (preserved)
└── train_colab_qlora.ipynb         # original hackathon QLoRA notebook (preserved)
```

## Task and metric

Each example gives an English request from one of nine African countries (Nigeria, Ghana,
Kenya, Uganda, Tanzania, Rwanda, South Africa, Zambia, Ethiopia) and **4–6 offered tools**
from a set of 10. The model must return the correct tool call(s), with every parameter:

```json
{
  "tool": "send_money",
  "parameters": {
    "recipient": "Tunde",
    "amount": 5000,
    "currency": "NGN",
    "provider": "MTN MoMo"
  }
}
```

Rules (full details in [`data/README.md`](data/README.md)):

- every parameter value must come from the request; missing values are `null` and must
  **never be inferred** from country, provider, name or context;
- multi-action requests need an **ordered list** of calls;
- the only metric is **exact-match accuracy**: the tool and every parameter must match.

## Method

| Component | Choice |
|---|---|
| Base model | `google/gemma-3-1b-it` (1B parameters, open weights) |
| Validation split | 300 training rows held out **before** training, 100 per category, stratified, seed 2026 |
| Training pool | 14,700 rows (all official training rows minus the 300 validation rows) |
| Baseline | zero-shot prompting, 4-bit NF4 model, greedy decoding |
| Fine-tuning | QLoRA: NF4 4-bit base + LoRA adapters, loss on assistant answer tokens only |
| LoRA | rank 8, alpha 16, dropout 0.05, attention + MLP projections |
| Optimisation | lr 1e-4, cosine schedule, warmup 3%, 1 epoch, effective batch 16, max length 1536 |
| Decoding | greedy, JSON extraction and schema-safe coercion (`submission_utils.py`) |
| Final submission option | retrain the same recipe on all 15,000 rows (`FINAL_TRAIN_ON_ALL = True` in notebook 03) |

The exact hyper-parameters live in [`configs/qlora_gemma_1b.yaml`](configs/qlora_gemma_1b.yaml) and are
saved next to every adapter as `qlora_config.json`.

## Reproducing the study

### On Google Colab (T4 GPU)

1. Accept the Gemma licence on Hugging Face and add a Colab Secret named `HF_TOKEN`
   (never commit the token).
2. Run `notebooks/01_data_exploration.ipynb` (CPU, seconds) — writes `results/dataset_summary.json`.
3. Run `notebooks/02_baseline_prompting.ipynb` (T4, ~10–15 min) — writes
   `results/baseline_zero_shot_validation.json` and `results/baseline_zero_shot_predictions.json`.
4. Run `notebooks/03_qlora_training.ipynb` (T4, plan ~2–3 h total: 45–90 min training plus
   greedy generation for 300 validation and 2,000 dev requests) — writes the adapter,
   `results/qlora_validation.json`, predictions and `results/submission_dev/submission.zip`.
   The adapter is saved after training, so the dev-generation cell reloads it from disk and can
   be rerun in a fresh session after a Colab disconnect.
5. Run `notebooks/04_evaluation_and_error_analysis.ipynb` (CPU) — writes
   `results/evaluation_comparison.json`.

Each notebook bootstraps the repository itself (it clones this repository into `/content/AIMS`
on Colab and imports the `src/` package). To persist an adapter across Colab disconnects, set
`output_dir` in the YAML config to a Google Drive path before training.

### Locally (CPU, for development and tests)

```bash
python -m pip install -r requirements-dev.txt   # full runtime needs a GPU stack; tests do not
python -m pytest -q                              # unit tests: validation, prompts, scoring, config
```

After a real run, record the resolved environment:

```bash
python -m pip freeze > results/environment.lock.txt
```

## Results

> **Status: pending real runs.** No metric is reported until the notebooks have been executed
> on a Colab T4. Fill this table from `results/evaluation_comparison.json` after notebook 03
> and notebook 04.

| Condition | Exact match (validation, n = 300) | Tool-sequence accuracy | Valid format |
|---|---|---|---|
| Zero-shot, Gemma 3 1B, structured prompt | TBD | TBD | TBD |
| QLoRA adapter, Gemma 3 1B, structured prompt | TBD | TBD | TBD |

Detailed per-category, per-tool and error-type tables are produced by notebook 04 and
summarised in [`docs/report.md`](docs/report.md).

### Exploratory CPU smoke run (local machine, no GPU)

No CUDA GPU or valid Hugging Face runtime was available locally, so the official Gemma 3 1B
experiment was **not** executed. To validate the full pipeline end-to-end on CPU, a reduced
exploratory run was performed with a small non-gated model and must not be compared with the
leaderboard:

| Setting | Value |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-135M-Instruct` (135M parameters) |
| Split | 30 validation examples (10 per category), 150 training examples (50 per category), seed 2026 |
| Prompt / adaptation | `minimal` prompt, LoRA fp32 (r=8, alpha=16, dropout 0.05), 2 epochs, lr 3e-4 |
| Training cost (CPU, 6 cores) | 31.6 min, 38 optimizer steps, final train loss 0.663 |
| Decoding | greedy, max 256 new tokens, schema-safe post-processing |

| Condition | Exact match (n = 30) | Tool-sequence accuracy | Fallback count |
|---|---|---|---|
| Zero-shot SmolLM2-135M | 0.033 (1/30) | 0.133 | 30 |
| LoRA SmolLM2-135M | 0.100 (3/30) | 0.300 | 1 |

Error breakdown (LoRA): `wrong_tool` 11, `wrong_call_count` 10, `invented_value` 4,
`missed_value` 1, `wrong_value` 1. The zero-shot score comes entirely from the schema-shaped
fallback (all 30 raw outputs failed JSON parsing; `by_category`: missing-info 1/10 only), so
the gain reflects a small but consistent formatting improvement on a 30-example split — not
evidence about Gemma 3 1B. Full artifacts: [`results/cpu_smoke/local_cpu_smoke_results.json`](results/cpu_smoke/local_cpu_smoke_results.json).

## Scientific contributions of this repository

1. **End-to-end reproducibility**: one YAML config, fixed seeds, saved config/training logs,
   schema-validated data, and deterministic split logic.
2. **Rigorous protocol**: a stratified held-out validation split separate from the official
   unlabelled dev set, plus an optional full-data retrain for the final submission.
3. **Behavioural analysis, not only a leaderboard score**: exact-match scorer implementing the
   official rules, with an error taxonomy (invalid format, wrong call count, wrong tool, missed
   value, invented value, wrong value).
4. **Clean separation of concerns**: pure-Python data/scoring modules are unit-tested without a
   GPU; heavy ML code is isolated in `src/train.py` and `src/inference.py`.
5. **Documentation**: scientific report, AIMS statement of purpose, poster outline and
   preserved original benchmark documentation.

## Limitations and ethics

- The benchmark is **English-only** even though it models African contexts; results do not
  measure performance on African languages.
- Exact match is strict: a semantically equivalent answer with a different surface form is
  scored wrong, so the metric is a lower bound on functional correctness.
- The task involves financial and utility actions; predictions are evaluated offline and must
  not be used to execute real transactions without human oversight.
- All names, phone numbers and accounts in the dataset are synthetic; no personal data is
  processed and no API or larger model is used to generate predictions.
- The main experiments use a single seed; multi-seed variance is listed as future work.

## Original benchmark and attribution

The dataset, task definition, `submission_utils.py`, `starter_notebook.ipynb` and
`train_colab_qlora.ipynb` come from the **African SLM Tool Calling Hackathon** organised by
AIMS AI Research Foundations. The original README is preserved in
[`docs/original_readme.md`](docs/original_readme.md). This repository adds the scientific
protocol, modular package, tests, notebooks and documentation described above.

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). Dataset and original
benchmark materials remain subject to their original terms.
