# Teaching a 1B Small Language Model to Call Tools in African Contexts: A Reproducible QLoRA Study

**Author:** [Candidate name]
**Affiliation:** [Institution], [Country]
**Prepared for:** Master's programme application, African Institute for Mathematical Sciences (AIMS)
**Date:** December 2026

> **Draft notice.** Bracketed placeholders (`[Candidate name]`, `TBD`) and the results tables
> must be completed from real notebook runs on a Colab T4. No experimental number is reported
> before the corresponding notebook has been executed. Drafts of the methodology and protocol
> are complete.

---

## Abstract

Small language models (SLMs) are attractive for low-resource deployment, but exact tool calling
is a demanding structured-prediction task: a model must select the right function and copy every
required argument from an African-context English request without inventing missing values. We
study whether Gemma 3 1B, a 1B-parameter open-weight model, can learn this behaviour on the
10-tool African SLM Tool Calling benchmark using 4-bit QLoRA on a single consumer GPU. The study
compares a prompt-only zero-shot baseline with a parameter-efficient fine-tuned adapter under a
strict exact-match metric, uses a stratified 300-example held-out validation split separated from
the unlabelled dev set, and adds a six-category error taxonomy with schema-safe post-processing.
**Results (to be filled from `results/evaluation_comparison.json`):** zero-shot exact match
`TBD`, QLoRA exact match `TBD` (n = 300 validation examples). All code, configuration and
protocol are released in a reproducible repository.

## 1. Introduction

Assistants that can act on a user's behalf — sending mobile money, buying airtime, checking a
balance, looking up crop prices or weather — require *tool calling*: mapping a natural-language
request to a structured function invocation [Schick et al., 2023; Patil et al., 2023]. Most
benchmarks and models for this task are large, English-centric and evaluated in North American
or European contexts. This project studies tool calling in African everyday contexts: nine
countries, local expressions and shorthand, mobile-money providers, electricity tokens and
agricultural markets, while keeping the task language English.

The practical constraint is compute. Deploying models in resource-constrained environments
motivates small models (at most 4B parameters under the benchmark rules). The research question
is therefore:

> *Can a 1B-parameter open-weight model be fine-tuned on a single Colab T4 to produce exact tool
> calls for unseen African-context requests, and how much does QLoRA improve over prompting?*

Contributions of this study:

1. A reproducible QLoRA pipeline for Gemma 3 1B with one versioned configuration file, fixed
   seeds, and automated data validation.
2. A rigorous evaluation protocol with a stratified held-out validation split, an
   implementation of the official exact-match scorer, and a transparent error analysis.
3. A documented analysis of failure modes (wrong tool, missed value, invented value, wrong call
   count) that separates representational failures from formatting failures.

## 2. Related work

**Tool calling with language models.** Toolformer [Schick et al., 2023] showed that language
models can learn when and how to call external APIs through self-supervision. Gorilla [Patil et
al., 2023] scaled API calling to thousands of functions and highlighted the need for accurate
argument construction. Surveys of tool learning with foundation models [Qin et al., 2023]
categorise the problem into tool selection, parameter generation and execution feedback. In
this project the tools and their JSON schemas are provided at inference time, so the core
challenge is tool selection and faithful parameter extraction under missing information.

**Parameter-efficient fine-tuning.** LoRA [Hu et al., 2022] freezes the base weights and trains
low-rank adapters, making fine-tuning feasible on a single GPU. QLoRA [Dettmers et al., 2023]
combines LoRA with 4-bit NF4 quantisation of the base model, enabling a 1B model to be fine-tuned
within the 16 GB of an NVIDIA T4. We use this recipe with loss computed only on the assistant
answer tokens.

**Small models and structured decoding.** Gemma 3 [Gemma Team, 2025] provides open-weight models
at 1B scale, and FunctionGemma (Google, 2025) targets function calling in a 270M model. Structured
extraction is further supported by grammar-guided decoding [Willard & Louf, 2023], which is a
natural extension of the schema-safe post-processing used here.

**African NLP.** The Masakhane initiative [Orife et al., 2020] demonstrated the value of open,
reproducible benchmarks and community-driven datasets for African languages. Our benchmark
models African contexts in English; extending evaluation to African languages is future work.

## 3. Dataset and task formulation

The benchmark is provided by the African SLM Tool Calling Hackathon. Each labelled example
contains a request `r`, a set of 4–6 offered tool names `T_r` (the relevant tool plus
distractors), and a gold answer. Let the 10 tool schemas be `S`. The task is to predict an
ordered list of calls `[(tool_1, params_1), ..., (tool_k, params_k)]` such that:

- each `tool_i` belongs to `T_r`;
- each `params_i` contains exactly the parameters declared by `S[tool_i]`;
- every parameter value is copied from `r` in the benchmark format, or is `null` when the
  request does not state it;
- calls are ordered as requested.

Dataset statistics, verified by `src/data_loader.py` (notebook 01):

| Split | Examples | Labels |
|---|---:|---|
| Train | 15,000 | request + offered tools + gold answer + scenario metadata |
| Dev | 2,000 | request + offered tools only |
| Test | 4,000 (hidden) | request + offered tools only |

Training scenarios are distributed across three categories: 60% single-action (`single`), 20%
missing-information (`missing_info`, with one or more `null` parameters) and 20% multi-action
(`multiple`, up to three ordered calls). They span nine countries, six language styles (formal,
casual, local, chat shorthand, short, detailed) and ten tools. The dev and test splits use
unseen templates, names, neighbourhoods, towns and markets, so the benchmark tests
generalisation rather than memorisation.

**Metric.** Exact-match accuracy is computed as the fraction of examples whose predicted call
list equals the gold call list after the official normalisation: text ignores case, punctuation
and extra spaces; numbers are compared numerically; `null` parameters are dropped; a one-call
list equals a single call object; multi-call order matters. We implement this scorer in
`src/evaluate.py` and verify it with unit tests.

## 4. Methodology

### 4.1 Prompt design

Each request is rendered as a chat conversation with two messages. The system message contains
extraction rules derived from `data/README.md` (null semantics, currency ISO codes, phone and
meter formats, date and time formats, reminder task extraction, shared values across actions)
followed by the offered tools only, each with its description and parameter schema. The user
message is the raw request. A shorter `minimal` prompt variant is implemented in
`src/prompt_builder.py` for prompt-style ablations.

### 4.2 Zero-shot baseline

Gemma 3 1B (`google/gemma-3-1b-it`) is loaded in 4-bit NF4 and prompted zero-shot with greedy
decoding (`do_sample=False`, `max_new_tokens=384`) on the 300-example validation split
(notebook 02). No examples are added to the prompt in the main baseline.

### 4.3 QLoRA fine-tuning

The adapter is trained with the configuration in `configs/qlora_gemma_1b.yaml`:

| Hyper-parameter | Value |
|---|---|
| Base model | `google/gemma-3-1b-it` |
| Quantisation | NF4 4-bit, double quantisation, compute dtype fp16 on T4 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| LoRA target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Epochs | 1 |
| Per-device batch size | 2 |
| Gradient accumulation steps | 8 (effective batch 16) |
| Learning rate / schedule | 1e-4, cosine, warmup ratio 0.03 |
| Weight decay / max grad norm | 0.0 / 0.3 |
| Optimiser | `paged_adamw_8bit` |
| Max sequence length | 1536 (no silent truncation; longer rows raise an error) |
| Seed | 2026 |

Prompts are tokenised with the chat template; the prompt tokens are masked with `-100` so that
cross-entropy loss is computed on the assistant JSON answer tokens only. The adapter, training
log and resolved configuration are saved to the output directory; adapters (not merged weights)
are stored.

### 4.4 Decoding and schema-safe post-processing

At inference time the model is switched to evaluation mode and decoded greedily. The generated
text is parsed with the official `submission_utils.parse_model_json` and coerced with
`coerce_prediction`: a tool not offered for the request is rejected, missing schema fields are
filled with `null`, and numeric/string types are coerced according to `tools.json`. If parsing
or validation fails, a schema-shaped fallback (first offered tool with all parameters `null`) is
used and counted; the fallback never guesses a value.

### 4.5 Error taxonomy

For each incorrect prediction, `src/evaluate.py` assigns the first applicable category:

| Error type | Definition |
|---|---|
| `invalid_format` | output is not parseable as a call object or list of call objects |
| `wrong_call_count` | number of calls differs from the gold answer |
| `wrong_tool` | tool sequence differs from the gold answer (same count) |
| `missed_value` | a gold parameter value is present but predicted as `null` |
| `invented_value` | gold parameter is `null` but the model predicted a value |
| `wrong_value` | both values are present but differ (e.g. wrong amount or recipient) |

This taxonomy distinguishes hallucination (`invented_value`) from extraction or computation
errors (`missed_value`, `wrong_value`), which is the central safety concern for financial tools.

## 5. Experimental protocol

1. **Split.** Before training, 100 examples per category (300 total) are held out from the
   official training set using `split_validation(train_rows, per_category=100, seed=2026)`.
   The remaining 14,700 rows form the training pool. The dev split remains unlabelled and is
   only used to generate the Codabench submission.
2. **Conditions.** (a) Zero-shot baseline on the validation split; (b) QLoRA adapter trained on
   the 14,700-row training pool and evaluated on the same validation split.
3. **Final submission.** Optionally retrain the same configuration on all 15,000 training rows
   (`FINAL_TRAIN_ON_ALL = True` in notebook 03) and generate a second dev submission.
4. **Hardware.** Google Colab, NVIDIA T4 GPU (16 GB VRAM). Plan 10–15 min for the baseline and
   about 2–3 h for notebook 03: 45–90 min for QLoRA training followed by greedy generation on
   300 validation and 2,000 dev requests. The adapter is saved to disk right after training, so
   the dev-generation step reloads it and can be resumed in a fresh session if Colab disconnects.
5. **Reproducibility.** Seeds are fixed in Python, NumPy and PyTorch (`src/seeding.py`). The
   resolved environment is recorded with `pip freeze > results/environment.lock.txt`.

## 6. Results

> **To be completed after running notebooks 02, 03 and 04 on a Colab T4.** Fill each cell from
> `results/evaluation_comparison.json`.

### 6.1 Overall exact match

| Condition | Exact match | Tool-sequence accuracy | Valid format | Fallback rate |
|---|---|---|---|---|
| Zero-shot (structured prompt) | TBD | TBD | TBD | TBD |
| QLoRA (structured prompt) | TBD | TBD | TBD | TBD |

### 6.2 Exact match by scenario category

| Condition | Single | Missing info | Multiple |
|---|---|---|---|
| Zero-shot | TBD | TBD | TBD |
| QLoRA | TBD | TBD | TBD |

### 6.3 Exact match by primary tool

| Tool | Zero-shot | QLoRA |
|---|---|---|
| `send_money` | TBD | TBD |
| `buy_airtime` | TBD | TBD |
| `buy_data` | TBD | TBD |
| `check_balance` | TBD | TBD |
| `buy_electricity_token` | TBD | TBD |
| `report_outage` | TBD | TBD |
| `get_crop_price` | TBD | TBD |
| `get_weather` | TBD | TBD |
| `convert_currency` | TBD | TBD |
| `set_reminder` | TBD | TBD |

### 6.4 Training cost

| Quantity | Value |
|---|---|
| Training examples | 14,700 |
| Wall-clock training time (T4) | TBD |
| Final training loss | TBD |
| Adapter size on disk | TBD |

### 6.5 Exploratory CPU smoke run (not the official protocol)

Because the local machine has no CUDA GPU, the official Gemma 3 1B notebook could not be
executed. To check the pipeline end-to-end before a Colab T4 run, the same `src/` modules were
tested on CPU with `HuggingFaceTB/SmolLM2-135M-Instruct`, a 150-example balanced training
subset (50 per category), a 30-example validation split (10 per category), the `minimal` prompt
and fp32 LoRA (r=8, alpha=16, dropout 0.05, lr 3e-4, 2 epochs, effective batch 8; 38 optimizer
steps, 31.6 min on 6 CPU cores, final training loss 0.663). These numbers are exploratory only
and are not comparable to the official protocol or leaderboard.

| Condition (n = 30) | Exact match | Tool-sequence accuracy | Fallback count | Valid format |
|---|---:|---:|---:|---:|
| Zero-shot SmolLM2-135M | 0.033 (1/30) | 0.133 (4/30) | 30 | 1.000 (after fallback) |
| LoRA SmolLM2-135M | 0.100 (3/30) | 0.300 (9/30) | 1 | 1.000 |

| Error type | Zero-shot | LoRA |
|---|---:|---:|
| `wrong_tool` | 16 | 11 |
| `wrong_call_count` | 10 | 10 |
| `missed_value` | 3 | 1 |
| `invented_value` | 0 | 4 |
| `wrong_value` | 0 | 1 |

In the zero-shot condition all 30 raw generations failed JSON parsing and the single correct
answer came from the schema-shaped fallback (first offered tool, all parameters `null`), so the
apparent format validity is an artifact of post-processing. After LoRA training, 29/30 outputs
parsed directly (1 fallback) and accuracy improved on single-action requests (3/10 vs 0/10),
while missing-information and multi-action requests remained at 0/10. The emergence of
`invented_value` errors (4/30) is the most consequential failure mode for financial tools and
motivates the safety discussion. Artifacts: `results/cpu_smoke/local_cpu_smoke_results.json`.

## 7. Error analysis

> **To be completed from notebook 04** (`error_breakdown` in
> `results/evaluation_comparison.json`).

| Error type | Zero-shot count (share) | QLoRA count (share) |
|---|---|---|
| `invalid_format` | TBD | TBD |
| `wrong_call_count` | TBD | TBD |
| `wrong_tool` | TBD | TBD |
| `missed_value` | TBD | TBD |
| `invented_value` | TBD | TBD |
| `wrong_value` | TBD | TBD |

Qualitative examples of each error type are printed by notebook 04 and should be discussed in
the final version of this report, with particular attention to `invented_value` errors on
financial tools (currency inferred from country or provider, for example).

## 8. Limitations

- **Language coverage.** Requests are in English; the benchmark does not test African languages.
  Conclusions apply to African *contexts*, not to multilingual understanding.
- **Strict metric.** Exact match penalises semantically equivalent strings that differ in
  surface form, so reported accuracy is a lower bound on functional correctness.
- **Single validation split.** The 300-example split gives roughly ±5 percentage points of
  binomial uncertainty at 80% accuracy; no multi-seed variance is reported yet.
- **Model scope.** Only Gemma 3 1B is studied; comparisons with 270M/4B models or FunctionGemma
  are future work.
- **Adapter not merged.** Evaluation uses the base model plus LoRA adapter; results may differ
  slightly after merging or with other quantisation formats.

## 9. Ethical considerations

All names, phone numbers, meter numbers and accounts in the dataset are synthetic. No personal
data is collected, no external API is called during prediction, and no secret is stored in the
repository. The tools include financial and utility actions; this work evaluates predictions
offline and should not be used to execute real transactions without human oversight, especially
given the `invented_value` failure mode. The code is released under the MIT License.

## 10. Reproducibility statement

- Repository: `https://github.com/maick-code/airf-slm-tool-calling-hackathon`
- Configuration: `configs/qlora_gemma_1b.yaml` (copied next to every adapter as `qlora_config.json`)
- Seeds: 2026 for the validation split and training (`src/seeding.py`); 2026 documented in notebooks
- Environment: `requirements.txt`; exact resolved versions to be saved in
  `results/environment.lock.txt`
- Test suite: `python -m pytest -q` (CPU only, no GPU required)
- Notebooks: 01 exploration → 02 baseline → 03 QLoRA → 04 evaluation and error analysis

## 11. Conclusion and future work

This project provides a reproducible protocol to measure how far a 1B model can go on exact
tool calling in African contexts when fine-tuned with QLoRA on a single T4 GPU, together with a
transparent error analysis. Pending results will be filled from the executed notebooks. Future
work includes multi-seed evaluation, a 270M/4B model-size comparison, prompt-style ablations
(including few-shot prompting), synthetic data augmentation as allowed by the benchmark rules,
constrained decoding [Willard & Louf, 2023], and evaluation on African-language requests.

## References

- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023. arXiv:2305.14314.
- Gemma Team (2025). *Gemma 3 Technical Report*. arXiv:2503.19786.
- Google (2025). *FunctionGemma: a small function-calling model*. Google AI for Developers.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022. arXiv:2106.09685.
- Orife, I., et al. (2020). *Masakhane — Machine Translation For Africa*. arXiv:2003.11529.
- Patil, S. G., Zhang, T., Wang, X., & Gonzalez, J. E. (2023). *Gorilla: Large Language Model Connected with Massive APIs*. arXiv:2305.15334.
- Qin, Y., Liang, S., Ye, Y., Zhu, K., Yan, L., Lu, Y., Lin, Y., Cong, X., Tang, X., Qian, B., et al. (2023). *Tool Learning with Foundation Models*. arXiv:2304.08354.
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools*. NeurIPS 2023. arXiv:2302.04761.
- Willard, B. T., & Louf, R. (2023). *Efficient Guided Generation for Large Language Models*. arXiv:2307.09702.
