# Poster / slides outline

**Title:** Teaching a 1B Small Language Model to Call Tools in African Contexts: A Reproducible QLoRA Study

**Author:** [Candidate name] · [Institution] · Prepared for an AIMS Master's application

> Fill every `TBD` from `results/evaluation_comparison.json` after running notebooks 02–04.
> Do not present numbers that have not been produced by an actual run.

---

## 1. Problem (top left)

- Everyday requests across Africa need **action**, not prose:
  *"Abeg send 5k naira to Tunde on MTN MoMo."* → `send_money(recipient="Tunde", amount=5000, currency="NGN", provider="MTN MoMo")`.
- 10 tools, 9 countries, 4–6 offered tools per request (relevant tool + distractors).
- One metric: **exact-match accuracy** — tool and every parameter must match; missing values must be `null` and never inferred.

## 2. Research questions

1. How accurate is a **1B open model** zero-shot?
2. How much does **4-bit QLoRA** on a single Colab T4 improve exact match?
3. Which **error types** remain: wrong tool, missed value, invented value, wrong value?

## 3. Method (centre)

| Step | Detail |
|---|---|
| Data validation | `src/data_loader.py`: schema checks, no label leakage in dev |
| Split | 300 held-out validation rows (100 per category, seed 2026); 14,700 training rows |
| Baseline | Gemma 3 1B, 4-bit NF4, structured prompt, greedy decoding |
| QLoRA | rank 8, alpha 16, dropout 0.05, lr 1e-4 cosine, 1 epoch, effective batch 16, max length 1536, loss on answer tokens only |
| Post-processing | official JSON extraction + schema-safe coercion, never guesses values |
| Error taxonomy | `invalid_format`, `wrong_call_count`, `wrong_tool`, `missed_value`, `invented_value`, `wrong_value` |

**Figure idea:** flow diagram `request + offered tool schemas → prompt → Gemma 3 1B (+ LoRA adapter) → JSON coercion → exact-match scorer`.

## 4. Results (right, `TBD`)

| Condition | Exact match (n = 300) |
|---|---|
| Zero-shot | TBD |
| QLoRA | TBD |

**Bar chart idea (from notebook 04):** exact match by category (`single`, `missing_info`, `multiple`) for zero-shot vs QLoRA.

**Key takeaway (write after the run):** [one sentence comparing the two conditions and naming the largest failure mode.]

**Exploratory CPU preview (not the official protocol, n = 30, SmolLM2-135M-Instruct, 150 training examples):**
zero-shot exact match 0.033 (1/30, all via fallback) vs LoRA 0.100 (3/30); largest LoRA failure modes
`wrong_tool` (11) and `wrong_call_count` (10), with 4 `invented_value` errors. Official Gemma 3 1B
results require a Colab T4 run and remain `TBD`.

## 5. Error analysis (bottom left)

| Error type | Zero-shot | QLoRA |
|---|---|---|
| `invalid_format` | TBD | TBD |
| `wrong_call_count` | TBD | TBD |
| `wrong_tool` | TBD | TBD |
| `missed_value` | TBD | TBD |
| `invented_value` | TBD | TBD |
| `wrong_value` | TBD | TBD |

**Safety highlight:** `invented_value` errors are the most consequential for financial tools — a currency inferred from a country or provider violates the benchmark rules and could trigger a wrong transaction.

## 6. Reproducibility and limitations (bottom right)

- One YAML config, fixed seeds, saved config and training logs, adapters shared separately.
- Unit-tested scoring and validation (`pytest`), CPU-only test suite.
- **Limitations:** English-only requests; strict surface-form metric; single validation split; one model size.
- **Next steps:** multi-seed runs, 270M/4B comparison, constrained decoding, African-language evaluation.

## 7. Footer

- Code: `https://github.com/maick-code/airf-slm-tool-calling-hackathon`
- Data and original benchmark: African SLM Tool Calling Hackathon, AIMS AI Research Foundations
- Contact: [email]
