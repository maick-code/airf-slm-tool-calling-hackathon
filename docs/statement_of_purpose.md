# Statement of Purpose — AIMS Master's Programme

> **Draft template.** Replace every bracketed placeholder (`[...]`) with your own accurate
> details and adapt the wording to your personal story. Do not submit any claim that is not true
> for you. Target length: 1–2 pages.

**Candidate:** [Full name]
**Programme:** Master's in Mathematical Sciences (Machine Learning / Data Science), African
Institute for Mathematical Sciences (AIMS)
**Date:** [Date]

---

## Motivation

I want to understand how small, open language models can be made reliable enough to act on
behalf of people in resource-constrained settings. My interest comes from a concrete
observation: a model that can turn a sentence such as *"Abeg send 5k naira to Tunde on MTN
MoMo"* into a correct, structured tool call could make digital financial and agricultural
services accessible without expensive infrastructure. What makes this hard is not fluency but
precision: every parameter must come from the request, missing values must remain `null`, and a
model must never invent a currency or a recipient.

## Background

[Describe your Bachelor's degree, institution, and graduation date. Mention relevant coursework
in mathematics, probability, statistics, linear algebra, programming and machine learning.]

[Describe any project, internship or research experience. Focus on what you did, what you
learned about scientific rigour, and how it connects to tool calling, small language models or
African data. If some experience is unrelated, explain briefly what it taught you about
problem-solving or collaboration.]

## Preliminary research work

To prepare for graduate study, I built a reproducible research repository on the *African SLM
Tool Calling* benchmark, which asks models to convert everyday requests from nine African
countries into exact tool calls for ten tools (mobile money, airtime, data, electricity, crop
prices, weather, currency conversion and reminders).

My contribution is not a leaderboard score alone. I designed a scientific protocol around the
task: a stratified validation split isolated from training, a versioned QLoRA configuration for
Gemma 3 1B that runs on a single Colab T4 GPU, an implementation of the official exact-match
scorer, and an error taxonomy that separates formatting failures, wrong tool selection, missed
values, invented values and wrong values. I organised the code into a tested Python package
with a lightweight CI-style test suite, clean data validation and complete documentation of
hyper-parameters and seeds. Through this work I learned to treat data leakage, post-processing,
reproducibility and evaluation design as first-class parts of the research question rather than
implementation details.

[Once the notebooks have been executed, add one or two sentences with the real validation
results: zero-shot exact match, QLoRA exact match, and the most interesting error category.]

## Why AIMS

AIMS attracts me because its training combines advanced mathematical and statistical
foundations with hands-on research on problems that matter for Africa, and because the learning
environment is deliberately pan-African and collaborative. I want to strengthen my background
in probability, statistics and optimisation so that I can move from applying existing models to
understanding and improving them. The structured research seminar and the opportunity to learn
alongside students from across the continent are central to the training I am looking for.
[Adapt this paragraph with what specifically draws you to the AIMS campus and programme.]

## Future goals

After the Master's programme, I want to work as a researcher or applied scientist on trustworthy
NLP for African languages and financial inclusion, and to contribute to open benchmarks and
open-source tools. In the longer term, I hope to [state your goal, for example: pursue a PhD in
machine learning applied to low-resource languages / build research capacity in your home
country].

---

*Repository:* `https://github.com/maick-code/airf-slm-tool-calling-hackathon`
*Research report:* `docs/report.md`
