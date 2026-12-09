# EU AI Act risk classifier: LoRA fine-tuning of a 1.5B open model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hiteshpatil-ai/ai-act-risk-lora/blob/main/notebooks/train_colab.ipynb)

A small open model (Qwen2.5-1.5B-Instruct) fine-tuned with LoRA to do one narrow job: read a description of an AI system and return its **EU AI Act risk tier and the provision behind it**, as strict JSON.

```
Input:  "A ride-hailing app that automatically deactivates drivers whose ratings fall below a threshold."
Output: {"risk_tier": "high", "reference": "Annex III 4(b)",
         "reason": "makes or supports decisions on promotion, termination, task allocation or monitoring of workers"}
```

The base model, the base model with few-shot examples, the fine-tuned model and a large API model are compared on the **same hand-written test set** that the training data never touches.

> This is an engineering project, not legal advice. Real classification needs the full Regulation (EU) 2024/1689, the Article 6(3) derogations and the Commission's guidelines.

## Why fine-tune for this (and not just prompt or RAG)

| Need | Why fine-tuning fits |
|---|---|
| Strict, machine-readable output | Downstream systems need valid JSON with a fixed vocabulary every time, not "usually" |
| A narrow, stable label space | 4 tiers and 29 distinct provisions: a skill and a format, not open-ended facts |
| Cheap, private inference | A 1.5B model runs on a laptop or a small GPU; descriptions of unreleased products never leave the company |
| Facts that change | Not this: for the Act's text itself, use retrieval (see [rag-pdf-chatbot](https://github.com/hiteshpatil-ai/rag-pdf-chatbot)) |

## Label scheme

| Tier | Provision | Examples in the taxonomy |
|---|---|---|
| `prohibited` | Art. 5(1)(a)–(h) | manipulation, exploiting vulnerabilities, social scoring, profiling-only crime prediction, face scraping, emotion recognition at work/school, sensitive biometric categorisation, real-time remote biometric ID for law enforcement |
| `high` | Annex III 1–8, Art. 6(1) + Annex I | remote biometric ID, emotion recognition elsewhere, critical infrastructure, admissions, grading, proctoring, recruitment, worker management, public benefits, credit scoring, life/health insurance pricing, emergency triage, re-offending risk, migration, justice, elections, medical devices |
| `limited` | Art. 50(1), (2), (4) | chatbots, synthetic media, deepfakes, AI-written public-interest news |
| `minimal` | none | spam filters, forecasting, game AI, writing tools, routing, recommendations, maintenance, fraud detection |

The taxonomy (`src/riskclf/taxonomy.py`) has 37 categories and encodes several edge cases that trip up general models:

- emotion recognition is **prohibited** at work or school, but **high-risk** for customers
- fraud detection is expressly **excluded** from the credit-scoring use case
- real-time biometric identification is prohibited for **law enforcement**, while retrospective identification is high-risk

## Data

| Split | Size | How it was made |
|---|---|---|
| train | 407 | generated from the taxonomy: per-category templates × slot values × request framings, with organisations that fit the use case; seeded and reproducible (`python -m riskclf.generate`) |
| val | 37 | same generator, held out per category (used for eval loss during training) |
| **test** | **60** | **written by hand**: different wording and domains (Irish context, toys, casinos, ride-hailing, BNPL…), all 37 categories, 4 marked as tricky edge cases |

The test suite checks the test set for leakage: every test example's best word-overlap (Jaccard) with any training example must stay below 0.6, and the few-shot examples used in prompts are not in the test set.

## Training

LoRA on all attention and MLP projections (`q,k,v,o,gate,up,down`), rank 16, alpha 32, dropout 0.05; 3 epochs, learning rate 2e-4 with cosine decay and 5% warmup, effective batch 16, fp16 on a T4. Loss is computed **only on the JSON answer tokens**: the system prompt and the user's text are masked (`src/riskclf/features.py`), so training effort goes into the output, not into memorising the prompt.

The same system prompt is used for every model, so the comparison measures what training added, not what a better prompt added.

## Evaluation

| Metric | Meaning |
|---|---|
| Valid JSON | output parses and has a recognised tier |
| Tier accuracy, macro-F1 | correct tier; F1 averaged over the 4 tiers so the small classes count |
| Reference accuracy | correct provision, e.g. `Annex III 4(a)` (normalised: "Article 5 (1)(c)" = "Art. 5(1)(c)") |
| **Under-classified** | predicted a *lower* tier than the truth, e.g. calling a prohibited system high-risk. This is the costly error for compliance, so it is reported separately |

### Results

<!-- Filled in from results/summary.json after the Colab run -->

| Model | Valid JSON | Tier accuracy | Macro-F1 | Reference accuracy | Under-classified |
|---|---|---|---|---|---|
| Qwen2.5-1.5B base, zero-shot | | | | | |
| Qwen2.5-1.5B base, few-shot | | | | | |
| **Qwen2.5-1.5B + LoRA, zero-shot** | | | | | |
| Gemini few-shot | | | | | |

## Run it

**Colab (free T4):** click the badge above, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. The notebook evaluates the base model, trains, evaluates the fine-tuned model, optionally runs the Gemini baseline and pushes the adapter to the Hugging Face Hub, then downloads `results/`.

**Locally (any CUDA GPU):**

```bash
pip install -e ".[train,gemini,dev]"
python -m riskclf.evaluate --name "base zero-shot"
python -m riskclf.train --out outputs/adapter
python -m riskclf.evaluate --name "LoRA" --adapter outputs/adapter
python -m riskclf.evaluate --table
```

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

Run without a GPU or model download: taxonomy consistency, deterministic generation, committed data matching the generator, test-set leakage, prompt masking (only answer tokens trained), JSON parsing of messy outputs, reference normalisation and the metrics. The training and evaluation scripts were also smoke-tested end to end on a tiny randomly initialised Qwen2-architecture model with both transformers 4.46 and 5.27.

## Project layout

```
src/riskclf/
  taxonomy.py   37 categories → tier, provision, reason, generator templates
  generate.py   seeded train/val generation
  prompts.py    system prompt, few-shot examples, JSON target
  features.py   chat-template tokenisation with prompt masking
  train.py      LoRA fine-tuning (transformers Trainer + peft)
  evaluate.py   batched greedy evaluation, predictions + summary.json
  scoring.py    robust JSON parsing, metrics, comparison table
  compat.py     transformers 4.x / 5.x shims
scripts/eval_gemini.py   large-model few-shot baseline
notebooks/train_colab.ipynb
data/          train.jsonl, val.jsonl, test.jsonl (hand-written)
results/       metrics and predictions from the Colab run
```

## Limitations

- One description gets one primary tier. Real systems can carry several obligations at once (e.g. a high-risk chatbot is also under Art. 50(1)).
- Training data is template-generated; the hand-written test set measures how well that transfers, but production use would need expert-labelled real descriptions.
- The Article 6(3) derogation (Annex III systems that pose no significant risk) is not modelled.
