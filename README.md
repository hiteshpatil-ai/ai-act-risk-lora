# EU AI Act risk classifier: LoRA fine-tuning of a 1.5B open model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hiteshpatil-ai/ai-act-risk-lora/blob/main/notebooks/train_colab.ipynb)

A small open model (Qwen2.5-1.5B-Instruct) fine-tuned with LoRA to do one narrow job: read a description of an AI system and return its **EU AI Act risk tier and the provision behind it**, as strict JSON.

```
Input:  "A ride-hailing app that automatically deactivates drivers whose ratings fall below a threshold."
Output: {"risk_tier": "high", "reference": "Annex III 4(b)",
         "reason": "makes or supports decisions on promotion, termination, task allocation or monitoring of workers"}
```

The base model, the base model with few-shot examples and the fine-tuned model are compared on the **same hand-written test set** that the training data never touches. A large-model baseline script is included but has not been run yet (see Next steps).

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

Hand-written test set, 60 examples. Training: 407 examples, 3 epochs, **25.6 min on a free Colab Tesla T4**, 18.5M trainable parameters (**1.18%** of 1.56B).

| Model | Valid JSON | Tier accuracy | Macro-F1 | Reference accuracy | Under-classified |
|---|---|---|---|---|---|
| Qwen2.5-1.5B base, zero-shot | 100% | 40% | 0.28 | 18% | 17/60 |
| Qwen2.5-1.5B base, few-shot | 100% | 45% | 0.35 | 28% | 27/60 |
| **Qwen2.5-1.5B + LoRA** | 98% | **73%** | **0.70** | 32% | **8/60** |
| **Qwen2.5-1.5B + LoRA + provision lookup** | 98% | **75%** | **0.73** | **68%** | **7/60** |

Per-tier F1 for the fine-tuned model: prohibited 0.81, high 0.71, minimal 0.83, limited 0.46.

Training loss fell from 1.49 to 0.04; validation loss went 0.193 → 0.054 → 0.044 over the three epochs. Validation data comes from the same generator as training, so the hand-written test set is the real measure of generalisation.

### What the numbers show

**The base model cannot use the label space.** Zero-shot it called 34 of 60 systems "prohibited"; with few-shot examples it swung to calling 39 "minimal", and it labelled only 2 of 24 high-risk systems as high. Few-shot examples raised accuracy slightly (40% → 45%) but made the costly error worse: under-classification rose from 17 to 27. A 1.5B model does not know Annex III, and a few examples in the prompt cannot teach it.

**Fine-tuning taught the categories, not the citation numbers.** The fine-tuned model's `reason` field reproduced the description of the correct *kind* of system far more often than its `reference` was right. For example, it described a car loan as "evaluates creditworthiness…" but cited "Annex III 3(b)" (education) instead of "Annex III 5(b)". Provision numbers are arbitrary strings with about 11 training examples each, and similar-looking tokens ("3(b)", "5(b)", "7(d)") get mixed up.

**So the provision is now looked up in code.** When the model's reason matches a taxonomy category, tier and reference are taken from the taxonomy (`scoring.lookup_from_reason`, `scripts/lookup_rescore.py`). On the same saved outputs, with no retraining, reference accuracy rose from **32% to 68%** and under-classification fell from 8 to 7. The lesson generalises: let a small model choose from a fixed set of labels, and map the labels to anything structured in deterministic code.

**Remaining errors sit on real boundaries or unseen phrasing:**

| Error type | Examples |
|---|---|
| Boundary cases inside the Act | retrospective face matching in a casino and customer emotion recognition called *prohibited* (they are high-risk: the prohibitions cover real-time police use and emotion recognition at work or school) |
| Phrasing the templates never used | "AI receptionist", "WhatsApp assistant", "virtual agent" not recognised as chatbots (limited-tier recall 33%) |
| Under-classified high-risk | ride-hailing driver deactivation → minimal; ML safety component in an industrial press → minimal; judicial research tool → limited |
| Formatting | 1 of 60 outputs was invalid JSON (an unclosed string) |

## Next steps

1. **Train on category labels directly.** Output `{"category": "credit_scoring"}` and derive tier, reference and reason in code, as the lookup already does after the fact.
2. **More varied training text.** Paraphrase the generated examples with a larger model so that "receptionist", "WhatsApp assistant" and "virtual agent" appear alongside "chatbot".
3. **Constrained decoding** (JSON-schema or grammar-constrained generation) to make invalid JSON impossible.
4. **Large-model baseline.** `scripts/eval_gemini.py` is ready, to compare accuracy, latency and cost per 1,000 classifications against the 0.66 s per example measured for the 1.5B model on a T4.

## Run it

**Colab (free T4):** click the badge above, choose **Runtime → Change runtime type → T4 GPU**, then **Run all** (about 35–45 minutes). The notebook evaluates the base model, trains, evaluates the fine-tuned model, optionally runs the Gemini baseline and pushes the adapter to the Hugging Face Hub, then downloads `results/`.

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

Run without a GPU or model download: taxonomy consistency, the reason → provision lookup, deterministic generation, committed data matching the generator, test-set leakage, prompt masking (only answer tokens trained), JSON parsing of messy outputs, reference normalisation and the metrics. The training and evaluation scripts were also smoke-tested end to end on a tiny randomly initialised Qwen2-architecture model with both transformers 4.46 and 5.27.

## Project layout

```
src/riskclf/
  taxonomy.py   37 categories → tier, provision, reason, generator templates
  generate.py   seeded train/val generation
  prompts.py    system prompt, few-shot examples, JSON target
  features.py   chat-template tokenisation with prompt masking
  train.py      LoRA fine-tuning (transformers Trainer + peft)
  evaluate.py   batched greedy evaluation, predictions + summary.json
  scoring.py    robust JSON parsing, metrics, provision lookup, comparison table
  compat.py     transformers 4.x / 5.x shims
scripts/eval_gemini.py      large-model few-shot baseline
scripts/lookup_rescore.py   rescore saved predictions with the provision lookup
notebooks/train_colab.ipynb
data/          train.jsonl, val.jsonl, test.jsonl (hand-written)
results/       metrics, predictions and training log from the Colab run
```

## Limitations

- One description gets one primary tier. Real systems can carry several obligations at once (e.g. a high-risk chatbot is also under Art. 50(1)).
- Training data is template-generated; the hand-written test set measures how well that transfers, but production use would need expert-labelled real descriptions.
- The Article 6(3) derogation (Annex III systems that pose no significant risk) is not modelled.
