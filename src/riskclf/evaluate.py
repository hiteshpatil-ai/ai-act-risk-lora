"""Evaluate a local model (base or base + LoRA adapter) on the hand-written test set.

    python -m riskclf.evaluate --name "base zero-shot"
    python -m riskclf.evaluate --name "base few-shot" --few-shot
    python -m riskclf.evaluate --name "LoRA fine-tuned" --adapter outputs/adapter

Each run writes predictions and metrics to results/ and adds a row to
results/summary.json; `python -m riskclf.evaluate --table` prints the comparison.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from .compat import dtype_kwarg
from .generate import read_jsonl
from .prompts import messages
from .scoring import score, table


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def save_run(out: Path, name: str, gold: list[dict], outputs: list[str], extra: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    metrics = {**score(gold, outputs), **extra}
    slug = slugify(name)
    with open(out / f"predictions_{slug}.jsonl", "w", encoding="utf-8") as f:
        for g, o in zip(gold, outputs):
            f.write(
                json.dumps(
                    {"text": g["text"], "gold_tier": g["tier"], "gold_reference": g["reference"], "output": o}, ensure_ascii=False
                )
                + "\n"
            )
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary[name] = metrics
    summary_path.write_text(json.dumps(summary, indent=2))
    return metrics


def generate_local(model_name: str, adapter: str | None, rows: list[dict], few_shot: bool, batch: int) -> tuple[list[str], float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **dtype_kwarg(dtype), device_map="auto" if cuda else None)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    prompts = [tok.apply_chat_template(messages(r["text"], few_shot), tokenize=False, add_generation_prompt=True) for r in rows]
    outputs: list[str] = []
    t0 = time.time()
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        inputs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}  # some tokenizers add token_type_ids
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
        outputs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return outputs, (time.time() - t0) / len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="row label in the results table")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", help="path or Hub id of a LoRA adapter")
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--table", action="store_true", help="print the comparison table and exit")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N examples (smoke tests)")
    a = ap.parse_args()

    if a.table:
        print(table(json.loads((a.out / "summary.json").read_text())))
        return
    rows = read_jsonl(a.data)
    if a.limit:
        rows = rows[: a.limit]
    outputs, sec = generate_local(a.model, a.adapter, rows, a.few_shot, a.batch)
    m = save_run(
        a.out,
        a.name,
        rows,
        outputs,
        {"model": a.model, "adapter": a.adapter, "few_shot": a.few_shot, "seconds_per_example": round(sec, 3)},
    )
    print(
        json.dumps(
            {k: m[k] for k in ("json_valid", "tier_accuracy", "macro_f1", "reference_accuracy", "under_classified")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
