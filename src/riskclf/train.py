"""LoRA fine-tuning on a single GPU (a free Colab T4 is enough for a 1.5B model).

python -m riskclf.train --model Qwen/Qwen2.5-1.5B-Instruct --out outputs/adapter
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .compat import dtype_kwarg
from .features import build_features
from .generate import read_jsonl

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("outputs/adapter"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests only")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    set_seed(a.seed)
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    fp16 = cuda and not bf16  # T4 has no bf16; CPU (smoke tests) trains in fp32
    dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, **dtype_kwarg(dtype), device_map="auto" if cuda else None)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    def to_ds(path: Path) -> Dataset:
        rows = [build_features(tok, ex, a.max_len) for ex in read_jsonl(path)]
        return Dataset.from_list(rows)

    train_ds, val_ds = to_ds(a.train), to_ds(a.val)
    steps_per_epoch = math.ceil(len(train_ds) / (a.batch * a.grad_accum))
    total_steps = a.max_steps if a.max_steps > 0 else math.ceil(steps_per_epoch * a.epochs)
    warmup = max(1, round(0.05 * total_steps))  # warmup_ratio was removed in transformers v5; steps work in v4 and v5
    args = TrainingArguments(
        output_dir=str(a.out.parent / "checkpoints"),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        weight_decay=0.0,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        bf16=bf16,
        fp16=fp16,
        report_to="none",
        seed=a.seed,
        max_steps=a.max_steps,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.out))
    tok.save_pretrained(str(a.out))
    history = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    meta = {
        "base_model": a.model,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "epochs": a.epochs,
        "learning_rate": a.lr,
        "lora_rank": a.rank,
        "lora_alpha": a.alpha,
        "batch": a.batch,
        "grad_accum": a.grad_accum,
        "trainable_params": trainable,
        "total_params": total,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_minutes": round(minutes, 1),
        "history": history,
    }
    (a.out / "training_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved adapter to {a.out} in {minutes:.1f} min")


if __name__ == "__main__":
    main()
