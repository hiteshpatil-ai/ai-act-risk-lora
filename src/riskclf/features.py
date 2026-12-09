"""Tokenisation with prompt masking: the loss is computed only on the assistant's
JSON answer, never on the system prompt or the user's text."""

from __future__ import annotations

from .prompts import training_messages

IGNORE = -100


def build_features(tokenizer, example: dict, max_len: int = 768) -> dict:
    msgs = training_messages(example)
    prompt_text = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template does not extend the prompt; cannot mask safely")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([IGNORE] * len(prompt_ids) + answer_ids)[:max_len]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}
