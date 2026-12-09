"""Prompt masking, checked with a tiny character-level tokenizer and a ChatML template
(the format Qwen2.5 uses), so it runs without downloading a model."""

import pytest

from riskclf.features import IGNORE, build_features
from riskclf.prompts import target

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class CharTokenizer:
    """Minimal stand-in: one token per character, ChatML template rendered with jinja2."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        import jinja2

        return jinja2.Template(CHATML).render(messages=messages, add_generation_prompt=add_generation_prompt)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


EX = {"text": "Screen CVs for nurses", "tier": "high", "reference": "Annex III 4(a)", "reason": "recruitment"}


def test_only_answer_tokens_are_trained():
    f = build_features(CharTokenizer(), EX)
    labelled = "".join(chr(t) for t, lab in zip(f["input_ids"], f["labels"]) if lab != IGNORE)
    assert labelled == target(EX) + "<|im_end|>\n"
    assert len(f["input_ids"]) == len(f["labels"]) == len(f["attention_mask"])
    assert f["labels"][0] == IGNORE


def test_truncation_keeps_lengths_aligned():
    f = build_features(CharTokenizer(), EX, max_len=50)
    assert len(f["input_ids"]) == len(f["labels"]) == 50


def test_template_that_rewrites_prompt_is_rejected():
    class Weird(CharTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return ("PROMPT" if add_generation_prompt else "DIFFERENT") + messages[-1]["content"]

    with pytest.raises(ValueError):
        build_features(Weird(), EX)
