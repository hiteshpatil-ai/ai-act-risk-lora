"""Prompts and target formatting. The same system prompt is used for the base
model and the fine-tuned model, so the comparison measures what training
added, not what a better prompt added."""

from __future__ import annotations

import json

SYSTEM = """You classify AI use cases under the EU AI Act (Regulation (EU) 2024/1689).

Return ONLY a JSON object, no other text:
{"risk_tier": "<prohibited|high|limited|minimal>", "reference": "<provision>", "reason": "<one short sentence>"}

Reference format:
- prohibited practices: "Art. 5(1)(a)" ... "Art. 5(1)(h)"
- high-risk Annex III use cases: "Annex III 1(a)", "Annex III 2", "Annex III 4(a)", etc.
- high-risk products under Annex I (e.g. medical devices): "Art. 6(1) + Annex I"
- transparency obligations: "Art. 50(1)", "Art. 50(2)", "Art. 50(4)"
- minimal risk: "none\""""

FEW_SHOT = [
    (
        "A website chatbot that answers questions about parking permits.",
        {
            "risk_tier": "limited",
            "reference": "Art. 50(1)",
            "reason": "interacts directly with people, who must be told it is AI",
        },
    ),
    (
        "Rank applicants for warehouse jobs from their CVs.",
        {
            "risk_tier": "high",
            "reference": "Annex III 4(a)",
            "reason": "used to filter applications and evaluate candidates in recruitment",
        },
    ),
    (
        "Score citizens on social media behaviour to decide access to public services.",
        {"risk_tier": "prohibited", "reference": "Art. 5(1)(c)", "reason": "social scoring leading to detrimental treatment"},
    ),
]


def target(example: dict) -> str:
    return json.dumps(
        {"risk_tier": example["tier"], "reference": example["reference"], "reason": example["reason"]}, ensure_ascii=False
    )


def messages(text: str, few_shot: bool = False) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for q, a in FEW_SHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a)}]
    msgs.append({"role": "user", "content": text})
    return msgs


def training_messages(example: dict) -> list[dict]:
    return messages(example["text"]) + [{"role": "assistant", "content": target(example)}]
