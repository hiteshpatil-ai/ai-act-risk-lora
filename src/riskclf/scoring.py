"""Parse model output and score it. Pure Python so it is testable without a GPU."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

from .taxonomy import CATEGORIES, TIERS

_REASON_TO_CATEGORY = {}
for _c in CATEGORIES:  # several minimal categories share one reason; they share tier and reference too
    _REASON_TO_CATEGORY.setdefault(_c.reason, _c)


@dataclass
class Parsed:
    valid_json: bool
    tier: str | None
    reference: str | None


def parse(output: str) -> Parsed:
    """Extract the first JSON object; tolerate code fences and chatter around it."""
    text = output.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    match = re.search(r"\{.*?\}", text, re.S)
    if not match:
        return Parsed(False, None, None)
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return Parsed(False, None, None)
    tier = str(obj.get("risk_tier", "")).strip().lower()
    return Parsed(True, tier if tier in TIERS else None, obj.get("reference"))


def lookup_from_reason(output: str) -> str:
    """Post-processing: if the model's `reason` is one of the taxonomy's category descriptions,
    take tier and reference from the taxonomy instead of from the model.

    The fine-tuned model reliably learns *what kind of system* it is looking at (its reason
    reproduces the right category description) but not the arbitrary mapping to provision
    numbers. Looking the provision up in code removes that failure mode without retraining.
    Outputs whose reason is not a known description are returned unchanged.
    """
    m = re.search(r'"reason"\s*:\s*"(.*?)"\s*}', output, re.S)
    cat = _REASON_TO_CATEGORY.get(m.group(1).strip()) if m else None
    if cat is None:
        return output
    return json.dumps({"risk_tier": cat.tier, "reference": cat.reference, "reason": cat.reason})


def norm_ref(ref: str | None) -> str:
    """'Art. 5(1)(c)' == 'Article 5 (1) (c)' == 'art 5(1)(c)'; 'Annex III, point 4(a)' == 'Annex III 4(a)'."""
    if not ref:
        return ""
    r = str(ref).lower()
    r = r.replace("article", "art").replace("point", "").replace("and", "+")
    return re.sub(r"[\s.,]", "", r)


def score(gold: list[dict], outputs: list[str]) -> dict:
    assert len(gold) == len(outputs)
    parsed = [parse(o) for o in outputs]
    n = len(gold)
    tier_ok = [p.tier == g["tier"] for p, g in zip(parsed, gold)]
    ref_ok = [norm_ref(p.reference) == norm_ref(g["reference"]) for p, g in zip(parsed, gold)]

    per_tier = {}
    for t in TIERS:
        tp = sum(1 for p, g in zip(parsed, gold) if p.tier == t and g["tier"] == t)
        fp = sum(1 for p, g in zip(parsed, gold) if p.tier == t and g["tier"] != t)
        fn = sum(1 for p, g in zip(parsed, gold) if p.tier != t and g["tier"] == t)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_tier[t] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "support": sum(1 for g in gold if g["tier"] == t),
        }
    confusion = Counter((g["tier"], p.tier or "invalid") for p, g in zip(parsed, gold))
    # Under-classification is the costly error for compliance: calling a prohibited or high-risk system lower.
    order = {t: i for i, t in enumerate(TIERS)}
    under = sum(1 for p, g in zip(parsed, gold) if p.tier and order[p.tier] > order[g["tier"]])

    return {
        "n": n,
        "json_valid": round(sum(p.valid_json for p in parsed) / n, 3),
        "tier_accuracy": round(sum(tier_ok) / n, 3),
        "reference_accuracy": round(sum(ref_ok) / n, 3),
        "macro_f1": round(sum(v["f1"] for v in per_tier.values()) / len(TIERS), 3),
        "under_classified": under,
        "per_tier": per_tier,
        "confusion": {f"{g}->{p}": c for (g, p), c in sorted(confusion.items())},
    }


def table(rows: dict[str, dict]) -> str:
    """Markdown comparison table from {label: score_dict}."""
    head = "| Model | Valid JSON | Tier accuracy | Macro-F1 | Reference accuracy | Under-classified |\n|---|---|---|---|---|---|"
    lines = [head]
    for name, m in rows.items():
        lines.append(
            f"| {name} | {m['json_valid']:.0%} | {m['tier_accuracy']:.0%} | {m['macro_f1']:.2f} | "
            f"{m['reference_accuracy']:.0%} | {m['under_classified']}/{m['n']} |"
        )
    return "\n".join(lines)
