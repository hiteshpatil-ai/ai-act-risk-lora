"""Generate training / validation examples from the taxonomy.

Deterministic (seeded) so the dataset in the repo can be regenerated exactly:

    python -m riskclf.generate --per-category 12 --out data
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
from pathlib import Path

from .taxonomy import CATEGORIES, ORG, ORG_BY_CATEGORY, Category

FRAMES = (
    "{x}",
    "{x}",
    "Use case: {x}",
    "We're building this: {x}",
    "Proposal - {x}",
    "Our product team plans the following. {x}",
    "Client brief: {x} Is this regulated?",
    "{x} What risk category is this under the AI Act?",
    "Quick question for compliance: {x}",
    "- {x}",
)


def _fill(template: str, slots: dict[str, tuple[str, ...]], rng: random.Random, orgs: tuple[str, ...] = ORG) -> str:
    names = sorted({f for _, f, _, _ in string.Formatter().parse(template) if f})
    values = {n: rng.choice(slots[n]) if n in slots else rng.choice(orgs) for n in names}
    text = template.format(**values)
    return text[0].upper() + text[1:]


def generate_category(cat: Category, n: int, rng: random.Random) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        x = _fill(rng.choice(cat.seeds), cat.slots, rng, ORG_BY_CATEGORY.get(cat.key, ORG))
        text = rng.choice(FRAMES).format(x=x)
        key = normalise(text)
        if key in seen:
            continue
        seen.add(key)
        out.append({"text": text, "tier": cat.tier, "reference": cat.reference, "reason": cat.reason, "category": cat.key})
    return out


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def generate(per_category: int = 12, val_fraction: float = 0.1, seed: int = 13) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train, val = [], []
    for cat in CATEGORIES:
        rows = generate_category(cat, per_category, rng)
        k = max(1, round(len(rows) * val_fraction))
        val += rows[:k]
        train += rows[k:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=12)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    train, val = generate(a.per_category, seed=a.seed)
    write_jsonl(train, a.out / "train.jsonl")
    write_jsonl(val, a.out / "val.jsonl")
    print(f"train: {len(train)}  val: {len(val)}  categories: {len(CATEGORIES)}")


if __name__ == "__main__":
    main()
