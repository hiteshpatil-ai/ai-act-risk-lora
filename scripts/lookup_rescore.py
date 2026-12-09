"""Rescore saved predictions with the reason -> provision lookup (no model, no GPU).

    python scripts/lookup_rescore.py results/predictions_qwen2_5_1_5b_lora_zero_shot.jsonl \
        --name "Qwen2.5-1.5B + LoRA + provision lookup"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from riskclf.evaluate import save_run
from riskclf.generate import read_jsonl
from riskclf.scoring import lookup_from_reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()

    gold = read_jsonl(a.data)
    preds = read_jsonl(a.predictions)
    if [p["text"] for p in preds] != [g["text"] for g in gold]:
        raise SystemExit("predictions do not line up with the test set")
    outputs = [lookup_from_reason(p["output"]) for p in preds]
    m = save_run(
        a.out,
        a.name,
        gold,
        outputs,
        {"post_processing": "reason -> taxonomy provision lookup", "source_predictions": a.predictions.name},
    )
    print(
        json.dumps(
            {k: m[k] for k in ("json_valid", "tier_accuracy", "macro_f1", "reference_accuracy", "under_classified")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
