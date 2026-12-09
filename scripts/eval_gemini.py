"""Large-model baseline: Gemini with the same system prompt and few-shot examples.

Answers the question every fine-tuning project should answer: is the small
fine-tuned model actually better, or just cheaper, than a big model with a good prompt?

    GEMINI_API_KEY=... python scripts/eval_gemini.py --delay 5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from riskclf.evaluate import save_run
from riskclf.generate import read_jsonl
from riskclf.prompts import messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between calls (free-tier rate limit)")
    a = ap.parse_args()

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    rows = read_jsonl(a.data)
    outputs, latencies = [], []
    for i, r in enumerate(rows, 1):
        msgs = messages(r["text"], few_shot=True)
        contents = [
            types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
            for m in msgs[1:]
        ]
        for attempt in range(5):
            try:
                t0 = time.time()
                resp = client.models.generate_content(
                    model=a.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=msgs[0]["content"], temperature=0, response_mime_type="application/json"
                    ),
                )
                latencies.append(time.time() - t0)
                outputs.append(resp.text or "")
                break
            except Exception as exc:  # rate limit: wait as long as the API asks
                hint = re.search(r"retry in ([0-9.]+)s", str(exc))
                if attempt == 4 or ("429" not in str(exc) and "RESOURCE_EXHAUSTED" not in str(exc)):
                    raise
                time.sleep(float(hint.group(1)) + 1 if hint else 30)
        print(f"{i}/{len(rows)}", end="\r", flush=True)
        time.sleep(a.delay)

    name = f"{a.model} few-shot"
    m = save_run(
        a.out,
        name,
        rows,
        outputs,
        {"model": a.model, "few_shot": True, "seconds_per_example": round(sum(latencies) / len(latencies), 3)},
    )
    print(
        json.dumps(
            {k: m[k] for k in ("json_valid", "tier_accuracy", "macro_f1", "reference_accuracy", "under_classified")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
