import json
from pathlib import Path

import pytest

from riskclf.generate import generate, normalise, read_jsonl
from riskclf.prompts import FEW_SHOT, messages, target, training_messages
from riskclf.scoring import norm_ref, parse, score, table
from riskclf.taxonomy import BY_KEY, CATEGORIES, TIERS

DATA = Path(__file__).resolve().parents[1] / "data"


def _tokens(text: str) -> set[str]:
    return set(normalise(text).split())


def test_taxonomy_is_consistent():
    assert {c.tier for c in CATEGORIES} == set(TIERS)
    for c in CATEGORIES:
        if c.tier == "prohibited":
            assert c.reference.startswith("Art. 5(1)(")
        elif c.tier == "limited":
            assert c.reference.startswith("Art. 50(")
        elif c.tier == "minimal":
            assert c.reference == "none"
        else:
            assert c.reference.startswith(("Annex III", "Art. 6(1)"))


def test_generation_is_deterministic_and_balanced():
    a_train, a_val = generate(12, seed=13)
    b_train, _ = generate(12, seed=13)
    assert a_train == b_train
    per_cat = {}
    for r in a_train + a_val:
        per_cat[r["category"]] = per_cat.get(r["category"], 0) + 1
    assert set(per_cat) == set(BY_KEY) and set(per_cat.values()) == {12}


def test_committed_data_matches_generator():
    train, val = generate(12, seed=13)
    assert read_jsonl(DATA / "train.jsonl") == train
    assert read_jsonl(DATA / "val.jsonl") == val


def test_test_set_is_handwritten_and_not_leaked():
    test = read_jsonl(DATA / "test.jsonl")
    train = read_jsonl(DATA / "train.jsonl") + read_jsonl(DATA / "val.jsonl")
    assert len(test) >= 60 and {r["category"] for r in test} == set(BY_KEY)
    for t in test:
        c = BY_KEY[t["category"]]
        assert (t["tier"], t["reference"]) == (c.tier, c.reference)
        tt = _tokens(t["text"])
        closest = max(len(tt & _tokens(r["text"])) / len(tt | _tokens(r["text"])) for r in train)
        assert closest < 0.6, (t["text"], closest)


def test_prompts_and_targets():
    ex = {"text": "x", "tier": "high", "reference": "Annex III 4(a)", "reason": "r"}
    assert json.loads(target(ex)) == {"risk_tier": "high", "reference": "Annex III 4(a)", "reason": "r"}
    assert [m["role"] for m in training_messages(ex)] == ["system", "user", "assistant"]
    assert len(messages("x", few_shot=True)) == 2 + 2 * len(FEW_SHOT)
    test_texts = {r["text"] for r in read_jsonl(DATA / "test.jsonl")}
    assert not test_texts & {q for q, _ in FEW_SHOT}


@pytest.mark.parametrize(
    "out,tier,valid",
    [
        ('{"risk_tier": "high", "reference": "Annex III 4(a)", "reason": "r"}', "high", True),
        ('```json\n{"risk_tier": "Prohibited", "reference": "Art. 5(1)(c)"}\n```', "prohibited", True),
        ('Sure! Here you go: {"risk_tier": "limited", "reference": "Art. 50(1)"} hope this helps', "limited", True),
        ('{"risk_tier": "medium"}', None, True),
        ("I think this is high risk.", None, False),
        ('{"risk_tier": "high", }', None, False),
    ],
)
def test_parse(out, tier, valid):
    p = parse(out)
    assert (p.tier, p.valid_json) == (tier, valid)


def test_reference_normalisation():
    assert norm_ref("Article 5(1)(c)") == norm_ref("Art. 5 (1) (c)") == norm_ref("art 5(1)(c)")
    assert norm_ref("Annex III, point 4(a)") == norm_ref("Annex III 4(a)")
    assert norm_ref("Art. 6(1) and Annex I") == norm_ref("Art. 6(1) + Annex I")
    assert norm_ref("Annex III 4(a)") != norm_ref("Annex III 4(b)")


def test_score_metrics():
    gold = [
        {"tier": "prohibited", "reference": "Art. 5(1)(c)"},
        {"tier": "high", "reference": "Annex III 4(a)"},
        {"tier": "minimal", "reference": "none"},
        {"tier": "limited", "reference": "Art. 50(1)"},
    ]
    outs = [
        '{"risk_tier": "prohibited", "reference": "Article 5(1)(c)"}',
        '{"risk_tier": "minimal", "reference": "none"}',  # under-classified high -> minimal
        '{"risk_tier": "minimal", "reference": "none"}',
        "not json",
    ]
    m = score(gold, outs)
    assert m["json_valid"] == 0.75 and m["tier_accuracy"] == 0.5 and m["reference_accuracy"] == 0.5
    assert m["under_classified"] == 1
    assert m["confusion"]["high->minimal"] == 1 and m["confusion"]["limited->invalid"] == 1
    assert "| base | 75% | 50% |" in table({"base": m})


def test_lookup_from_reason_fixes_wrong_reference_only_for_known_reasons():
    from riskclf.scoring import lookup_from_reason

    credit = BY_KEY["credit_scoring"]
    wrong_ref = json.dumps({"risk_tier": "high", "reference": "Annex III 3(b)", "reason": credit.reason})
    fixed = json.loads(lookup_from_reason(wrong_ref))
    assert (fixed["risk_tier"], fixed["reference"]) == ("high", "Annex III 5(b)")
    unknown = '{"risk_tier": "high", "reference": "Annex III 3(d)", "reason": "scheduling of medical care"}'
    assert lookup_from_reason(unknown) == unknown
    assert lookup_from_reason("not json") == "not json"
    minimal = json.loads(
        lookup_from_reason('{"risk_tier": "minimal", "reference": "x", "reason": "no specific obligations under the AI Act"}')
    )
    assert minimal["reference"] == "none"
