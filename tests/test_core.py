import json
import random

import pytest
from pydantic import ValidationError

from data.generate_dataset import make_doc
from ledgerlm.metrics import evaluate, line_item_prf, parse_json
from ledgerlm.prompts import build_messages
from ledgerlm.schema import Extraction


def _doc(seed=0):
    return make_doc(random.Random(seed))


def test_generated_labels_are_valid():
    rng = random.Random(1)
    for _ in range(300):
        _, label = make_doc(rng)
        Extraction.model_validate(label)


def test_totals_rule_rejects_bad_maths():
    _, label = _doc()
    label["total"] = label["total"] + 100
    with pytest.raises(ValidationError):
        Extraction.model_validate(label)


def test_parse_json_handles_fences_and_chatter():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 2} hope this helps') == {"a": 2}
    assert parse_json("not json") is None


def test_perfect_predictions_score_one():
    golds = [_doc(s)[1] for s in range(5)]
    m = evaluate([json.dumps(g) for g in golds], golds)
    assert m["field_accuracy"] == 1.0 and m["doc_exact_rate"] == 1.0 and m["line_item_f1"] == 1.0


def test_invalid_output_scores_zero():
    golds = [_doc(s)[1] for s in range(3)]
    m = evaluate(["garbage"] * 3, golds)
    assert m["json_valid_rate"] == 0 and m["field_accuracy"] == 0


def test_line_item_f1_partial():
    gold = [{"description": "A", "amount": 1.0}, {"description": "B", "amount": 2.0}]
    pred = [{"description": "a", "amount": 1.0}]
    p, r, f1 = line_item_prf(pred, gold)
    assert (p, r) == (1.0, 0.5) and round(f1, 3) == 0.667


def test_training_example_has_three_messages():
    text, label = _doc()
    msgs = build_messages(text, label)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert json.loads(msgs[-1]["content"]) == label


def test_date_matches_when_gold_is_parsed_datetime():
    # HF datasets turns "2024-05-03" into datetime(2024, 5, 3); scoring must still match.
    import datetime as dt

    from ledgerlm.metrics import field_match

    assert field_match("2024-05-03", dt.datetime(2024, 5, 3))
    assert not field_match("2024-05-04", dt.datetime(2024, 5, 3))
