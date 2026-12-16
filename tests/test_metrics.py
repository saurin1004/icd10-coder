import pytest

from icd10_coder import metrics


def test_perfect_predictions():
    gold = [["I10", "E11.9"], ["J18.9"]]
    m = metrics.score(gold, gold, allowed=["I10", "E11.9", "J18.9"])
    assert m["micro_f1"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["exact_match"] == 1.0
    assert m["invalid_rate"] == 0.0


def test_hand_computed_example():
    gold = [["A", "B"], ["A"], ["C"]]
    pred = [["A"], ["A", "B"], ["D"]]
    # A: tp 2. B: tp 0, fp 1, fn 1. C: fn 1. D: fp 1.
    m = metrics.score(gold, pred, allowed=["A", "B", "C"])
    assert m["micro_precision"] == pytest.approx(2 / 4)
    assert m["micro_recall"] == pytest.approx(2 / 4)
    assert m["micro_f1"] == pytest.approx(0.5)
    # macro over gold codes A, B, C: f1 = 1, 0, 0
    assert m["macro_f1"] == pytest.approx(1 / 3)
    assert m["macro_recall"] == pytest.approx(1 / 3)
    assert m["exact_match"] == 0.0
    # D is outside the allowed set: 1 of 4 predictions
    assert m["invalid_rate"] == pytest.approx(0.25)


def test_duplicates_in_prediction_are_ignored():
    m = metrics.score([["A"]], [["A", "A"]])
    assert m["micro_precision"] == 1.0


def test_empty_prediction():
    m = metrics.score([["A"]], [[]])
    assert m["micro_f1"] == 0.0
    assert m["micro_precision"] == 0.0
    assert m["exact_match"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.score([["A"]], [["A"], ["B"]])


def test_per_code_table_sorted_by_errors():
    rows = metrics.per_code_table([["A"], ["B"], ["B"]], [["A"], ["C"], ["C"]])
    assert [r["code"] for r in rows] == ["B", "C", "A"]
    b = rows[0]
    assert (b["tp"], b["fp"], b["fn"], b["support"]) == (0, 0, 2, 2)


def test_distractor_fp_rate():
    distractors = [
        [{"code": "R07.9", "form": "negated"}, {"code": "I10", "form": "family"}],
        [{"code": "R07.9", "form": "negated"}],
        [],
    ]
    pred = [["R07.9"], [], ["I10"]]
    r = metrics.distractor_fp_rate(distractors, pred)
    assert r["negated"] == pytest.approx(0.5)
    assert r["family"] == 0.0
    assert r["all"] == pytest.approx(1 / 3)


def test_latency_summary():
    s = metrics.latency_summary([0.1] * 19 + [1.0])
    assert s["median_s"] == pytest.approx(0.1)
    assert s["p95_s"] == pytest.approx(0.1)
    s = metrics.latency_summary([float(i) for i in range(1, 101)])
    assert s["p95_s"] == 95.0
    assert metrics.latency_summary([])["median_s"] == 0.0
