from icd10_coder import retrieval
from icd10_coder.codes import Code

NOTE = """\
61-year-old female seen for routine follow-up.
HPI: Denies chest pain. Taking medications as prescribed. Possible pneumonia, will reassess.
PMH: essential hypertension, gout.
Social history: Lives with spouse.
Family history: Mother with asthma.
Assessment and plan:
1. Urinary tract infection - labs ordered.
2. Rule out pulmonary embolism, workup pending."""

SUBSET = [
    Code("I10", True, "Essential (primary) hypertension", "Essential (primary) hypertension"),
    Code("M10.9", True, "Gout, unspecified", "Gout, unspecified"),
    Code(
        "N39.0",
        True,
        "Urinary tract infection, site not specified",
        "Urinary tract infection, site not specified",
    ),
    Code("R07.9", True, "Chest pain, unspecified", "Chest pain, unspecified"),
    Code("J45.909", True, "Unspecified asthma, uncomplicated", "Unspecified asthma, uncomplicated"),
    Code(
        "I26.99",
        True,
        "Other pulmonary embolism w/o acute cor pulmonale",
        "Other pulmonary embolism without acute cor pulmonale",
    ),
    Code("J18.9", True, "Pneumonia, unspecified organism", "Pneumonia, unspecified organism"),
]


def test_split_clauses_sections_and_plan_removed():
    clauses = retrieval.split_clauses(NOTE)
    texts = [(c.section, c.text) for c in clauses]
    assert ("pmh", "essential hypertension") in texts
    assert ("pmh", "gout") in texts
    assert ("assessment and plan", "Urinary tract infection") in texts
    assert ("family history", "Mother with asthma") in texts
    assert not any("labs ordered" in t for _, t in texts)


def test_rules_mark_negated_family_and_uncertain():
    clauses = retrieval.apply_rules(retrieval.split_clauses(NOTE))
    reasons = {c.text: c.skip_reason for c in clauses}
    assert reasons["Denies chest pain"] == "negated"
    assert reasons["Mother with asthma"] == "family"
    assert reasons["Possible pneumonia, will reassess"] == "uncertain"
    assert reasons["Rule out pulmonary embolism, workup pending"] == "uncertain"
    assert reasons["Urinary tract infection"] is None


def test_tfidf_coder_on_example_note():
    coder = retrieval.RetrievalCoder(retrieval.TfidfScorer(), SUBSET, use_rules=True)
    assert coder.predict(NOTE, threshold=0.3) == ["I10", "M10.9", "N39.0"]


def test_without_rules_distractors_leak_in():
    coder = retrieval.RetrievalCoder(retrieval.TfidfScorer(), SUBSET, use_rules=False)
    pred = coder.predict(NOTE, threshold=0.3)
    assert "R07.9" in pred and "J45.909" in pred


def test_high_threshold_returns_nothing():
    coder = retrieval.RetrievalCoder(retrieval.TfidfScorer(), SUBSET)
    assert coder.predict(NOTE, threshold=1.01) == []


def test_run_retrieval_tunes_on_val_and_reports_slices():
    from icd10_coder import evaluate
    from icd10_coder.synth import Note

    def note(i, codes, slice_):
        return Note(
            f"n{i}", "test", slice_, NOTE, codes, [], [{"code": "R07.9", "form": "negated"}]
        )

    gold = ["I10", "M10.9", "N39.0"]
    val = [note(0, gold, "seen_phrasing")]
    test = [note(1, gold, "seen_phrasing"), note(2, gold, "unseen_phrasing")]
    coder = retrieval.RetrievalCoder(retrieval.TfidfScorer(), SUBSET)
    result = evaluate.run_retrieval(coder, val, test, [c.code for c in SUBSET])
    assert 0.2 <= result["val_threshold"] <= 0.95
    assert result["overall"]["micro_f1"] == 1.0
    assert result["unseen_phrasing"]["n_notes"] == 1
    assert result["distractor_fp_rate"]["negated"] == 0.0
    assert len(result["predictions"]) == 2
