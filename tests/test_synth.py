import random
from collections import Counter
from pathlib import Path

import pytest

from icd10_coder import codes, synth

ROOT = Path(__file__).resolve().parents[1]
LEX_PATH = ROOT / "configs" / "lexicon.yaml"
SYNTH_DIR = ROOT / "data" / "synthetic"


@pytest.fixture(scope="module")
def lex():
    return synth.load_lexicon(LEX_PATH)


@pytest.fixture(scope="module")
def splits(lex):
    return synth.generate(lex, seed=13)


def all_notes(splits):
    return [n for notes in splits.values() for n in notes]


def test_lexicon_matches_code_subset(lex):
    subset = codes.read_subset_file(ROOT / "configs" / "code_subset.txt")
    assert set(lex) == set(subset)


def test_lexicon_entries_are_usable(lex):
    for code, e in lex.items():
        assert len(e.phrases) >= 3, code
        assert e.holdout, code
        assert not set(e.phrases) & set(e.holdout), code
        for r in e.requires:
            assert r in lex, (code, r)
        if e.kind in ("chronic", "acute", "symptom"):
            assert e.distract, f"{code} has no distractor noun"


def test_generation_is_deterministic(lex):
    small = {"train": 20, "val": 5, "test_seen": 5, "test_unseen": 5}
    a = synth.generate(lex, seed=1, sizes=small)
    b = synth.generate(lex, seed=1, sizes=small)
    c = synth.generate(lex, seed=2, sizes=small)
    assert [n.text for n in all_notes(a)] == [n.text for n in all_notes(b)]
    assert [n.text for n in all_notes(a)] != [n.text for n in all_notes(c)]


def test_split_sizes(splits):
    assert len(splits["train"]) == 1500
    assert len(splits["val"]) == 250
    assert len(splits["test"]) == 400
    assert Counter(n.slice for n in splits["test"]) == {
        "seen_phrasing": 200,
        "unseen_phrasing": 200,
    }


def test_no_duplicate_texts_across_splits(splits):
    texts = [n.text for n in all_notes(splits)]
    assert len(texts) == len(set(texts))


def test_gold_codes_respect_groups_and_requirements(lex, splits):
    for n in all_notes(splits):
        assert 1 <= len(n.codes)
        groups = [lex[c].group for c in n.codes]
        assert len(groups) == len(set(groups)), (n.id, n.codes)
        for c in n.codes:
            if lex[c].requires:
                assert set(lex[c].requires) & set(n.codes), (n.id, c)


def test_every_gold_code_is_mentioned_in_text(splits):
    for n in all_notes(splits):
        assert sorted(m["code"] for m in n.mentions) == n.codes
        for m in n.mentions:
            assert m["phrase"].lower() in n.text.lower(), (n.id, m)


def test_distractors_never_share_a_group_with_gold(lex, splits):
    for n in all_notes(splits):
        gold_groups = {lex[c].group for c in n.codes}
        for d in n.distractors:
            assert lex[d["code"]].group not in gold_groups, (n.id, d)
            assert d["text"] in n.text


def test_holdout_phrases_only_in_unseen_test_slice(lex, splits):
    holdouts = {p for e in lex.values() for p in e.holdout}
    for n in all_notes(splits):
        used = {m["phrase"] for m in n.mentions if m["holdout"]}
        assert used <= holdouts
        if n.slice == "unseen_phrasing":
            assert used, n.id
        else:
            assert not used, n.id
            assert not {m["phrase"] for m in n.mentions} & holdouts, n.id


def test_every_code_has_train_and_test_coverage(lex, splits):
    train = Counter(c for n in splits["train"] for c in n.codes)
    test = Counter(c for n in splits["test"] for c in n.codes)
    for code in lex:
        assert train[code] >= 20, code
        assert test[code] >= 3, code


def test_sample_codes_drops_unsatisfiable_requirement(lex):
    # Z79.4 needs a diabetes code; if diabetes group is taken by prediabetes
    # (same group) the generator must drop Z79.4 rather than emit it alone.
    rng = random.Random(0)
    for _ in range(2000):
        gold = synth.sample_codes(rng, lex)
        if "Z79.4" in gold:
            assert {"E11.9", "E11.65", "E11.22", "E11.40"} & set(gold)
            assert "R73.03" not in gold


def test_committed_splits_match_generator(splits):
    for name, notes in splits.items():
        path = SYNTH_DIR / f"{name}.jsonl"
        assert path.exists(), "run `icd10-coder generate`"
        committed = synth.read_split(path)
        assert [n.text for n in committed] == [n.text for n in notes], name
        assert [n.codes for n in committed] == [n.codes for n in notes], name


def test_patient_sex_matches_sex_specific_codes(lex, splits):
    for n in all_notes(splits):
        for c in n.codes:
            if lex[c].sex:
                assert f"-year-old {lex[c].sex} " in n.text, (n.id, c)
