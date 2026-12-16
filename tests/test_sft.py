import json

import pytest

from icd10_coder import sft
from icd10_coder.synth import Note


def make_note(codes, slice_="seen_phrasing"):
    return Note("train-0001", "train", slice_, "54-year-old male. PMH: HTN.", codes)


def test_example_has_system_user_assistant():
    ex = sft.to_example(make_note(["I10", "E11.65"]))
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert ex["messages"][1]["content"] == "54-year-old male. PMH: HTN."
    assert ex["messages"][2]["content"] == "E11.65, I10"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("E11.65, I10", ["E11.65", "I10"]),
        ("I10, I10", ["I10"]),
        ("e1165 and s93401a", ["E11.65", "S93.401A"]),
        ("Codes: F32.A, U07.1.", ["F32.A", "U07.1"]),
        ("The codes are R07.9 and Z79.4", ["R07.9", "Z79.4"]),
        ("none", []),
        ("", []),
    ],
)
def test_parse_codes(text, expected):
    assert sft.parse_codes(text) == expected


def test_round_trip_answer():
    codes = ["Z79.4", "E11.22", "N18.30", "I10"]
    assert sft.parse_codes(sft.format_answer(codes)) == sorted(codes)


def test_write_sft_uses_mlx_file_names(tmp_path):
    splits = {"train": [make_note(["I10"])], "val": [make_note(["I10"])], "test": []}
    counts = sft.write_sft(splits, tmp_path)
    assert counts == {"train": 1, "val": 1, "test": 0}
    assert (tmp_path / "valid.jsonl").exists()
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["messages"][2]["content"] == "I10"
