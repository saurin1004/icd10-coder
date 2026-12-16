from pathlib import Path

import pytest

from icd10_coder import codes

# Lines in the CMS order file format. The I10 header line is made up, to test
# that a later entry for the same code replaces an earlier one.
SAMPLE = """\
11588 I10     0 Hypertensive diseases                                        Hypertensive diseases
11589 I10     1 Essential (primary) hypertension                             Essential (primary) hypertension
04120 E11     0 Type 2 diabetes mellitus                                     Type 2 diabetes mellitus
04155 E1165   1 Type 2 diabetes mellitus with hyperglycemia                  Type 2 diabetes mellitus with hyperglycemia
04169 E119    1 Type 2 diab without complications                            Type 2 diabetes mellitus without complications
"""

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def order_file(tmp_path):
    p = tmp_path / "icd10cm_order_2027.txt"
    p.write_text(SAMPLE)
    return p


def test_normalize_and_with_dot():
    assert codes.normalize(" e11.65 ") == "E1165"
    assert codes.with_dot("E1165") == "E11.65"
    assert codes.with_dot("I10") == "I10"
    assert codes.with_dot("s93401a") == "S93.401A"


def test_parse_order_line_fields():
    c = codes.parse_order_line(SAMPLE.splitlines()[4])
    assert c.code == "E11.9"
    assert c.billable
    assert c.short == "Type 2 diab without complications"
    assert c.long == "Type 2 diabetes mellitus without complications"


def test_parse_order_line_rejects_garbage():
    with pytest.raises(ValueError):
        codes.parse_order_line("not a code line")


def test_parse_order_file_keeps_last_entry_per_code(order_file):
    table = codes.parse_order_file(order_file)
    # I10 appears as header then billable code; the billable entry wins
    assert table["I10"].billable
    assert not table["E11"].billable
    assert set(table) == {"I10", "E11", "E11.65", "E11.9"}


def test_load_subset_ok(order_file, tmp_path):
    subset = tmp_path / "subset.txt"
    subset.write_text("# comment\nI10\nE11.65  # trailing comment\n\nE119\n")
    result = codes.load_subset(subset, codes.parse_order_file(order_file))
    assert [c.code for c in result] == ["I10", "E11.65", "E11.9"]


@pytest.mark.parametrize(
    "content, message",
    [
        ("I10\nZ99.99\n", "not in CMS table"),
        ("E11\n", "not billable"),
        ("I10\nI10\n", "duplicate"),
    ],
)
def test_load_subset_rejects_bad_codes(order_file, tmp_path, content, message):
    subset = tmp_path / "subset.txt"
    subset.write_text(content)
    with pytest.raises(ValueError, match=message):
        codes.load_subset(subset, codes.parse_order_file(order_file))


def test_project_subset_file_is_well_formed():
    subset = codes.read_subset_file(REPO_ROOT / "configs" / "code_subset.txt")
    assert 50 <= len(subset) <= 100
    assert len(set(subset)) == len(subset)


def test_project_subset_against_real_table():
    """Runs only after `icd10-coder download-codes`."""
    path = codes.order_file_path(REPO_ROOT / "data" / "raw")
    if not path.exists():
        pytest.skip("CMS table not downloaded")
    table = codes.parse_order_file(path)
    subset = codes.load_subset(REPO_ROOT / "configs" / "code_subset.txt", table)
    assert all(c.billable for c in subset)
