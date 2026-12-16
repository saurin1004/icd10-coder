"""Load the CMS ICD-10-CM code table and the project's code subset.

The CMS "order" file is fixed width:

    columns 1-5    order number
    column  7-13   code, no dot, left aligned
    column  15     1 if billable, 0 if header
    columns 17-76  short description
    columns 78-    long description
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

CMS_URL = "https://www.cms.gov/files/zip/{year}-code-descriptions-tabular-order.zip"
DEFAULT_YEAR = 2027


@dataclass(frozen=True)
class Code:
    code: str  # with dot, e.g. "E11.65"
    billable: bool
    short: str
    long: str


def normalize(code: str) -> str:
    """'e11.65 ' -> 'E1165'."""
    return code.strip().upper().replace(".", "")


def with_dot(code: str) -> str:
    """'E1165' -> 'E11.65'. Codes of 3 characters have no dot."""
    raw = normalize(code)
    return raw if len(raw) <= 3 else f"{raw[:3]}.{raw[3:]}"


def parse_order_line(line: str) -> Code:
    line = line.rstrip("\r\n")
    if len(line) < 16 or line[14] not in "01":
        raise ValueError(f"not a CMS order line: {line[:40]!r}")
    return Code(
        code=with_dot(line[6:13]),
        billable=line[14] == "1",
        short=line[16:76].strip(),
        long=line[77:].strip(),
    )


def parse_order_file(path: Path) -> dict[str, Code]:
    """Return every code in the file, keyed by dotted code."""
    table: dict[str, Code] = {}
    with open(path, encoding="latin-1") as f:
        for line in f:
            if line.strip():
                entry = parse_order_line(line)
                table[entry.code] = entry
    return table


def order_file_path(raw_dir: Path, year: int = DEFAULT_YEAR) -> Path:
    return raw_dir / f"icd10cm_order_{year}.txt"


def download_code_table(raw_dir: Path, year: int = DEFAULT_YEAR) -> Path:
    """Download the CMS zip and extract the order file into raw_dir."""
    dest = order_file_path(raw_dir, year)
    if dest.exists():
        return dest
    resp = httpx.get(CMS_URL.format(year=year), follow_redirects=True, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        member = next(n for n in zf.namelist() if n.endswith(dest.name))
        raw_dir.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zf.read(member))
    return dest


def read_subset_file(path: Path) -> list[str]:
    codes = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            codes.append(with_dot(line))
    return codes


def load_subset(subset_path: Path, table: dict[str, Code]) -> list[Code]:
    """Look up each subset code in the CMS table. Fails loudly on bad codes."""
    codes = read_subset_file(subset_path)
    dupes = sorted({c for c in codes if codes.count(c) > 1})
    if dupes:
        raise ValueError(f"duplicate codes in subset: {dupes}")
    missing = [c for c in codes if c not in table]
    if missing:
        raise ValueError(f"codes not in CMS table: {missing}")
    headers = [c for c in codes if not table[c].billable]
    if headers:
        raise ValueError(f"codes are not billable (category headers): {headers}")
    return [table[c] for c in codes]
