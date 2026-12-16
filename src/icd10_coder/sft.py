"""Supervised fine-tuning data: chat-format examples and answer parsing.

The model sees the note and must answer with the codes only, comma separated
and sorted. The prompt does not list the allowed codes; the fine-tuned model
has to learn them from training data.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from icd10_coder.codes import with_dot
from icd10_coder.synth import Note

SYSTEM_PROMPT = (
    "You are a medical coder. Read the clinical note and list the ICD-10-CM diagnosis "
    "codes for conditions the patient has. Do not code negated findings, family "
    "history, or uncertain diagnoses (rule out, possible, suspected). Answer with the "
    "codes only, comma separated."
)

CODE_RE = re.compile(r"\b([A-Z]\d[0-9A-Z])(?:\.?([0-9A-Z]{1,4}))?\b")

# mlx-lm expects train.jsonl, valid.jsonl and test.jsonl in one folder.
FILE_NAMES = {"train": "train.jsonl", "val": "valid.jsonl", "test": "test.jsonl"}


def format_answer(codes: list[str]) -> str:
    return ", ".join(sorted(codes))


def parse_codes(text: str) -> list[str]:
    """Pull ICD-10-CM shaped codes out of model output, deduplicated, sorted."""
    found = set()
    for m in CODE_RE.finditer(text.upper()):
        found.add(with_dot(m.group(1) + (m.group(2) or "")))
    return sorted(found)


def prompt_messages(note_text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": note_text},
    ]


def to_example(note: Note) -> dict:
    messages = prompt_messages(note.text)
    messages.append({"role": "assistant", "content": format_answer(note.codes)})
    return {"messages": messages}


def write_sft(splits: dict[str, list[Note]], out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, notes in splits.items():
        path = out_dir / FILE_NAMES[split]
        path.write_text("".join(json.dumps(to_example(n)) + "\n" for n in notes))
        counts[split] = len(notes)
    return counts
