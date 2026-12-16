"""Generate synthetic clinical notes with gold ICD-10-CM codes.

Every note is built from templates and the phrase lexicon in configs/lexicon.yaml.
Gold codes are the conditions the note affirms for the patient. Distractors are
mentions that must not be coded: negated findings, family history, and uncertain
("rule out") diagnoses.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

KINDS = ("chronic", "acute", "symptom", "social", "status")

# Which distractor forms make sense for each kind of code.
DISTRACTOR_FORMS = {
    "chronic": ("negated", "family"),
    "acute": ("negated", "rule_out"),
    "symptom": ("negated",),
    "social": (),
    "status": (),
}

NEGATED = {
    "chronic": ["No history of {d}.", "Denies history of {d}.", "No known {d}."],
    "acute": ["No evidence of {d}.", "{D} ruled out.", "Workup negative for {d}."],
    "symptom": ["Denies {d}.", "No {d}.", "Negative for {d}."],
}
FAMILY = ["Mother with {d}.", "Father had {d}.", "Brother with {d}.", "Family history of {d}."]
RULE_OUT = [
    "Rule out {d}, workup pending.",
    "Possible {d}, will reassess.",
    "Suspected {d}, awaiting imaging.",
]

VISIT = [
    "routine follow-up",
    "a same-day sick visit",
    "hospital follow-up",
    "an urgent care visit",
    "a new patient visit",
]
HPI_FILLER = [
    "Symptoms began a few days ago.",
    "Taking medications as prescribed.",
    "Reports good adherence to the current plan.",
    "Here with spouse, who helps with history.",
    "Last seen three months ago.",
    "Appetite and sleep are at baseline.",
]
SOCIAL_FILLER = [
    "Lives with spouse.",
    "Works as a teacher.",
    "Retired, lives alone.",
    "Works in construction.",
    "Lives with family.",
]
PLAN = [
    "continue current management",
    "follow up in 3 months",
    "labs ordered",
    "recheck at next visit",
    "patient education provided",
    "medication adjusted",
    "referral placed",
]
CODE_COUNT_WEIGHTS = {1: 0.25, 2: 0.35, 3: 0.25, 4: 0.15}


@dataclass(frozen=True)
class LexEntry:
    code: str
    kind: str
    group: str
    phrases: tuple[str, ...]
    holdout: tuple[str, ...]
    distract: str | None = None
    requires: tuple[str, ...] = ()
    sex: str | None = None


@dataclass
class Note:
    id: str
    split: str
    slice: str  # "seen_phrasing" or "unseen_phrasing"
    text: str
    codes: list[str]
    mentions: list[dict] = field(default_factory=list)
    distractors: list[dict] = field(default_factory=list)


def load_lexicon(path: Path) -> dict[str, LexEntry]:
    raw = yaml.safe_load(path.read_text())
    lex = {}
    for code, v in raw.items():
        if v["kind"] not in KINDS:
            raise ValueError(f"{code}: unknown kind {v['kind']!r}")
        lex[code] = LexEntry(
            code=code,
            kind=v["kind"],
            group=v["group"],
            phrases=tuple(v["phrases"]),
            holdout=tuple(v["holdout"]),
            distract=v.get("distract"),
            requires=tuple(v.get("requires", [])),
            sex=v.get("sex"),
        )
    return lex


def _cap(s: str) -> str:
    return s[0].upper() + s[1:] if s[0].islower() else s


def sample_codes(rng: random.Random, lex: dict[str, LexEntry]) -> list[str]:
    """Pick a valid gold code set: one code per group, requirements satisfied."""
    counts, weights = zip(*CODE_COUNT_WEIGHTS.items(), strict=True)
    k = rng.choices(counts, weights)[0]
    all_codes = sorted(lex)
    chosen: list[str] = []
    for _ in range(k):
        used = {lex[c].group for c in chosen}
        options = [c for c in all_codes if lex[c].group not in used]
        if options:
            chosen.append(rng.choice(options))
    # Add a required partner where missing, or drop the code if none fits.
    # Repeat until stable, since an added partner can have requirements too.
    for _ in range(10):
        changed = False
        for code in list(chosen):
            req = lex[code].requires
            if code not in chosen or not req or any(r in chosen for r in req):
                continue
            used = {lex[c].group for c in chosen}
            partners = [r for r in req if lex[r].group not in used]
            if partners:
                chosen.append(rng.choice(partners))
            else:
                chosen.remove(code)
            changed = True
        if not changed:
            return sorted(chosen)
    raise RuntimeError(f"code requirements did not settle: {chosen}")


def sample_distractors(
    rng: random.Random, lex: dict[str, LexEntry], gold: list[str]
) -> list[tuple[str, str]]:
    """Return (code, form) pairs for mentions that must not be coded."""
    gold_groups = {lex[c].group for c in gold}
    pool = [
        c
        for c in sorted(lex)
        if lex[c].distract and lex[c].group not in gold_groups and DISTRACTOR_FORMS[lex[c].kind]
    ]
    n = rng.choices([0, 1, 2, 3], [0.2, 0.35, 0.3, 0.15])[0]
    picked: list[tuple[str, str]] = []
    used_groups: set[str] = set()
    for code in rng.sample(pool, len(pool)):
        if len(picked) == n:
            break
        if lex[code].group in used_groups:
            continue
        used_groups.add(lex[code].group)
        picked.append((code, rng.choice(DISTRACTOR_FORMS[lex[code].kind])))
    return picked


def render_note(
    rng: random.Random,
    lex: dict[str, LexEntry],
    gold: list[str],
    distractors: list[tuple[str, str]],
    use_holdout: bool,
) -> tuple[str, list[dict], list[dict]]:
    """Build note text. Returns (text, gold mentions, distractor mentions)."""
    mentions = []
    for code in gold:
        e = lex[code]
        held = use_holdout and rng.random() < 0.5
        mentions.append(
            {"code": code, "phrase": rng.choice(e.holdout if held else e.phrases), "holdout": held}
        )
    if use_holdout and not any(m["holdout"] for m in mentions):
        m = rng.choice(mentions)
        m["phrase"], m["holdout"] = rng.choice(lex[m["code"]].holdout), True

    pmh, social, ap = [], [], []
    for m in mentions:
        kind = lex[m["code"]].kind
        if kind == "social":
            social.append(_cap(m["phrase"]) + ".")
        elif kind == "chronic" and rng.random() < 0.5:
            pmh.append(m["phrase"])
        else:
            ap.append(m["phrase"])

    hpi = [rng.choice(HPI_FILLER)]
    family, rule_out, dist_out = [], [], []
    for code, form in distractors:
        e = lex[code]
        if form == "negated":
            tmpl = rng.choice(NEGATED[e.kind])
            sentence = tmpl.format(d=e.distract, D=_cap(e.distract))
            hpi.append(sentence)
        elif form == "family":
            sentence = rng.choice(FAMILY).format(d=e.distract)
            family.append(sentence)
        else:
            sentence = rng.choice(RULE_OUT).format(d=e.distract)
            rule_out.append(sentence)
        dist_out.append({"code": code, "form": form, "text": sentence})
    rng.shuffle(hpi)
    rng.shuffle(ap)

    age = rng.randint(19, 89)
    sexes = {lex[c].sex for c in gold} - {None}
    if len(sexes) > 1:
        raise ValueError(f"gold codes need different sexes: {gold}")
    sex = sexes.pop() if sexes else rng.choice(["male", "female"])
    lines = [
        f"{age}-year-old {sex} seen for {rng.choice(VISIT)}.",
        "HPI: " + " ".join(hpi),
        "PMH: " + (", ".join(pmh) + "." if pmh else "none reported."),
        "Social history: " + " ".join(social or [rng.choice(SOCIAL_FILLER)]),
        "Family history: " + (" ".join(family) if family else "noncontributory."),
        "Assessment and plan:",
    ]
    items = [f"{_cap(p)} - {rng.choice(PLAN)}." for p in ap] + rule_out
    if not items:
        items = ["Chronic conditions stable - " + rng.choice(PLAN) + "."]
    lines += [f"{i}. {item}" for i, item in enumerate(items, 1)]
    return "\n".join(lines), mentions, dist_out


SPLIT_SIZES = {"train": 1500, "val": 250, "test_seen": 200, "test_unseen": 200}


def generate(
    lex: dict[str, LexEntry], seed: int = 13, sizes: dict[str, int] | None = None
) -> dict[str, list[Note]]:
    """Generate all splits from one seeded RNG. Note texts are unique across splits."""
    sizes = sizes or SPLIT_SIZES
    rng = random.Random(seed)
    seen_texts: set[str] = set()
    out: dict[str, list[Note]] = {"train": [], "val": [], "test": []}
    for part, n in sizes.items():
        split = "test" if part.startswith("test") else part
        unseen = part == "test_unseen"
        made = 0
        while made < n:
            gold = sample_codes(rng, lex)
            if unseen and not any(lex[c].holdout for c in gold):
                continue
            dist = sample_distractors(rng, lex, gold)
            text, mentions, dist_out = render_note(rng, lex, gold, dist, unseen)
            if text in seen_texts:
                continue
            seen_texts.add(text)
            idx = len(out[split]) + 1
            out[split].append(
                Note(
                    id=f"{split}-{idx:04d}",
                    split=split,
                    slice="unseen_phrasing" if unseen else "seen_phrasing",
                    text=text,
                    codes=gold,
                    mentions=mentions,
                    distractors=dist_out,
                )
            )
            made += 1
    return out


def write_splits(splits: dict[str, list[Note]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, notes in splits.items():
        with open(out_dir / f"{split}.jsonl", "w") as f:
            for note in notes:
                f.write(json.dumps(asdict(note)) + "\n")


def read_split(path: Path) -> list[Note]:
    with open(path) as f:
        return [Note(**json.loads(line)) for line in f if line.strip()]
