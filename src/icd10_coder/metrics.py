"""Multi-label metrics for code extraction.

Predictions outside the allowed code set count as false positives (they are
wrong codes on a claim) and are also reported separately as the invalid rate.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CodeStats:
    code: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def support(self) -> int:
        return self.tp + self.fn

    @property
    def precision(self) -> float:
        return _div(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _div(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return _div(2 * self.tp, 2 * self.tp + self.fp + self.fn)


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def per_code(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]) -> dict[str, CodeStats]:
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold rows but {len(pred)} predictions")
    stats: dict[str, CodeStats] = {}
    for g, p in zip(gold, pred, strict=True):
        g, p = set(g), set(p)
        for c in g | p:
            s = stats.setdefault(c, CodeStats(c))
            if c in g and c in p:
                s.tp += 1
            elif c in p:
                s.fp += 1
            else:
                s.fn += 1
    return stats


def score(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    allowed: Sequence[str] | None = None,
) -> dict:
    """Micro and macro P/R/F1, exact match and invalid-code rate.

    Macro averages over codes that appear in gold, so a code the test set never
    contains does not count as a free zero or a free one.
    """
    stats = per_code(gold, pred)
    tp = sum(s.tp for s in stats.values())
    fp = sum(s.fp for s in stats.values())
    fn = sum(s.fn for s in stats.values())
    gold_codes = [s for s in stats.values() if s.support > 0]
    n_pred = sum(len(set(p)) for p in pred)
    invalid = 0
    if allowed is not None:
        allowed_set = set(allowed)
        invalid = sum(len(set(p) - allowed_set) for p in pred)
    return {
        "n_notes": len(gold),
        "micro_precision": _div(tp, tp + fp),
        "micro_recall": _div(tp, tp + fn),
        "micro_f1": _div(2 * tp, 2 * tp + fp + fn),
        "macro_precision": _div(sum(s.precision for s in gold_codes), len(gold_codes)),
        "macro_recall": _div(sum(s.recall for s in gold_codes), len(gold_codes)),
        "macro_f1": _div(sum(s.f1 for s in gold_codes), len(gold_codes)),
        "exact_match": _div(
            sum(set(g) == set(p) for g, p in zip(gold, pred, strict=True)), len(gold)
        ),
        "invalid_rate": _div(invalid, n_pred),
    }


def distractor_fp_rate(
    distractors: Sequence[Sequence[dict]], pred: Sequence[Sequence[str]]
) -> dict:
    """Share of distractor mentions (negated, family, rule-out) that were coded anyway."""
    total: Counter[str] = Counter()
    hit: Counter[str] = Counter()
    for ds, p in zip(distractors, pred, strict=True):
        for d in ds:
            total[d["form"]] += 1
            hit[d["form"]] += d["code"] in set(p)
    out = {form: _div(hit[form], total[form]) for form in sorted(total)}
    out["all"] = _div(sum(hit.values()), sum(total.values()))
    return out


def latency_summary(seconds: Sequence[float]) -> dict:
    if not seconds:
        return {"median_s": 0.0, "p95_s": 0.0, "mean_s": 0.0}
    ordered = sorted(seconds)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {
        "median_s": statistics.median(ordered),
        "p95_s": p95,
        "mean_s": statistics.fmean(ordered),
    }


def per_code_table(gold, pred) -> list[dict]:
    """Rows sorted by errors (fp + fn), worst first."""
    rows = []
    for s in per_code(gold, pred).values():
        row = asdict(s)
        row.update(support=s.support, precision=s.precision, recall=s.recall, f1=s.f1)
        rows.append(row)
    return sorted(rows, key=lambda r: (-(r["fp"] + r["fn"]), r["code"]))


def write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
