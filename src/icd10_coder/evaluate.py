"""Run a coder on the fixed splits and write a results file."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from icd10_coder import metrics
from icd10_coder.synth import Note


def evaluate_predictions(
    notes: list[Note], preds: list[list[str]], allowed: list[str], latencies: list[float]
) -> dict:
    gold = [n.codes for n in notes]
    out = {"overall": metrics.score(gold, preds, allowed)}
    for slice_name in sorted({n.slice for n in notes}):
        idx = [i for i, n in enumerate(notes) if n.slice == slice_name]
        out[slice_name] = metrics.score([gold[i] for i in idx], [preds[i] for i in idx], allowed)
    out["distractor_fp_rate"] = metrics.distractor_fp_rate([n.distractors for n in notes], preds)
    out["latency"] = metrics.latency_summary(latencies)
    out["per_code_worst"] = metrics.per_code_table(gold, preds)[:15]
    return out


def tune_threshold(coder, notes: list[Note], grid: np.ndarray) -> tuple[float, list[dict]]:
    """Pick the threshold with the best micro F1 on these notes (use val only)."""
    scored = [coder.clause_scores(n.text)[1] for n in notes]
    gold = [n.codes for n in notes]
    curve = []
    for t in grid:
        preds = [coder.predict_from_scores(s, float(t)) for s in scored]
        m = metrics.score(gold, preds)
        curve.append(
            {"threshold": round(float(t), 3), "micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"]}
        )
    best = max(curve, key=lambda r: (r["micro_f1"], -r["threshold"]))
    return best["threshold"], curve


def run_retrieval(coder, val: list[Note], test: list[Note], allowed: list[str]) -> dict:
    threshold, curve = tune_threshold(coder, val, np.arange(0.20, 0.96, 0.025))
    preds, latencies = [], []
    for n in test:
        t0 = time.perf_counter()
        preds.append(coder.predict(n.text, threshold))
        latencies.append(time.perf_counter() - t0)
    result = evaluate_predictions(test, preds, allowed, latencies)
    result["val_threshold"] = threshold
    result["val_curve"] = curve
    result["cost_per_note_usd"] = 0.0
    result["hardware"] = f"{platform.machine()} {platform.processor() or ''}".strip()
    result["predictions"] = [
        {"id": n.id, "gold": n.codes, "pred": p} for n, p in zip(test, preds, strict=True)
    ]
    return result


def save(path: Path, run_name: str, config: dict, result: dict) -> None:
    preds = result.pop("predictions")
    metrics.write_result(path / f"{run_name}.json", {"run": run_name, "config": config, **result})
    pred_path = path / "predictions" / f"{run_name}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("".join(json.dumps(p) + "\n" for p in preds))
