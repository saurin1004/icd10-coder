"""Run an mlx-lm LoRA training job from a YAML config and log it to results/."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

TRAIN_RE = re.compile(
    r"Iter (\d+): Train loss ([\d.]+).*?It/sec ([\d.]+).*?Peak mem ([\d.]+) GB", re.I
)
VAL_RE = re.compile(r"Iter (\d+): Val loss ([\d.]+)", re.I)


def parse_log(text: str) -> dict:
    train = [
        {"iter": int(i), "loss": float(loss), "it_per_s": float(s), "peak_mem_gb": float(m)}
        for i, loss, s, m in TRAIN_RE.findall(text)
    ]
    val = [{"iter": int(i), "loss": float(loss)} for i, loss in VAL_RE.findall(text)]
    return {"train": train, "val": val}


def run(config_path: Path, results_dir: Path, iters: int | None = None, tag: str = "") -> dict:
    config = yaml.safe_load(config_path.read_text())
    run_name = config_path.stem + (f"-{tag}" if tag else "")
    cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(config_path)]
    if iters is not None:
        cmd += ["--iters", str(iters)]
        config["iters"] = iters
    if tag:
        adapter = f"{config['adapter_path']}-{tag}"
        cmd += ["--adapter-path", adapter]
        config["adapter_path"] = adapter

    log_dir = results_dir / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_name}.log"
    started = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    elapsed = time.time() - started

    curves = parse_log(log_path.read_text())
    summary = {
        "run": run_name,
        "started_utc": datetime.fromtimestamp(started, UTC).isoformat(timespec="seconds"),
        "wall_clock_s": round(elapsed, 1),
        "exit_code": proc.returncode,
        "config": config,
        "peak_mem_gb": max((r["peak_mem_gb"] for r in curves["train"]), default=None),
        "final_train_loss": curves["train"][-1]["loss"] if curves["train"] else None,
        "final_val_loss": curves["val"][-1]["loss"] if curves["val"] else None,
        **curves,
    }
    (log_dir / f"{run_name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
