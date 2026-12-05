"""Collect compression times for all 96 runs (read-only).

Wanda:     seconds_compressing from run_info.json (timed by compress_bf16.py)
GPTQ:      gptq_seconds from gptq_results.csv (timed by gptq_study.py)
SparseGPT, AWQ (no built-in timer), and GPTQ as a cross-check:
           time between calibration.json (written just before compression starts)
           and the newest model weight file (written when compression ends).
           This includes saving the checkpoint (a few seconds), so it is an upper bound.

Usage: python compression_times.py     -> prints a table and writes compression_times.csv
"""
import csv, json, re, statistics
from pathlib import Path

P = Path.home() / "calib"
STUDIES = {"wanda": P / "wanda_study_v1" / "wanda", "sparsegpt": P / "sparsegpt_study_v1" / "runs",
           "awq": P / "awq_study_v2" / "runs", "gptq": P / "gptq_study_v1" / "runs"}
NAME = re.compile(r"^qwen(0\.5b|1\.5b)_[a-z]+\d+_(c4_plain|c4_chat|inst_plain|inst_chat)_s(\d)$")


def newest(paths):
    paths = [p for p in paths if p.is_file()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def file_gap(run):
    """Seconds between calibration.json and the last weight file saved after it."""
    calib = newest(run.rglob("calibration.json"))
    if calib is None:
        return None
    t0 = calib.stat().st_mtime
    weights = [p for p in run.rglob("*.safetensors") if p.stat().st_mtime >= t0]
    if not weights:
        return None
    return max(p.stat().st_mtime for p in weights) - t0


gptq_csv = {}
csv_path = P / "gptq_study_v1" / "gptq_results.csv"
if csv_path.is_file():
    with csv_path.open() as f:
        gptq_csv = {r["run"]: float(r["gptq_seconds"]) for r in csv.DictReader(f)}

rows = []
for method, root in STUDIES.items():
    if not root.is_dir():
        print(f"Missing folder: {root}")
        continue
    for run in sorted(p for p in root.iterdir() if p.is_dir() and NAME.match(p.name)):
        size, cond, seed = NAME.match(run.name).groups()
        seconds, source = None, ""
        if method == "wanda":
            info = newest(run.rglob("run_info.json"))
            if info:
                seconds = json.loads(info.read_text()).get("seconds_compressing")
                source = "run_info.json"
        elif method == "gptq" and run.name in gptq_csv:
            seconds, source = gptq_csv[run.name], "gptq_results.csv"
        if seconds is None:
            seconds = file_gap(run)
            source = "file times" if seconds is not None else "not found"
        rows.append(dict(method=method, size=size.upper(), condition=cond, seed=int(seed), run=run.name,
                         seconds=None if seconds is None else round(float(seconds), 1), source=source))

with open(P / "compression_times.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "size", "condition", "seed", "run", "seconds", "source"])
    w.writeheader()
    w.writerows(rows)

print(f"{'Method':<10} {'Size':<5} {'Runs':>4} {'Mean s':>8} {'Min s':>7} {'Max s':>7} {'Mean min':>9}  Source")
for method in STUDIES:
    for size in ("0.5B", "1.5B"):
        g = [r for r in rows if r["method"] == method and r["size"] == size]
        v = [r["seconds"] for r in g if r["seconds"] is not None]
        src = ", ".join(sorted({r["source"] for r in g}))
        if v:
            print(f"{method:<10} {size:<5} {len(v):>4} {statistics.mean(v):>8.0f} {min(v):>7.0f} {max(v):>7.0f} "
                  f"{statistics.mean(v) / 60:>9.1f}  {src}")
        else:
            print(f"{method:<10} {size:<5} {0:>4}  no times found ({len(g)} run folders)")
missing = [r["run"] for r in rows if r["seconds"] is None]
if missing:
    print(f"\nNo time found for {len(missing)} runs, e.g. {missing[:3]}")
print(f"\nWrote {P / 'compression_times.csv'} ({len(rows)} runs)")
