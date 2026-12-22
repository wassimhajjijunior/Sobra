"""Calibrate CPU-package energy (RAPL) against whole-laptop energy (battery fuel gauge).

Run ON BATTERY (charger unplugged, battery >= 60%, screen brightness fixed, no other activity):
    uv run python scripts/battery_calibration.py
Measures idle and a matmul load at 1, 4 and 8 threads (3 x 60 s each), plus a real model fit,
then fits  P_battery = a + b * P_pkg  and writes results/runs/calibration/battery.jsonl.
"""

import json
import logging
import os
import subprocess
import sys

import numpy as np
import psutil

from sobria.paths import ROOT, RUNS_DIR

log = logging.getLogger("calibration")

STEP = """
import json, sys, time
import numpy as np
from sobria.measure.affinity import pin_current_process
from sobria.measure.harness import measure_phase
pin_current_process("all")
label, seconds = sys.argv[1], float(sys.argv[2])
def matmul():
    a = np.random.default_rng(0).standard_normal((768, 768))
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        a = np.tanh(a @ a / 768)
def lgbm():
    from sobria.models.base import load_splits
    from sobria.models.registry import build
    s = load_splits(("train", "val"))
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        build("lgbm", "gb200", n_threads=4).fit(s["train"], s["val"])
work = {"idle": lambda: time.sleep(seconds), "matmul": matmul, "lgbm": lgbm}[label.split("_")[0]]
with measure_phase(label, {}, use_codecarbon=False) as out:
    work()
r = out[0]
print(json.dumps({"label": label, "duration_s": r.duration_s, "pkg_w": r.mean_power_w["pkg"],
                  "pkg_j": r.gross_j["pkg"], **r.battery}))
"""

PLAN = [("idle", 1), ("matmul_t1", 1), ("matmul_t4", 4), ("matmul_t8", 8), ("lgbm_t4", 4)]


def main(seconds: float = 60.0, repeats: int = 3) -> None:
    battery = psutil.sensors_battery()
    if battery is None or battery.power_plugged:
        raise SystemExit("unplug the charger first: this calibration must run on battery")
    if battery.percent < 60:
        raise SystemExit(f"battery at {battery.percent}%: charge to >= 60% first")
    out_dir = RUNS_DIR / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in range(repeats):
        for label, threads in PLAN:
            env = {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
                   "OPENBLAS_NUM_THREADS": str(threads)}
            proc = subprocess.run([sys.executable, "-c", STEP, label, str(seconds)], cwd=ROOT,
                                  env={**os.environ, **env}, capture_output=True,
                                  text=True, check=True)
            row = json.loads(proc.stdout.strip().splitlines()[-1]) | {"repeat": rep}
            rows.append(row)
            log.info("%-10s pkg %.1f W | battery %s W", label, row["pkg_w"],
                     None if row["battery_mean_power_w"] is None
                     else round(row["battery_mean_power_w"], 1))
    with (out_dir / "battery.jsonl").open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    valid = [r for r in rows if r.get("battery_mean_power_w") is not None]
    if len(valid) >= 3:
        x = np.array([r["pkg_w"] for r in valid])
        y = np.array([r["battery_mean_power_w"] for r in valid])
        b, a = np.polyfit(x, y, 1)
        r2 = np.corrcoef(x, y)[0, 1] ** 2
        log.info("fit: P_battery = %.2f W + %.3f x P_pkg   (R2 = %.3f, n = %d)", a, b, r2, len(x))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
