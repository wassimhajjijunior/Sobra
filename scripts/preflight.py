"""Compatibility check of a machine before a measurement night (about 2 minutes).

Usage: uv run python scripts/preflight.py
Prints GO / NO-GO with the reasons, an estimate of the night's duration, and writes
results/preflight/<machine>.json (commit it: it documents the bench).
"""

import contextlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

from sobria.paths import DATA_PROCESSED, RESULTS, ROOT

log = logging.getLogger("preflight")

# Sum of 4 reference fits (lgbm gb200, ridge rich, transformer t-medium 2 epochs, mlp h256 2 epochs)
# with 4 threads on the reference laptop (i5-13420H), 2026-12-27.
REFERENCE_SECONDS = 10.92
REFERENCE_HOURS = {"compact": 8.0, "full": 19.0}


class Report:
    def __init__(self) -> None:
        self.blocking: list[str] = []
        self.warnings: list[str] = []
        self.info: dict[str, object] = {}

    def check(self, ok: bool, message: str, blocking: bool = True) -> bool:
        status = "OK  " if ok else ("FAIL" if blocking else "WARN")
        log.info("[%s] %s", status, message)
        if not ok:
            (self.blocking if blocking else self.warnings).append(message)
        return ok


def check_energy(r: Report) -> None:
    system = platform.system()
    r.info["os"] = f"{system} {platform.release()} ({platform.version()})"
    if system != "Windows":
        r.check(False, "Energy counters: this code reads RAPL through Windows 11 only; this "
                       f"machine runs {system}. A Linux backend is needed (macOS: not supported)")
        return
    from codecarbon.core import windows_emi

    if not r.check(windows_emi.is_emi_available(),
                   "Windows Energy Meter Interface (RAPL) available without admin rights"):
        return
    from sobria.measure.sources import EmiSource

    emi = EmiSource(0.5)
    r.info["energy_channels"] = emi.channels
    r.check("pkg" in emi.channels, f"CPU package channel present (channels: {emi.channels})")
    for _ in range(2):
        p_idle, p_load = _idle_vs_load(EmiSource)
        if p_load > p_idle + 3.0:
            break
        log.info("       counters: idle %.1f W vs load %.1f W, retrying once after a pause",
                 p_idle, p_load)
        time.sleep(10)
    r.info.update({"pkg_idle_w": round(p_idle, 2), "pkg_load_w": round(p_load, 2)})
    r.check(p_load > p_idle + 3.0,
            f"Counters react to load: idle {p_idle:.1f} W -> load {p_load:.1f} W")


def _idle_vs_load(source_cls: type) -> tuple[float, float]:
    """Mean package power over 5 s of sleep (after 5 s settle), then over 8 s of matmul."""
    time.sleep(5)
    emi = source_cls(0.5)
    emi.start()
    time.sleep(5)
    n_idle = len(emi.trace.t)
    a = np.random.default_rng(0).standard_normal((1024, 1024))
    t_end = time.perf_counter() + 8
    while time.perf_counter() < t_end:
        a = np.tanh(a @ a / 1024)
    emi.stop()
    _, power = emi.power_trace_w()
    pkg = power["pkg"]
    return float(np.mean(pkg[: n_idle - 1])), float(np.mean(pkg[n_idle + 1:]))


def check_codecarbon(r: Report) -> None:
    from codecarbon import OfflineEmissionsTracker

    tracker = OfflineEmissionsTracker(country_iso_code="TUN", measure_power_secs=1,
                                      log_level="error", output_methods=[],
                                      allow_multiple_runs=True)
    tracker.start()
    time.sleep(3)
    tracker.stop()
    hw = ",".join(f"{type(h).__name__}:{getattr(h, '_mode', '')}"
                  for h in getattr(tracker, "_hardware", []))
    r.info["codecarbon_hardware"] = hw
    r.check("windows_emi" in hw or "intel_rapl" in hw,
            f"CodeCarbon measures the CPU with hardware counters ({hw})", blocking=False)


def check_machine(r: Report) -> None:
    from sobria.measure.affinity import logical_cpus_by_kind
    from sobria.measure.fingerprint import static_fingerprint

    fp = static_fingerprint()
    r.info.update({k: fp[k] for k in ("machine_maker", "machine_model", "cpu_name", "ram_gb",
                                       "physical_cores", "logical_cpus")})
    kinds = logical_cpus_by_kind()
    r.info["p_logical_cpus"], r.info["e_logical_cpus"] = len(kinds["P"]), len(kinds["E"])
    log.info("       %s | %s | %s GB RAM | %d P-logical + %d E-logical CPUs", fp["machine_model"],
             fp["cpu_name"], fp["ram_gb"], len(kinds["P"]), len(kinds["E"]))
    r.check(len(kinds["P"]) >= 4, "At least 4 logical CPUs available for the 4-thread runs")
    r.check(fp["ram_gb"] >= 8, f"RAM >= 8 GB ({fp['ram_gb']} GB)")
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    r.check(free_gb >= 3, f"Free disk >= 3 GB ({free_gb:.0f} GB)")
    battery = psutil.sensors_battery()
    if battery is None:
        log.info("       No battery (desktop): battery cross-check disabled automatically")
    else:
        r.check(bool(battery.power_plugged), "Charger plugged in (required during the night)",
                blocking=False)


def check_data(r: Report) -> None:
    files = ["halfhourly_local.parquet", "tabular.parquet", "sequences.npz"]
    missing = [f for f in files if not (DATA_PROCESSED / f).exists()]
    r.check(not missing, "Prepared data present" + (f" (missing: {missing}; run the 3 data "
                                                    "commands of HANDOVER.md)" if missing else ""))


BENCH = """
import time
from sobria.measure.affinity import pin_current_process
from sobria.models.base import load_splits
from sobria.models.registry import build
pin_current_process("P")
s = load_splits(("train", "val"))
total = 0.0
for family, size, params in (("lgbm", "gb200", {}), ("ridge", "rich", {}),
                             ("transformer", "t-medium", {"max_epochs": 2}),
                             ("mlp", "h256", {"max_epochs": 2})):
    t0 = time.perf_counter()
    build(family, size, n_threads=4, **params).fit(s["train"], s["val"])
    total += time.perf_counter() - t0
print(total)
"""


def benchmark(r: Report) -> None:
    """Same 4 fits as the reference timing, in a fresh process with 4 threads on the P-cores."""
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "OPENBLAS_NUM_THREADS": "4"}
    proc = subprocess.run([sys.executable, "-c", BENCH], env=env, cwd=ROOT, capture_output=True,
                          text=True)
    if proc.returncode != 0:
        r.check(False, f"Model benchmark failed: {proc.stderr.strip()[-300:]}")
        return
    total = float(proc.stdout.strip().splitlines()[-1])
    factor = total / REFERENCE_SECONDS
    est = {p: round(h * factor, 1) for p, h in REFERENCE_HOURS.items()}
    r.info.update({"benchmark_seconds": round(total, 2),
                   "speed_factor_vs_reference": round(factor, 2), "estimated_hours": est})
    log.info("       Benchmark %.1f s (reference laptop %.1f s): estimated night: compact %.1f h, "
             "full %.1f h", total, REFERENCE_SECONDS, est["compact"], est["full"])
    r.check(est["compact"] <= 12, "Compact campaign fits in one night (<= 12 h)", blocking=False)


HEAVY = {"vmmemwsl": "Docker Desktop / WSL (quit Docker, then run: wsl --shutdown)",
         "vmmem": "WSL / Hyper-V virtual machine (run: wsl --shutdown)",
         "com.docker.backend.exe": "Docker Desktop", "chrome.exe": "Chrome",
         "msedge.exe": "Edge", "notion.exe": "Notion", "teams.exe": "Teams",
         "ms-teams.exe": "Teams", "discord.exe": "Discord", "steam.exe": "Steam",
         "onedrive.exe": "OneDrive (pause syncing)"}


def check_background(r: Report) -> None:
    """Background activity is the main source of measurement noise (pilot: idle 3.3 W with a quiet
    machine vs 10 W with Docker/WSL + Chrome running)."""
    procs = list(psutil.process_iter(["name"]))
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.cpu_percent(None)
    system = psutil.cpu_percent(5)
    found = set()
    for p in procs:
        try:
            name = (p.info["name"] or "").lower()
            if name in HEAVY and (p.cpu_percent(None) > 1 or name.startswith("vmmem")):
                found.add(HEAVY[name])
        except psutil.Error:
            pass
    available_gb = psutil.virtual_memory().available / 2**30
    r.info.update({"background_cpu_percent": system, "available_ram_gb": round(available_gb, 1),
                   "heavy_processes": sorted(found)})
    r.check(system <= 15, f"Machine quiet: {system:.0f}% CPU used by other programs "
                          f"(must be <= 15% before the night)", blocking=False)
    r.check(available_gb >= 4, f"Free RAM >= 4 GB ({available_gb:.1f} GB)", blocking=False)
    if found:
        r.check(False, "Close before the night: " + "; ".join(sorted(found)), blocking=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("codecarbon", "lightgbm"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    r = Report()
    log.info("SobrIA preflight (Python %s)", sys.version.split()[0])
    check_machine(r)
    check_background(r)
    check_energy(r)
    if not r.blocking:
        check_codecarbon(r)
    check_data(r)
    if not r.blocking:
        benchmark(r)
    verdict = "GO" if not r.blocking else "NO-GO"
    r.info.update({"verdict": verdict, "blocking": r.blocking, "warnings": r.warnings,
                   "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    out = RESULTS / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    name = str(r.info.get("machine_model") or "machine").replace(" ", "_")
    (out / f"{name}.json").write_text(json.dumps(r.info, indent=2, default=str))
    log.info("\n==> %s%s", verdict, "" if not r.blocking else ": " + " | ".join(r.blocking))
    for w in r.warnings:
        log.info("    warning: %s", w)
    sys.exit(0 if verdict == "GO" else 1)


if __name__ == "__main__":
    main()
