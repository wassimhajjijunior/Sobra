"""Hardware/software fingerprint attached to every result row (brief: document the hardware)."""

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from functools import lru_cache
from typing import Any

import psutil

from sobria.measure.affinity import logical_cpus_by_kind
from sobria.paths import ROOT

LIBS = ("numpy", "pandas", "scikit-learn", "lightgbm", "torch", "codecarbon", "optuna")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                              cwd=ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def static_fingerprint() -> dict[str, Any]:
    """Things that do not change between runs of a campaign (cached)."""
    ps = (
        "$c=Get-CimInstance Win32_Processor;$b=Get-CimInstance Win32_BIOS;"
        "$s=Get-CimInstance Win32_ComputerSystem;"
        "@{cpu=$c.Name;bios=$b.SMBIOSBIOSVersion;model=$s.Model;maker=$s.Manufacturer}"
        "|ConvertTo-Json -Compress"
    )
    hw = json.loads(_run(["powershell", "-NoProfile", "-Command", ps]) or "{}")
    kinds = logical_cpus_by_kind()
    return {
        "machine_maker": hw.get("maker"),
        "machine_model": hw.get("model"),
        "cpu_name": hw.get("cpu") or platform.processor(),
        "bios": hw.get("bios"),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(logical=True),
        "p_logical_cpus": len(kinds["P"]),
        "e_logical_cpus": len(kinds["E"]),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": f"{platform.system()} {platform.release()} build {platform.version()}",
        "python": sys.version.split()[0],
        **{f"lib_{name}": importlib.metadata.version(name) for name in LIBS},
    }


def dynamic_fingerprint() -> dict[str, Any]:
    """Things that may change between runs: power state, plan, git state, threads, affinity."""
    battery = psutil.sensors_battery()
    scheme = _run(["powercfg", "/getactivescheme"])
    overlay = _run(["powercfg", "/getoverlayscheme"])
    commit = _run(["git", "rev-parse", "--short", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no"]))
    return {
        "on_ac": None if battery is None else bool(battery.power_plugged),
        "battery_percent": None if battery is None else battery.percent,
        "power_scheme": scheme.split(":", 1)[-1].strip() if scheme else None,
        "power_overlay": overlay.split(":", 1)[-1].strip() if overlay else None,
        "git_commit": commit or None,
        "git_dirty": dirty,
        "affinity": ",".join(map(str, psutil.Process().cpu_affinity())),
        **{v.lower(): os.environ.get(v) for v in THREAD_VARS},
        "running_processes": len(psutil.pids()),
    }


def fingerprint() -> dict[str, Any]:
    return {**static_fingerprint(), **dynamic_fingerprint()}
