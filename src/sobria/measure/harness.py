"""Measure the energy of one phase (training, inference, ...) with every available source.

Protocol per phase (see docs/protocol.md):
  1. optional cooldown until package power is back near idle;
  2. idle baseline (P_idle per channel) measured just before the phase;
  3. phase measured with EMI/RAPL + CodeCarbon + battery in parallel;
  4. E_net = E_gross - P_idle * duration, for every channel.
"""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from codecarbon import OfflineEmissionsTracker

from sobria.measure.sources import BatterySource, EmiSource, battery_present

log = logging.getLogger(__name__)

CODECARBON_COUNTRY = "TUN"  # where the bench runs; CO2 is recomputed ourselves for scenarios


@dataclass
class PhaseResult:
    label: str
    duration_s: float
    gross_j: dict[str, float]
    idle_w: dict[str, float]
    net_j: dict[str, float]
    mean_power_w: dict[str, float]
    median_power_w: dict[str, float] = field(default_factory=dict)
    window_std_w: dict[str, float] = field(default_factory=dict)
    codecarbon: dict[str, Any] = field(default_factory=dict)
    battery: dict[str, Any] = field(default_factory=dict)
    peak_rss_mb: float = 0.0
    mean_cpu_percent: float = 0.0

    def flat(self, prefix: str) -> dict[str, Any]:
        out: dict[str, Any] = {f"{prefix}_duration_s": self.duration_s}
        for key in ("gross_j", "net_j", "idle_w", "mean_power_w"):
            for ch, v in getattr(self, key).items():
                out[f"{prefix}_{key}_{ch}"] = v
        for k, v in self.codecarbon.items():
            out[f"{prefix}_cc_{k}"] = v
        for k, v in self.battery.items():
            out[f"{prefix}_{k}"] = v
        out[f"{prefix}_peak_rss_mb"] = self.peak_rss_mb
        out[f"{prefix}_mean_cpu_percent"] = self.mean_cpu_percent
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_idle_power(seconds: float = 60.0, settle_s: float = 10.0, use_codecarbon: bool = True,
                       use_battery: bool = True) -> dict[str, float]:
    """Mean power per EMI channel while the process sleeps, with the *same observers running*
    as during a measured phase (so their own overhead cancels out in E_net).

    The mean (not the median) is used because energy integrates background spikes too. The
    spread of 5 s window means is returned as `<channel>_noise_w` (measurement noise floor).
    """
    time.sleep(settle_s)
    with measure_phase("idle", {}, use_codecarbon=use_codecarbon, use_battery=use_battery) as out:
        time.sleep(seconds)
    result = out[0]
    idle = dict(result.mean_power_w)
    for ch, noise in result.window_std_w.items():
        idle[f"{ch}_noise_w"] = noise
    return idle


def run_for_min_duration(fn: Callable[[], Any], min_seconds: float) -> tuple[Any, int]:
    """Repeat `fn` until at least `min_seconds` elapsed (always >= 1 call). Returns the last
    result and the number of calls, so per-call energy = phase energy / calls."""
    calls = 0
    t_end = time.perf_counter() + min_seconds
    result = None
    while True:
        result = fn()
        calls += 1
        if time.perf_counter() >= t_end:
            return result, calls


def cooldown(idle_pkg_w: float, tolerance: float = 1.15, window_s: float = 10.0,
             max_wait_s: float = 180.0) -> float:
    """Wait until the rolling mean package power is within `tolerance` x idle. Returns wait time."""
    emi = EmiSource(0.5)
    emi.start()
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < max_wait_s:
            time.sleep(window_s)
            _, power = emi.power_trace_w()
            n = int(window_s / emi.interval_s)
            if len(power["pkg"]) >= n and power["pkg"][-n:].mean() <= tolerance * idle_pkg_w:
                break
        else:
            log.warning("cooldown timed out after %.0f s", max_wait_s)
    finally:
        emi.stop()
    return time.perf_counter() - t0


@contextmanager
def measure_phase(label: str, idle_w: dict[str, float], use_codecarbon: bool = True,
                  use_battery: bool = True, interval_s: float = 0.5) -> Iterator[list[PhaseResult]]:
    """Context manager; the PhaseResult is appended to the yielded list on exit.

        with measure_phase("train", idle) as out:
            model.fit(X, y)
        result = out[0]
    """
    emi = EmiSource(interval_s)
    battery = BatterySource() if use_battery and battery_present() else None
    tracker = None
    if use_codecarbon:
        tracker = OfflineEmissionsTracker(
            country_iso_code=CODECARBON_COUNTRY, measure_power_secs=1, tracking_mode="machine",
            log_level="error", output_methods=[], allow_multiple_runs=True,
        )
    if battery:
        battery.start()
    holder: list[PhaseResult] = []
    if tracker:
        tracker.start()
    emi.start()
    t0 = time.perf_counter()
    try:
        yield holder
    finally:
        t1 = time.perf_counter()
        emi.stop()
        cc: dict[str, Any] = {}
        if tracker:
            tracker.stop()
            data = tracker.final_emissions_data
            cc = {
                "energy_kwh": data.energy_consumed, "cpu_energy_kwh": data.cpu_energy,
                "ram_energy_kwh": data.ram_energy, "cpu_power_w": data.cpu_power,
                "emissions_kg": data.emissions,
                "hardware": ",".join(
                    f"{type(h).__name__}:{getattr(h, '_mode', '')}"
                    for h in getattr(tracker, "_hardware", [])
                ),
            }
            cc["tracking_mode"] = data.tracking_mode
        batt = battery.summary(t0, t1) if battery else {}
        if battery:
            battery.stop()
        duration = t1 - t0
        gross = emi.energy_j()
        net = {ch: gross[ch] - idle_w.get(ch, 0.0) * duration for ch in gross}
        _, trace = emi.power_trace_w()
        per_window = max(1, int(5.0 / interval_s))
        window_std = {}
        for ch, p in trace.items():
            n_win = len(p) // per_window
            means = p[: n_win * per_window].reshape(n_win, per_window).mean(axis=1)
            window_std[ch] = float(means.std(ddof=1)) if n_win > 1 else float("nan")
        holder.append(PhaseResult(
            label=label, duration_s=duration, gross_j=gross, idle_w=idle_w, net_j=net,
            mean_power_w={ch: e / duration for ch, e in gross.items()},
            median_power_w={ch: float(np.median(p)) for ch, p in trace.items()},
            window_std_w=window_std,
            codecarbon=cc, battery=batt,
            peak_rss_mb=float(np.max(emi.rss_mb)) if emi.rss_mb else 0.0,
            mean_cpu_percent=float(np.mean(emi.cpu_percent)) if emi.cpu_percent else 0.0,
        ))
