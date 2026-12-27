"""Energy sources sampled in the background during a measured phase.

* EmiSource: Intel RAPL counters exposed by Windows 11's Energy Meter Interface (no admin needed).
  Channels on our machine: PKG (whole package), PP0 (cores), PP1 (integrated GPU), DRAM.
* BatterySource: whole-laptop discharge power reported by the battery fuel gauge (WMI
  root\\wmi BatteryStatus.DischargeRate, mW). Only meaningful when the charger is unplugged.
* Process statistics (RSS, CPU %) are sampled with the EMI thread.

Each source runs in a daemon thread; its sampling overhead is part of the idle baseline, and the
protocol measures it explicitly (observer effect).
"""

import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import psutil
from codecarbon.core import windows_emi

log = logging.getLogger(__name__)

PWH_TO_J = 3.6e-9  # 1 pWh = 1e-12 Wh = 3.6e-9 J
CHANNEL_ALIASES = {"PKG": "pkg", "PP0": "cores", "PP1": "igpu", "DRAM": "dram"}


@dataclass
class Trace:
    t: list[float] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)


class EmiSource:
    """Samples every EMI channel; energy is the counter delta between first and last sample."""

    def __init__(self, interval_s: float = 0.5) -> None:
        paths = windows_emi.list_emi_device_paths()
        if not paths:
            raise RuntimeError("Windows Energy Meter Interface not available on this machine")
        self.device = paths[0]
        raw_names = windows_emi._read_device_channels(self.device)  # noqa: SLF001
        self.channels = [self._alias(n) for n in raw_names]
        self.interval_s = interval_s
        self.trace = Trace()
        self.rss_mb: list[float] = []
        self.cpu_percent: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()

    @staticmethod
    def _alias(name: str) -> str:
        for key, alias in CHANNEL_ALIASES.items():
            if name.upper().endswith(key):
                return alias
        return name.lower()

    def _read(self) -> tuple[list[int], list[int]]:
        m = windows_emi._read_device_measurements(self.device, len(self.channels))  # noqa: SLF001
        return [e for e, _ in m], [t for _, t in m]

    def _sample(self) -> None:
        energies, _ = self._read()
        self.trace.t.append(time.perf_counter())
        self.trace.values.append([float(e) for e in energies])

    def _run(self) -> None:
        psutil.cpu_percent(None)
        while not self._stop.wait(self.interval_s):
            self._sample()
            self.rss_mb.append(self._proc.memory_info().rss / 2**20)
            self.cpu_percent.append(psutil.cpu_percent(None))

    def start(self) -> None:
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()

    def energy_j(self) -> dict[str, float]:
        v = np.asarray(self.trace.values)
        delta = (v[-1] - v[0]) * PWH_TO_J
        return dict(zip(self.channels, delta.tolist(), strict=True))

    def power_trace_w(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        t = np.asarray(self.trace.t)
        v = np.asarray(self.trace.values) * PWH_TO_J
        dt = np.diff(t)
        power = np.diff(v, axis=0) / dt[:, None]
        mid = (t[1:] + t[:-1]) / 2 - t[0]
        return mid, {c: power[:, i] for i, c in enumerate(self.channels)}


_BATTERY_PS = (
    "$ErrorActionPreference='Stop';"
    "while($true){$b=Get-CimInstance -Namespace root\\wmi -ClassName BatteryStatus;"
    "$s=@($b)[0];"
    "[Console]::Out.WriteLine(\"$([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds());"
    "$($s.DischargeRate);$($s.ChargeRate);$($s.PowerOnline);$($s.RemainingCapacity)\");"
    "[Console]::Out.Flush();Start-Sleep -Milliseconds {interval_ms}}"
)


def battery_present() -> bool:
    """False on desktops (no battery): the battery source is then skipped instead of stalling."""
    return psutil.sensors_battery() is not None


@dataclass
class BatterySample:
    t: float
    discharge_mw: float
    charge_mw: float
    on_ac: bool
    remaining_mwh: float


class BatterySource:
    """Whole-system power from the battery fuel gauge, via a long-lived PowerShell loop."""

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = interval_s
        self.samples: list[BatterySample] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def _reader(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            parts = line.strip().split(";")
            if len(parts) != 5:
                continue
            try:
                self.samples.append(BatterySample(
                    t=time.perf_counter(),
                    discharge_mw=float(parts[1]),
                    charge_mw=float(parts[2]),
                    on_ac=parts[3].lower() == "true",
                    remaining_mwh=float(parts[4]),
                ))
            except ValueError:
                log.debug("unparsable battery line: %r", line)

    def start(self) -> None:
        script = _BATTERY_PS.replace("{interval_ms}", str(int(self.interval_s * 1000)))
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        deadline = time.perf_counter() + 15
        while not self.samples and time.perf_counter() < deadline:
            time.sleep(0.1)
        if not self.samples:
            log.warning("battery source produced no sample within 15 s")

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()
            self._proc.wait(timeout=10)
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self, t0: float, t1: float) -> dict[str, float | bool | None]:
        window = [s for s in self.samples if t0 <= s.t <= t1]
        if len(window) < 2:
            return {"battery_energy_j": None, "battery_on_ac": None, "battery_samples": len(window)}
        t = np.array([s.t for s in window])
        p = np.array([s.discharge_mw for s in window]) / 1000.0
        on_ac = any(s.on_ac for s in window)
        energy = float(np.trapezoid(p, t)) * (t1 - t0) / (t[-1] - t[0])
        capacity_drop = (window[0].remaining_mwh - window[-1].remaining_mwh) * 3.6
        return {
            "battery_energy_j": None if on_ac else energy,
            "battery_capacity_drop_j": None if on_ac else capacity_drop,
            "battery_mean_power_w": None if on_ac else float(p.mean()),
            "battery_on_ac": on_ac,
            "battery_samples": len(window),
            "battery_distinct_values": int(len(np.unique(p))),
        }
