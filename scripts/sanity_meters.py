"""Sanity check of the measurement chain: idle power, then a fixed synthetic CPU load.

Prints, for each load level, energy from EMI/RAPL (per channel), CodeCarbon and the battery.
Usage: uv run python scripts/sanity_meters.py [--seconds 20]
"""

import argparse
import json
import logging
import time

import numpy as np

from sobria.measure.fingerprint import fingerprint
from sobria.measure.harness import measure_idle_power, measure_phase

log = logging.getLogger("sanity")


def busy_matmul(seconds: float, n: int = 512) -> int:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    count = 0
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        a = np.tanh(a @ a / n)
        count += 1
    return count


def main(seconds: float) -> None:
    log.info("fingerprint: %s", json.dumps(fingerprint(), default=str))
    idle = measure_idle_power(30, settle_s=10)
    log.info("idle power W: %s", {k: round(v, 2) for k, v in idle.items()})
    for label, work in (("sleep", lambda: time.sleep(seconds)),
                        ("matmul", lambda: busy_matmul(seconds))):
        with measure_phase(label, idle) as out:
            work()
        r = out[0]
        cc_j = (r.codecarbon.get("energy_kwh") or 0) * 3.6e6
        cc_cpu_j = (r.codecarbon.get("cpu_energy_kwh") or 0) * 3.6e6
        log.info(
            "%s: %.1fs | EMI gross J %s | net J %s | CodeCarbon total %.1f J (cpu %.1f J) [%s] | "
            "battery %s | cpu%% %.0f",
            label, r.duration_s, {k: round(v, 1) for k, v in r.gross_j.items()},
            {k: round(v, 1) for k, v in r.net_j.items()}, cc_j, cc_cpu_j,
            r.codecarbon.get("hardware"), r.battery, r.mean_cpu_percent,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=20.0)
    main(parser.parse_args().seconds)
