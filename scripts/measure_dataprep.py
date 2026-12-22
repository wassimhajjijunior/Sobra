"""Measure the energy of data preparation (cleaning + feature building), done once per project.

Usage: uv run python scripts/measure_dataprep.py
Appends one JSON line to results/runs/dataprep.jsonl.
"""

import json
import logging

from sobria.data import clean, features
from sobria.measure.affinity import pin_current_process
from sobria.measure.fingerprint import fingerprint
from sobria.measure.harness import measure_idle_power, measure_phase, run_for_min_duration
from sobria.paths import RUNS_DIR

log = logging.getLogger("dataprep")


def prepare() -> None:
    clean.main()
    features.build()


def main() -> None:
    pin_current_process("P")
    idle = measure_idle_power(60)
    with measure_phase("dataprep", idle) as out:
        _, calls = run_for_min_duration(prepare, 30.0)
    record = {**fingerprint(), **out[0].flat("dataprep"), "dataprep_calls": calls}
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with (RUNS_DIR / "dataprep.jsonl").open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    log.info("data preparation: %.1f J net (pkg) per call, %d calls",
             record["dataprep_net_j_pkg"] / calls, calls)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    log.setLevel(logging.INFO)
    main()
