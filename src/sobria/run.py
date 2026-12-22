"""Measured runs and campaigns.

One run = one (family, size, seed, threads, cores) configuration, executed in a fresh Python
process so that memory, thread pools and caches never leak from one run into the next.

    uv run python -m sobria.run campaign configs/campaign_main.yaml
    uv run python -m sobria.run one --family lgbm --size gb200 --seed 0 --out results/x.json
"""

import argparse
import json
import logging
import os
import random
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sobria.paths import ROOT, RUNS_DIR

log = logging.getLogger("sobria.run")


@dataclass(frozen=True)
class RunSpec:
    family: str
    size: str
    seed: int
    threads: int
    cores: str
    repetition: int
    params: dict[str, Any]
    idle_s: float
    min_window_s: float
    campaign: str

    @property
    def run_id(self) -> str:
        return (f"{self.campaign}__{self.family}-{self.size}__s{self.seed}__t{self.threads}"
                f"{self.cores}__r{self.repetition}")


# --------------------------------------------------------------------------------------------
# Child process: one measured run
# --------------------------------------------------------------------------------------------

def execute(spec: RunSpec) -> dict[str, Any]:
    import numpy as np

    from sobria.measure.affinity import pin_current_process
    from sobria.measure.fingerprint import fingerprint
    from sobria.measure.harness import (
        cooldown,
        measure_idle_power,
        measure_phase,
        run_for_min_duration,
    )
    from sobria.metrics import scores
    from sobria.models.base import load_splits
    from sobria.models.registry import build

    cpus = pin_current_process(spec.cores)
    splits = load_splits()
    train, val, test = splits["train"], splits["val"], splits["test"]
    one_day = test.last_days(1)

    record: dict[str, Any] = {"run_id": spec.run_id, **spec.__dict__, "pinned_cpus": len(cpus),
                              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    record.update(fingerprint())

    idle = measure_idle_power(spec.idle_s, settle_s=10.0)
    record.update({f"idle_{k}": v for k, v in idle.items()})

    def fit_once() -> Any:
        return build(spec.family, spec.size, seed=spec.seed, n_threads=spec.threads,
                     **spec.params).fit(train, val)

    with measure_phase("train", idle) as out:
        model, fit_calls = run_for_min_duration(fit_once, spec.min_window_s)
    record.update(out[0].flat("train"))
    record["train_calls"] = fit_calls

    for label, data in (("infer_test", test), ("infer_day", one_day)):
        record[f"{label}_cooldown_s"] = cooldown(idle["pkg"])
        with measure_phase(label, idle) as out:
            _, calls = run_for_min_duration(lambda d=data: model.predict(d), spec.min_window_s)
        record.update(out[0].flat(label))
        record[f"{label}_calls"] = calls
        record[f"{label}_predictions_per_call"] = data.n_days * 48

    pred_val, pred_test = model.predict(val), model.predict(test)
    record.update({f"val_{k}": v for k, v in scores(val.y, pred_val).items()})
    record.update({f"test_{k}": v for k, v in scores(test.y, pred_test).items()})
    record.update({"n_params": model.n_params(), "model_bytes": model.size_bytes(),
                   "epochs": getattr(model, "epochs_", None),
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})

    pred_dir = RUNS_DIR / spec.campaign / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{spec.run_id}.npz", test=pred_test.astype("float32"))
    return record


# --------------------------------------------------------------------------------------------
# Parent process: campaign orchestration
# --------------------------------------------------------------------------------------------

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def expand(campaign_file: Path) -> tuple[str, list[RunSpec], dict[str, Any]]:
    cfg = yaml.safe_load(campaign_file.read_text())
    name = cfg["name"]
    best_params: dict[str, Any] = {}
    if cfg.get("best_params"):
        path = ROOT / cfg["best_params"]
        if path.exists():
            best_params = yaml.safe_load(path.read_text()) or {}
        else:
            log.warning("%s not found (run the HPO first): default hyperparameters used", path)
    specs = []
    for entry in cfg["runs"]:
        family = entry["family"]
        for size in entry["sizes"]:
            params = {**best_params.get(f"{family}:{size}", {}), **entry.get("params", {})}
            for threads in entry.get("threads", cfg.get("threads", [4])):
                for cores in entry.get("cores", cfg.get("cores", ["P"])):
                    for rep in range(entry.get("repetitions", cfg.get("repetitions", 5))):
                        specs.append(RunSpec(
                            family=family, size=size, seed=rep, threads=threads, cores=cores,
                            repetition=rep, params=params,
                            idle_s=cfg.get("idle_s", 60.0),
                            min_window_s=cfg.get("min_window_s", 30.0), campaign=name))
    random.Random(cfg.get("order_seed", 2026)).shuffle(specs)
    return name, specs, cfg


def run_campaign(campaign_file: Path, dry_run: bool = False) -> None:
    name, specs, cfg = expand(campaign_file)
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = out_dir / "runs.jsonl"
    done = set()
    if results.exists():
        done = {json.loads(line)["run_id"] for line in results.read_text().splitlines() if line}
    todo = [s for s in specs if s.run_id not in done]
    log.info("campaign %s: %d runs, %d already done, %d to go", name, len(specs), len(done),
             len(todo))
    if dry_run:
        for s in todo:
            log.info("  %s", s.run_id)
        return
    if cfg.get("require_ac"):
        import psutil

        battery = psutil.sensors_battery()
        if battery is not None and not battery.power_plugged:
            raise SystemExit("campaign requires mains power: plug the charger in and restart")
    from sobria.measure.keepawake import keep_awake

    with keep_awake():
        _run_specs(todo, out_dir, results, cfg)


def _run_specs(todo: list[RunSpec], out_dir: Path, results: Path, cfg: dict[str, Any]) -> None:
    for i, spec in enumerate(todo, 1):
        env = {**os.environ, **{v: str(spec.threads) for v in THREAD_ENV},
               "PYTHONHASHSEED": str(spec.seed)}
        tmp = out_dir / f"{spec.run_id}.json"
        cmd = [sys.executable, "-m", "sobria.run", "one", "--spec", json.dumps(spec.__dict__),
               "--out", str(tmp)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp.exists():
            log.error("run %s failed:\n%s", spec.run_id, proc.stderr[-3000:])
            (out_dir / "failures.log").open("a").write(f"{spec.run_id}\n{proc.stderr}\n")
            continue
        with results.open("a") as f:
            f.write(tmp.read_text().strip() + "\n")
        tmp.unlink()
        log.info("[%d/%d] %s done in %.0fs", i, len(todo), spec.run_id, time.perf_counter() - t0)
        time.sleep(cfg.get("pause_between_runs_s", 5))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("campaign")
    c.add_argument("file", type=Path)
    c.add_argument("--dry-run", action="store_true")
    o = sub.add_parser("one")
    o.add_argument("--spec", required=True, help="RunSpec as JSON")
    o.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.cmd == "campaign":
        run_campaign(args.file, args.dry_run)
        return
    spec = RunSpec(**json.loads(args.spec))
    try:
        record = execute(spec)
    except Exception:
        log.error("run failed:\n%s", traceback.format_exc())
        raise
    args.out.write_text(json.dumps(record, default=str))


if __name__ == "__main__":
    main()
