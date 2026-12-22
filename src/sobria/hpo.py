"""Hyperparameter search with an equal trial budget per (family, size), energy-measured as a
whole (hypothesis H3: the search costs more than the final training).

    uv run python -m sobria.hpo campaign --trials 20 [--only lgbm:gb200 ...]
Writes results/runs/hpo/hpo.jsonl and configs/best_params.yaml.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from typing import Any

import yaml

from sobria.paths import CONFIGS, ROOT, RUNS_DIR

log = logging.getLogger("sobria.hpo")


def suggest(trial: Any, family: str, size: str) -> dict[str, Any]:
    if family == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if family == "forest":
        if size == "tree":
            return {"max_depth": trial.suggest_int("max_depth", 6, 30),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50)}
        return {"min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
                "max_features": trial.suggest_float("max_features", 0.2, 1.0)}
    if family == "lgbm":
        from sobria.models.classical import LgbmModel
        base_lr = LgbmModel.SIZES[size][1]
        return {"learning_rate": trial.suggest_float("learning_rate", base_lr / 2, base_lr * 2,
                                                     log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if family == "mlp":
        return {"lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048])}
    if family == "transformer":
        return {"lr": trial.suggest_float("lr", 1e-4, 2e-3, log=True),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
                "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128])}
    raise ValueError(f"no search space for {family}")


def study(family: str, size: str, n_trials: int, threads: int, cores: str,
          idle_s: float) -> dict[str, Any]:
    import numpy as np
    import optuna

    from sobria.measure.affinity import pin_current_process
    from sobria.measure.fingerprint import fingerprint
    from sobria.measure.harness import measure_idle_power, measure_phase
    from sobria.models.base import load_splits
    from sobria.models.registry import build

    pin_current_process(cores)
    splits = load_splits(("train", "val"))
    record: dict[str, Any] = {"family": family, "size": size, "n_trials": n_trials,
                              "threads": threads, "cores": cores, **fingerprint()}
    idle = measure_idle_power(idle_s, settle_s=10.0)
    record.update({f"idle_{k}": v for k, v in idle.items()})
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, family, size)
        model = build(family, size, seed=0, n_threads=threads, **params)

        def report(epoch: int, score: float) -> None:
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model.on_epoch = report
        model.fit(splits["train"], splits["val"])
        return float(np.abs(model.predict(splits["val"]) - splits["val"].y).mean())

    sampler = optuna.samplers.TPESampler(seed=2026)
    # Median pruning for epoch-based models: a trial stops once its validation MAE is worse than
    # the median of earlier trials at the same epoch (after 5 warm-up trials and 5 epochs).
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    st = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    with measure_phase("hpo", idle) as out:
        st.optimize(objective, n_trials=n_trials)
    record.update(out[0].flat("hpo"))
    record.update({"best_val_mae_mw": st.best_value, "best_params": st.best_params,
                   "trial_values": [t.value for t in st.trials],
                   "trial_states": [t.state.name for t in st.trials],
                   "trial_durations_s": [(t.datetime_complete - t.datetime_start).total_seconds()
                                         for t in st.trials]})
    return record


def campaign(n_trials: int, threads: int, cores: str, idle_s: float, only: list[str]) -> None:
    from sobria.models.registry import all_configs

    out_dir = RUNS_DIR / "hpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = out_dir / "hpo.jsonl"
    done = set()
    if results.exists():
        done = {f"{r['family']}:{r['size']}" for r in map(json.loads, results.read_text()
                                                         .splitlines()) if r}
    configs = [f"{f}:{s}" for f, s in all_configs(include_references=False)]
    configs = [c for c in configs if (not only or c in only) and c not in done]
    env = {**os.environ, **{v: str(threads) for v in
                            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    from sobria.measure.keepawake import keep_awake

    with keep_awake():
        _run_studies(configs, n_trials, threads, cores, idle_s, out_dir, results, env)
    write_best_params()


def _run_studies(configs: list[str], n_trials: int, threads: int, cores: str, idle_s: float,
                 out_dir: Any, results: Any, env: dict[str, str]) -> None:
    for cfg in configs:
        family, size = cfg.split(":")
        tmp = out_dir / f"{family}-{size}.json"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "sobria.hpo", "one", "--family", family, "--size", size,
             "--trials", str(n_trials), "--threads", str(threads), "--cores", cores,
             "--idle-s", str(idle_s), "--out", str(tmp)],
            env=env, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp.exists():
            log.error("hpo %s failed:\n%s", cfg, proc.stderr[-3000:])
            continue
        with results.open("a") as f:
            f.write(tmp.read_text().strip() + "\n")
        tmp.unlink()
        log.info("hpo %s done in %.0fs", cfg, time.perf_counter() - t0)


def write_best_params() -> None:
    results = RUNS_DIR / "hpo" / "hpo.jsonl"
    best = {f"{r['family']}:{r['size']}": r["best_params"]
            for r in map(json.loads, results.read_text().splitlines()) if r}
    (CONFIGS / "best_params.yaml").write_text(
        "# Generated by sobria.hpo from results/runs/hpo/hpo.jsonl. Do not edit by hand.\n"
        + yaml.safe_dump(best, sort_keys=True))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("campaign", "one"):
        p = sub.add_parser(name)
        p.add_argument("--trials", type=int, default=20)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--cores", default="P")
        p.add_argument("--idle-s", type=float, default=60.0)
        if name == "one":
            p.add_argument("--family", required=True)
            p.add_argument("--size", required=True)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    if args.cmd == "campaign":
        campaign(args.trials, args.threads, args.cores, args.idle_s, args.only)
        return
    record = study(args.family, args.size, args.trials, args.threads, args.cores, args.idle_s)
    with open(args.out, "w") as f:
        json.dump(record, f, default=str)


if __name__ == "__main__":
    main()
