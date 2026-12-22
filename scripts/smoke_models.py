"""Fit each requested config once and print validation/test accuracy and wall time.

Usage: uv run python scripts/smoke_models.py ridge:basic lgbm:gb200 ... [--threads 8]
"""

import argparse
import json
import logging
import time

from sobria.metrics import scores
from sobria.models.base import load_splits
from sobria.models.registry import build

log = logging.getLogger("smoke")


def main(configs: list[str], threads: int, params: dict) -> None:
    splits = load_splits()
    for cfg in configs:
        family, size = cfg.split(":")
        model = build(family, size, seed=0, n_threads=threads, **params)
        t0 = time.perf_counter()
        model.fit(splits["train"], splits["val"])
        fit_s = time.perf_counter() - t0
        val = scores(splits["val"].y, model.predict(splits["val"]))
        test = scores(splits["test"].y, model.predict(splits["test"]))
        log.info("%-22s fit %7.1fs  params %9d  epochs %s  val MAE %6.0f MW  test MAE %6.0f MW "
                 "(MAPE %.2f%%)", model.name, fit_s, model.n_params(),
                 getattr(model, "epochs_", "-"), val["mae_mw"], test["mae_mw"], test["mape_pct"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--params", default="{}", help="JSON overrides, e.g. '{\"max_epochs\": 2}'")
    parser.add_argument("--debug", action="store_true", help="log every training epoch")
    args = parser.parse_args()
    if args.debug:
        logging.getLogger("sobria.models.neural").setLevel(logging.DEBUG)
    main(args.configs, args.threads, json.loads(args.params))
