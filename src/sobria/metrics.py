"""Accuracy metrics and the Diebold-Mariano test for comparing two forecasters."""

import numpy as np
from scipy import stats


def scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "mae_mw": float(np.abs(err).mean()),
        "rmse_mw": float(np.sqrt((err**2).mean())),
        "mape_pct": float((np.abs(err) / np.abs(y)).mean() * 100),
        "bias_mw": float(err.mean()),
    }


def diebold_mariano(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                    power: int = 1) -> dict[str, float]:
    """DM test on daily mean losses (removes intra-day correlation), Newey-West variance with
    lag 7 (weekly dependence) and the Harvey-Leybourne-Newbold small-sample correction.

    d_t > 0 means model A has larger loss on day t. Two-sided p-value.
    """
    loss_a = (np.abs(pred_a - y) ** power).reshape(len(y), -1).mean(axis=1)
    loss_b = (np.abs(pred_b - y) ** power).reshape(len(y), -1).mean(axis=1)
    d = loss_a - loss_b
    n = len(d)
    mean = d.mean()
    lag = 7
    gamma = [np.mean((d[k:] - mean) * (d[: n - k] - mean)) for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = mean / np.sqrt(var / n)
    correction = np.sqrt((n + 1 - 2 * lag + lag * (lag - 1) / n) / n)
    stat = dm * correction
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm_stat": float(stat), "p_value": float(p), "mean_loss_diff": float(mean)}
