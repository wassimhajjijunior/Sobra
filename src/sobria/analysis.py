"""Turn campaign results into the tables and figures of the report.

    uv run python -m sobria.analysis results/runs/<campaign>
Writes <campaign>/summary.csv, frontier.csv, dm_tests.csv, lifecycle.csv and figures/*.png.
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from sobria.metrics import diebold_mariano  # noqa: E402
from sobria.models.base import load_splits  # noqa: E402
from sobria.models.registry import REFERENCES  # noqa: E402
from sobria.paths import CONFIGS, RUNS_DIR  # noqa: E402

log = logging.getLogger("sobria.analysis")

ENERGY = "train_net_j_pkg"


def load_runs(campaign_dir: Path) -> pd.DataFrame:
    lines = (campaign_dir / "runs.jsonl").read_text().splitlines()
    df = pd.DataFrame([json.loads(x) for x in lines if x])
    df["config"] = df["family"] + "-" + df["size"]
    df["train_j_per_fit"] = df["train_net_j_pkg"] / df["train_calls"]
    df["train_gross_j_per_fit"] = df["train_gross_j_pkg"] / df["train_calls"]
    df["train_s_per_fit"] = df["train_duration_s"] / df["train_calls"]
    df["cc_train_j_per_fit"] = df["train_cc_energy_kwh"] * 3.6e6 / df["train_calls"]
    for ph in ("infer_test", "infer_day"):
        n_pred = df[f"{ph}_calls"] * df[f"{ph}_predictions_per_call"]
        df[f"{ph}_mj_per_pred"] = df[f"{ph}_net_j_pkg"] / n_pred * 1e3
    df["infer_day_j_per_forecast"] = df["infer_day_net_j_pkg"] / df["infer_day_calls"]
    return df


def ci95(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["train_j_per_fit", "train_gross_j_per_fit", "train_s_per_fit",
               "cc_train_j_per_fit", "infer_day_j_per_forecast", "infer_test_mj_per_pred",
               "test_mae_mw", "test_mape_pct", "test_rmse_mw", "test_bias_mw", "n_params",
               "model_bytes", "train_peak_rss_mb"]
    rows = []
    for (family, size, threads, cores), g in df.groupby(["family", "size", "threads", "cores"]):
        row = {"family": family, "size": size, "config": f"{family}-{size}", "threads": threads,
               "cores": cores, "n": len(g)}
        for m in metrics:
            row[m] = g[m].mean()
            row[f"{m}_ci95"] = ci95(g[m])
        row["train_energy_cv"] = g["train_j_per_fit"].std(ddof=1) / g["train_j_per_fit"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("train_j_per_fit").reset_index(drop=True)


def pareto_front(summary: pd.DataFrame, energy: str = "train_j_per_fit",
                 error: str = "test_mae_mw") -> pd.DataFrame:
    """Configurations not dominated (lower energy AND lower error) by any other one."""
    s = summary.sort_values(energy)
    front, best = [], np.inf
    for _, row in s.iterrows():
        if row[error] < best:
            front.append(row)
            best = row[error]
    out = pd.DataFrame(front).reset_index(drop=True)
    out["delta_mae_mw"] = -out[error].diff()
    out["delta_energy_j"] = out[energy].diff()
    out["marginal_j_per_mw"] = out["delta_energy_j"] / out["delta_mae_mw"]
    out["energy_multiple"] = out[energy] / out[energy].shift()
    return out


def kneedle(front: pd.DataFrame, energy: str = "train_j_per_fit",
            error: str = "test_mae_mw") -> int | None:
    """Kneedle (Satopaa et al., 2011) on log10(energy) vs error, decreasing convex curve.
    Returns the index (in `front`) of the knee, i.e. where extra energy stops paying."""
    if len(front) < 3:
        return None
    x = np.log10(np.maximum(front[energy].to_numpy(dtype=float), 1e-9))
    y = front[error].to_numpy(dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y.max() - y) / (y.max() - y.min())  # accuracy gain, increasing in [0, 1]
    return int(np.argmax(yn - xn))


def dm_along_front(front: pd.DataFrame, df: pd.DataFrame, campaign_dir: Path) -> pd.DataFrame:
    """Is each frontier step's accuracy gain statistically significant? Uses the seed-0 run."""
    y = load_splits(("test",))["test"].y
    preds = {}
    for cfg in front["config"]:
        run = df[(df["config"] == cfg) & (df["repetition"] == 0)].iloc[0]
        with np.load(campaign_dir / "predictions" / f"{run['run_id']}.npz") as npz:
            preds[cfg] = npz["test"].astype("float64")
    rows = []
    cfgs = list(front["config"])
    for a, b in zip(cfgs[:-1], cfgs[1:], strict=True):
        r = diebold_mariano(y, preds[a], preds[b])
        rows.append({"from": a, "to": b, **r, "significant_5pct": r["p_value"] < 0.05})
    return pd.DataFrame(rows)


def lifecycle(summary: pd.DataFrame, hpo: pd.DataFrame | None, years: float = 1.0
              ) -> pd.DataFrame:
    """E_total over `years` for several retraining policies (net package energy, kJ)."""
    rows = []
    for _, r in summary.iterrows():
        e_hpo = 0.0
        if hpo is not None and r["config"] in set(hpo["config"]):
            e_hpo = float(hpo.loc[hpo["config"] == r["config"], "hpo_net_j_pkg"].iloc[0])
        for policy, n_retrain in (("yearly", 1), ("monthly", 12), ("weekly", 52), ("daily", 365)):
            n = n_retrain * years
            e_train = n * r["train_j_per_fit"]
            e_infer = 365 * years * r["infer_day_j_per_forecast"]
            total = e_hpo + e_train + e_infer
            rows.append({"config": r["config"], "policy": policy, "hpo_kj": e_hpo / 1e3,
                         "train_kj": e_train / 1e3, "infer_kj": e_infer / 1e3,
                         "total_kj": total / 1e3,
                         "dominant": max((("hpo", e_hpo), ("train", e_train),
                                          ("inference", e_infer)), key=lambda t: t[1])[0]})
    return pd.DataFrame(rows)


def carbon(summary: pd.DataFrame) -> pd.DataFrame:
    grids = yaml.safe_load((CONFIGS / "carbon.yaml").read_text())["grids"]
    out = summary[["config", "train_j_per_fit"]].copy()
    for name, g in grids.items():
        out[f"train_mg_co2e_{name}"] = out["train_j_per_fit"] / 3.6e6 * g["g_per_kwh"] * 1e3
    return out


def plot_frontier(summary: pd.DataFrame, front: pd.DataFrame, knee: int | None,
                  path: Path, references: dict[str, float], energy: str = "train_j_per_fit",
                  xlabel: str = "Training energy per fit, net CPU package (J, log scale)",
                  title: str = "Accuracy vs training energy (mean ± 95% CI)") -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, mae), style in zip(references.items(), (":", "-."), strict=False):
        ax.axhline(mae, color="grey", ls=style, lw=1, label=f"{name} (reference)")
    for family, g in summary.groupby("family"):
        ax.errorbar(g[energy], g["test_mae_mw"], xerr=g[f"{energy}_ci95"],
                    yerr=g["test_mae_mw_ci95"], fmt="o", capsize=3, label=family)
        for _, r in g.iterrows():
            ax.annotate(r["size"], (r[energy], r["test_mae_mw"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.plot(front[energy], front["test_mae_mw"], "k--", lw=1, label="Pareto front")
    if knee is not None:
        k = front.iloc[knee]
        ax.scatter([k[energy]], [k["test_mae_mw"]], s=250, facecolors="none",
                   edgecolors="red", lw=2, label=f"knee: {k['config']}")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test MAE 2023-2024 (MW)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def measurement_bias(df: pd.DataFrame) -> pd.DataFrame:
    """CodeCarbon vs RAPL on the same training phases: does CodeCarbon's CPU part match the
    package counter, and how much of its total is its RAM model? (brief: control of bias)."""
    out = df.assign(
        cc_cpu_j=df["train_cc_cpu_energy_kwh"] * 3.6e6,
        cc_ram_j=df["train_cc_ram_energy_kwh"] * 3.6e6,
        cc_total_j=df["train_cc_energy_kwh"] * 3.6e6,
    )
    out["cc_cpu_over_rapl"] = out["cc_cpu_j"] / out["train_gross_j_pkg"]
    out["cc_ram_share"] = out["cc_ram_j"] / out["cc_total_j"]
    out["cc_total_over_rapl_net"] = out["cc_total_j"] / out["train_net_j_pkg"]
    cols = ["cc_cpu_over_rapl", "cc_ram_share", "cc_total_over_rapl_net"]
    return out.groupby("config")[cols].mean().reset_index()


def load_hpo() -> pd.DataFrame | None:
    hpo_file = RUNS_DIR / "hpo" / "hpo.jsonl"
    if not hpo_file.exists():
        return None
    hpo = pd.DataFrame([json.loads(x) for x in hpo_file.read_text().splitlines() if x])
    hpo["config"] = hpo["family"] + "-" + hpo["size"]
    hpo["n_pruned"] = hpo["trial_states"].map(lambda s: sum(x == "PRUNED" for x in s))
    return hpo


def hpo_vs_training(summary: pd.DataFrame, hpo: pd.DataFrame) -> pd.DataFrame:
    """Hypothesis H3: the hyperparameter search costs more than the final training."""
    merged = summary[["config", "train_j_per_fit"]].merge(
        hpo[["config", "hpo_net_j_pkg", "hpo_duration_s", "n_trials", "n_pruned"]], on="config")
    merged["hpo_over_final_fit"] = merged["hpo_net_j_pkg"] / merged["train_j_per_fit"]
    return merged.sort_values("train_j_per_fit")


def calibration_fit(path: Path = RUNS_DIR / "calibration" / "battery.jsonl"
                    ) -> dict[str, float] | None:
    """P_battery = a + b * P_pkg on battery-powered calibration runs."""
    if not path.exists():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x]
    rows = [r for r in rows if r.get("battery_mean_power_w") is not None]
    if len(rows) < 3:
        return None
    x = np.array([r["pkg_w"] for r in rows])
    y = np.array([r["battery_mean_power_w"] for r in rows])
    fit = stats.linregress(x, y)
    return {"intercept_w": float(fit.intercept), "slope": float(fit.slope),
            "r2": float(fit.rvalue**2), "slope_stderr": float(fit.stderr), "n": len(rows)}


def latex_table(df: pd.DataFrame, columns: dict[str, str], path: Path, caption: str,
                label: str, fmt: dict[str, str] | None = None) -> None:
    """Minimal booktabs table (no extra dependency). `columns`: source column -> header."""
    fmt = fmt or {}
    lines = [r"\begin{table}[ht]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}", r"\toprule",
             " & ".join(columns.values()) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            v = row[col]
            if isinstance(v, float | np.floating):
                cells.append("--" if np.isnan(v) else format(v, fmt.get(col, ",.1f"))
                             .replace(",", "\\,"))
            else:
                cells.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
              rf"\label{{{label}}}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _num(v: float) -> str:
    """Round to 3 significant digits (integers kept whole) and wrap in siunitx \\num."""
    if v is None or not np.isfinite(v):
        return r"\textcolor{red}{n/a}"
    text = f"{v:.0f}" if abs(v) >= 100 else f"{float(f'{v:.3g}'):g}"
    return rf"\num{{{text}}}"


def write_numbers(path: Path, df: pd.DataFrame, summary_all: pd.DataFrame, front: pd.DataFrame,
                  knee: int | None, references: dict[str, float], campaign_dir: Path) -> None:
    """Every number cited in the report, as LaTeX macros: \\val{<key>} (see report/main.tex)."""
    vals: dict[str, str] = {}
    for _, r in summary_all.iterrows():
        c = r["config"]
        for key, col in (("mae", "test_mae_mw"), ("mape", "test_mape_pct"),
                         ("bias", "test_bias_mw"), ("trainJ", "train_j_per_fit"),
                         ("trainJci", "train_j_per_fit_ci95"), ("trainS", "train_s_per_fit"),
                         ("trainCv", "train_energy_cv"), ("dayJ", "infer_day_j_per_forecast"),
                         ("params", "n_params"), ("n", "n"), ("ccTrainJ", "cc_train_j_per_fit")):
            vals[f"{c}/{key}"] = _num(float(r[col]))
    vals["rte/mae"] = _num(references["RTE J-1 official"])
    vals["naive/mae"] = _num(references["naive D-7"])
    vals["front/list"] = ", ".join(front["config"]).replace("_", r"\_")
    vals["front/count"] = _num(len(front))
    if knee is not None:
        k = front.iloc[knee]
        vals["knee/config"] = str(k["config"])
        vals["knee/mae"] = _num(float(k["test_mae_mw"]))
        vals["knee/trainJ"] = _num(float(k["train_j_per_fit"]))
    for i in range(1, len(front)):
        a_, b_ = front.iloc[i - 1], front.iloc[i]
        step = f"step/{a_['config']}>{b_['config']}"
        vals[f"{step}/energyx"] = _num(float(b_["energy_multiple"]))
        vals[f"{step}/maegain"] = _num(float(b_["delta_mae_mw"]))
        vals[f"{step}/jpermw"] = _num(float(b_["marginal_j_per_mw"]))
    dm_path = campaign_dir / "dm_tests.csv"
    if dm_path.exists():
        for _, r in pd.read_csv(dm_path).iterrows():
            vals[f"dm/{r['from']}>{r['to']}/p"] = _num(float(r["p_value"]))
    bias = measurement_bias(df)
    vals["bias/totalOverNet/min"] = _num(float(bias["cc_total_over_rapl_net"].min()))
    vals["bias/totalOverNet/max"] = _num(float(bias["cc_total_over_rapl_net"].max()))
    vals["bias/ramShare/min"] = _num(100 * float(bias["cc_ram_share"].min()))
    vals["bias/ramShare/max"] = _num(100 * float(bias["cc_ram_share"].max()))
    vals["bias/cpuOverRapl/mean"] = _num(float(bias["cc_cpu_over_rapl"].mean()))
    hpo = load_hpo()
    if hpo is not None:
        merged = hpo_vs_training(summary_all, hpo)
        for _, r in merged.iterrows():
            vals[f"{r['config']}/hpoJ"] = _num(float(r["hpo_net_j_pkg"]))
            vals[f"{r['config']}/hpoOverFit"] = _num(float(r["hpo_over_final_fit"]))
        vals["hpo/totalKJ"] = _num(float(hpo["hpo_net_j_pkg"].sum()) / 1e3)
        vals["hpo/trials"] = _num(float(hpo["n_trials"].iloc[0]))
        vals["hpo/pruned"] = _num(float(hpo["n_pruned"].sum()))
    calib = calibration_fit()
    if calib is not None:
        for k, v in calib.items():
            vals[f"calib/{k}"] = _num(float(v))
    vals["campaign/runs"] = _num(len(df))
    vals["campaign/configs"] = _num(df["config"].nunique())
    vals["campaign/start"] = str(df["started_at"].min())[:10]
    vals["campaign/end"] = str(df["finished_at"].max())[:10]
    first = df.iloc[0]
    vals["bench/cpu"] = str(first.get("cpu_name", "")).replace("(R)", "").replace("(TM)", "")
    vals["bench/model"] = f"{first.get('machine_maker', '')} {first.get('machine_model', '')}"
    vals["bench/ram"] = _num(float(first.get("ram_gb", float("nan"))))
    vals["bench/idleW"] = _num(float(df["idle_pkg"].mean()))
    vals["bench/noiseW"] = _num(float(df["idle_pkg_noise_w"].mean()))
    lines = ["% Generated by sobria.analysis from " + campaign_dir.name + "/runs.jsonl. "
             "Do not edit: re-run the analysis."]
    lines += [rf"\expandafter\def\csname sobria@{k}\endcsname{{{v}}}"
              for k, v in sorted(vals.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(campaign_dir: Path) -> None:
    df = load_runs(campaign_dir)
    summary_all = summarize(df)
    # References are baselines, not candidates: kept out of the frontier and knee search.
    summary = summary_all[~summary_all["family"].isin(REFERENCES)].reset_index(drop=True)
    test = load_splits(("test",))["test"]
    references = {"RTE J-1 official": float(np.abs(test.tab["rte_j1"] - test.tab["y"]).mean()),
                  "naive D-7": float(np.abs(test.tab["naive_d7"] - test.tab["y"]).mean())}
    front = pareto_front(summary)
    knee = kneedle(front)
    figs = campaign_dir / "figures"
    figs.mkdir(exist_ok=True)
    summary_all.to_csv(campaign_dir / "summary.csv", index=False)
    front.to_csv(campaign_dir / "frontier.csv", index=False)
    if len(front) > 1:
        dm_along_front(front, df, campaign_dir).to_csv(campaign_dir / "dm_tests.csv", index=False)
    hpo = load_hpo()
    lifecycle(summary, hpo).to_csv(campaign_dir / "lifecycle.csv", index=False)
    measurement_bias(df).to_csv(campaign_dir / "measurement_bias.csv", index=False)
    if hpo is not None:
        hpo_vs_training(summary, hpo).to_csv(campaign_dir / "hpo_vs_training.csv", index=False)
    calib = calibration_fit()
    if calib is not None:
        (campaign_dir / "battery_calibration.json").write_text(json.dumps(calib, indent=2))
    if (CONFIGS / "carbon.yaml").exists():
        carbon(summary).to_csv(campaign_dir / "carbon.csv", index=False)
    plot_frontier(summary, front, knee, figs / "frontier_train.png", references)
    front_inf = pareto_front(summary, energy="infer_day_j_per_forecast")
    plot_frontier(summary, front_inf, kneedle(front_inf, energy="infer_day_j_per_forecast"),
                  figs / "frontier_inference.png", references, energy="infer_day_j_per_forecast",
                  xlabel="Inference energy per daily forecast (48 values), net CPU package "
                         "(J, log scale)",
                  title="Accuracy vs inference energy (mean ± 95% CI)")
    tables = campaign_dir / "tables"
    tables.mkdir(exist_ok=True)
    write_numbers(tables / "numbers.tex", df, summary_all, front, knee, references, campaign_dir)
    latex_table(summary.sort_values("train_j_per_fit"), {
        "config": "Modèle", "n_params": "Paramètres", "train_j_per_fit": "E. entraînement (J)",
        "train_s_per_fit": "Durée (s)", "infer_day_j_per_forecast": "E. prévision/jour (J)",
        "test_mae_mw": "MAE test (MW)", "test_mape_pct": "MAPE (\\%)"},
        tables / "summary.tex",
        "Précision et énergie par configuration (moyenne sur $n$ répétitions).",
        "tab:summary", fmt={"n_params": ",.0f", "infer_day_j_per_forecast": ".4f",
                            "test_mape_pct": ".2f", "train_j_per_fit": ",.2f",
                            "train_s_per_fit": ",.2f", "test_mae_mw": ",.0f"})
    log.info("summary:\n%s", summary[["config", "n", "train_j_per_fit", "train_energy_cv",
                                      "infer_day_j_per_forecast", "test_mae_mw"]].to_string())
    log.info("frontier:\n%s", front[["config", "train_j_per_fit", "test_mae_mw",
                                     "marginal_j_per_mw", "energy_multiple"]].to_string())
    if knee is not None:
        log.info("knee: %s", front.iloc[knee]["config"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign_dir", type=Path)
    main(parser.parse_args().campaign_dir)
