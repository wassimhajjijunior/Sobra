# SobrIA: measurement protocol (v0.10, 2026-12-27, to be frozen as `protocol-v1.0` before the main campaign)

The goal is to make every energy number in the report **reproducible, comparable between
architectures, and honest about its uncertainty**. Each rule below is there because of a
measured effect or a known pitfall; the reason is given next to it.

## 1. Bench (single machine, documented automatically)
The table below describes the development laptop (preflight GO on 27/12). The measurement night runs
on the machine that passes `scripts/preflight.py`; this table is then replaced by that machine's
values from `results/preflight/<machine>.json` and the fingerprint of the result rows.

| Item | Value |
|---|---|
| Machine | Lenovo 83A1 laptop, BIOS MCCN24WW |
| CPU | Intel Core i5-13420H (hybrid: 4 P-cores with 2 threads each = logical 0-7; 4 E-cores = logical 8-11) |
| RAM | 15.7 GB |
| GPU | none used (CPU-only study) |
| OS | Windows 11 Pro, build 10.0.26300 |
| Software | Python 3.12, versions pinned in `uv.lock`; versions of numpy, pandas, scikit-learn, LightGBM, torch (CPU), CodeCarbon and Optuna written into every result row |

Each result row also carries a **dynamic fingerprint**: mains or battery, battery %, Windows power
scheme and overlay, git commit and dirty flag, process affinity, thread environment variables,
number of running processes (`src/sobria/measure/fingerprint.py`).

> "IA responsable" rule from the brief: no result in the report compares runs from different
> machines, and every reported value is valid *for this bench*. What transfers to other setups is
> the method and the ratios between models, not the absolute joules.

## 2. Energy sources
| Source | What it measures | Access | Role |
|---|---|---|---|
| **RAPL via the Windows Energy Meter Interface (EMI)** | CPU package (`pkg`), cores (`cores`), integrated GPU (`igpu`), DRAM (`dram`: reads 0 on this laptop, not exposed) | Hardware counters, read without admin rights (`IOCTL_EMI_GET_MEASUREMENT`), sampled every 0.5 s | **Primary** |
| **CodeCarbon 3.3.3** (`OfflineEmissionsTracker`, machine mode) | CPU via the same EMI channel (checked: `CPU:windows_emi`), plus a **RAM estimate** | Library | Comparison with the de-facto standard tool |
| **Battery fuel gauge** (`root\wmi BatteryStatus.DischargeRate`, mW) | Whole laptop (CPU + RAM + screen + SSD + fans + power losses) | WMI, sampled every 1 s | Independent whole-system cross-check (calibration runs on battery). Skipped automatically on a machine without a battery |

Findings from the pilot measurements (22/12/2026), to be developed in the report:
1. CodeCarbon's CPU energy equals the EMI package counter to within 0.3% (499.1 J vs 500.3 J on a 20 s
   matmul load). CodeCarbon therefore measures the CPU here; it does not estimate it.
2. CodeCarbon's **RAM energy is a constant model**, about 10 W on this machine. During a 20 s idle
   period it makes up about 75% of CodeCarbon's total. For light models, comparing CodeCarbon
   *totals* measures this constant rather than the model. We therefore report RAPL package energy
   as the primary metric, and the CodeCarbon total only as a secondary metric, with this caveat.

## 3. Isolation and controls
| Control | Why |
|---|---|
| Each run in a **fresh Python process** | No warm caches, memory or thread pools carried from the previous model |
| `OMP/MKL/OPENBLAS_NUM_THREADS` and `torch.set_num_threads` fixed (default 4) | Thread count is a first-order energy factor |
| **Process pinned to P-cores** (default) | Windows moves threads between P-cores and E-cores, which have different energy per instruction; pinning removes that variance. The P / E / all ablation is a separate experiment |
| Run order **shuffled** (fixed seed 2026), all repetitions interleaved | Prevents thermal drift or background activity from lining up with one architecture |
| **Cooldown** before each inference phase: wait until the 10 s mean package power is ≤ 1.15 × idle (at most 180 s) | Residual heat and frequency boost from the previous phase |
| Power: mains, Windows scheme recorded; Windows Update paused, Wi-Fi off, no user activity (overnight runs) | Background noise |
| **Background load checked before the night** (`scripts/preflight.py`): system CPU ≤ 15% at idle, no Docker/WSL, browsers or sync clients; closing checklist printed by `scripts/run_all.ps1` | On 27/12, Docker/WSL + Chrome kept the CPU at 44% at idle and made a reference benchmark 4x slower (47.5 s vs 10.9 s) |
| Seeds: model seed = repetition index; data split fixed | Separates model variance from measurement variance |

## 4. One measured run
```
fresh process → pin cores → load prepared data (not measured; data preparation is measured once separately)
  → idle baseline: 10 s settle + 60 s idle (30 s in the compact profile), measured WITH all observers running
  → TRAIN   phase: fit(train, val); repeated until ≥ 30 s if a single fit is shorter
  → cooldown → INFER_TEST phase: predict the 731 test days (35,088 values), repeated to ≥ 30 s
  → cooldown → INFER_DAY  phase: predict one day (48 values, the real deployment use), repeated to ≥ 30 s
  → accuracy on validation and test, test predictions saved (for the Diebold-Mariano tests)
```
**Net energy.** `E_net = E_gross − P_idle × duration` per channel, where `P_idle` is the *mean* idle
power (energy integrates background spikes too). Both gross and net are stored.

**Idle measured with the observers running.** The samplers (EMI thread, CodeCarbon, the battery
PowerShell loop) cost energy themselves. Measuring idle with them active cancels their overhead in
`E_net`. Pilot: without this, a "sleep" control phase came out at −14.7 J net, which is impossible.

**Minimum measurement window (30 s).** Idle noise measured on 5 s windows: σ ≈ 0.17 W on
`pkg`, so the 2σ noise floor over 15 s is ≈ 5 J, while a Ridge fit takes ~0.2 s (~2 J). Phases
shorter than the window are repeated *k* times and the per-call energy is `E / k`. This is
standard micro-benchmarking practice; *k* is stored in the results (`train_calls`, ...).
Control check: a 15 s `sleep` gives +2.35 J net, inside the ±5 J noise floor.

## 5. Repetitions and statistics
* n = 3 repetitions per configuration in the compact profile (seeds 0-2, one night), n = 5 in the
  full profile (seeds 0-4; it adds seeds 3-4 to the same campaign). Mean ± 95% Student CI are
  reported; with n = 3 the Student factor is 4.30 (2.78 for n = 5), so the intervals are wider and
  the report says so. If the coefficient of variation of `E_net` is above 10%, the configuration is
  re-run.
* Accuracy: MAE (primary), RMSE, MAPE and bias on the **2023-2024 test set** (731 days). The
  validation year (2022) is used only for early stopping and hyperparameter search.
* Accuracy differences between models: Diebold-Mariano test on daily mean absolute errors,
  Newey-West variance (lag 7), Harvey-Leybourne-Newbold correction (`src/sobria/metrics.py`).

## 6. Phases and the lifecycle model
Measured separately: data preparation (once) · hyperparameter search (Optuna TPE, the same
budget for every family×size: 10 trials in the compact profile, 20 in the full one) · final training · test-set inference · single-day inference.
Lifecycle energy over a horizon *H*:
`E_total = E_data + E_HPO + N_retrain(H) × E_train + N_forecasts(H) × E_infer_day`.

## 7. Carbon conversion
`CO2e = E × grid intensity`, as a sensitivity analysis: Tunisia (bench location; intensity from a cited
source), France (hourly éCO2mix intensity, available in our dataset), EU average. CodeCarbon's own
CO2 figure (country TUN) is stored but not used for conclusions.

## 8. Data and task (fixed for all models)
* RTE éCO2mix national load 2012-01 → 2026-10 (half-hourly) + ERA5 2 m temperature, population-weighted
  over 10 French cities. Snapshot verified by SHA-256 (`data/checksums.json`).
* Local-time grid with 48 slots per day: on the DST spring day 2 slots are interpolated, on the fall day the
  repeated hour is averaged.
* Forecast issued on D-1 at 12:00 for the 48 slots of D. Last known load: D-1 11:00-11:30.
  **Temperature of day D = observed ERA5** (perfect-forecast assumption, the same for every
  model; it favors our models over RTE's operational J-1 forecast, so RTE is an operational
  reference, not a competitor. A realistic temperature-error scenario is [optional]).
* Same information for every family. The tabular view (one row per half-hour) and the sequence
  view (7 days of history per sample) are built from the same matrices. Automated tests check
  that no feature uses data after the cutoff (`tests/test_features.py`).
* Same normalization for every family: load inputs and target relative to the past-7-day
  level. Without it, tree models over-forecast the post-2022 demand drop by +761 MW.
* Splits: train 2012-2021 · validation 2022 · test 2023-2024 · holdout 2025-2026 (untouched until
  the lifecycle experiment).
