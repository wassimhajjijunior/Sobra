# SobrIA: project plan (v1, decisions locked 2026-12-22)

> **Status and the detailed protocol:** see `PROGRESS.md` and `docs/protocol.md`. The protocol there
> supersedes §3 below wherever they differ (e.g. LibreHardwareMonitor was replaced by direct RAPL/EMI).

> Subject: *Sobriété énergétique des modèles d'IA prédictifs appliqués aux données climatiques*.
> SUP'COM INDP3-SIA, tutors M. Ayadi / N. Boubaker, company supervisor S. Bouchemi (AIVRA / Get Wireless).
> 12 weeks part-time, team of 2.

## 0. Goal in one sentence
Measure how much accuracy each extra joule buys on a real climate/energy forecasting task, find the point where
extra model complexity stops paying for itself, and turn that into a guide other data scientists can use.

### How we are graded, and how this plan answers each criterion
| Grading criterion (from the brief) | What we do about it |
|---|---|
| Rigorous measurement protocol (repeatability, bias control) | 3 energy sources (RAPL via Windows EMI, CodeCarbon, battery discharge), idle-power subtraction, n=5 repetitions, randomized run order, cooldowns, frozen and versioned hardware/software fingerprint |
| Solid performance/footprint analysis | Pareto frontier over ~15 configurations rather than 5 points, a statistical test on accuracy gains (Diebold-Mariano), quantitative knee detection, a lifecycle energy model |
| Actionable, honest guide | Each recommendation is backed by a number we measured; limits are stated explicitly; a one-page decision tree |
| Critical thinking on "bigger model = better" | Hypotheses written **before** the campaign; a test of whether the deep model's gain is even statistically significant; the full development cost counted (hyperparameter search included) |

## 1. What will set this project apart (beyond the minimum in the brief)
1. **Cross-checked meters, at no cost.** Software estimators have known biases (Jay et al., 2023). We compare
   three sources on the same runs: Intel RAPL hardware counters read directly through the Windows Energy
   Meter Interface (no admin rights needed, checked on our laptop), CodeCarbon, and the battery's discharge
   rate (whole-laptop power measured by the battery's own hardware). No wall meter needed.
   LibreHardwareMonitor was dropped: it needs admin rights and a kernel driver, and RAPL is already available
   through Windows.
2. **Pareto frontier, not a ranking.** Each architecture is measured at 2-3 sizes. Diminishing returns then
   show up as a curve with a knee, not as an opinion.
3. **Total development cost.** Hyperparameter search, training, periodic retraining and inference are measured
   separately. Hyperparameter search is often the largest cost and almost nobody reports it.
4. **Lifecycle model:** `E_total = E_HPO + N_retrain × E_train + N_pred × E_infer`, used to show which term
   dominates for each architecture and how the answer changes with deployment choices.
5. **Statistical honesty.** If the deep model's gain is not significant (Diebold-Mariano test), it buys nothing.
6. **Industry benchmark.** RTE publishes its own day-ahead forecast (J-1) in éCO2mix, so we can compare our
   models with the grid operator's forecast.
7. **Location matters.** The same kWh is converted to CO2e with the Tunisian grid intensity (gas-heavy) and with
   the French one (from éCO2mix itself). That turns a ~10× difference into a recommendation in the guide.

## 2. Decisions (locked 2026-12-22)
| | Decision | Why |
|---|---|---|
| D1 | **Option A: day-ahead French electricity load (éCO2mix) + ERA5 temperature** | Real operational task, long clean history, RTE's own J-1 forecast as a benchmark, and a built-in demand shift in 2022-23 |
| D2 | **M5 = small Transformer (PatchTST-style); LSTM only as a fallback if it does not converge** | It embodies the "bigger model" temptation, which makes the critique stronger |
| D3 | **Windows 11 bare metal, CPU only, no purchase** (Lenovo 83A1, i5-13420H with 4 P-cores + 4 E-cores and 12 threads, 15.7 GB RAM) | The only machine available; the three free meters in §3 make up for the lack of a wall meter |
| — | No GPU scenario. The project is done independently, without reusing other teams' work. | Constraints given by the team |

Consequence of D3: every number in the report is valid **for this machine**, and the report says so. The
method, not the absolute kWh values, is what transfers to other setups.

### D1: Reference task (options that were considered)
| Option | Pros | Cons |
|---|---|---|
| **A. Day-ahead French national electricity load forecast (RTE éCO2mix, half-hourly, 2012→) + ERA5 temperature (Copernicus, via CDS or Open-Meteo)**, recommended | Clean, long, public; real operational task; temperature is a strong driver, so the problem is non-trivial; RTE's J-1 forecast gives a ready benchmark; the 2022-23 demand drop driven by France's energy *sobriété* plan is a built-in distribution-shift test | Must verify the API/download format (week 1) |
| B. Temperature forecasting (NOAA / ERA5 station series) | Purely climatic | Persistence and climatology baselines are very strong, so the comparison is less interesting; weaker narrative |
| C. Air quality (OpenAQ PM2.5) | Societal angle | Noisy, many gaps, much time lost on cleaning |

**Task spec (if A):** at day D-1 noon, predict the 48 half-hourly loads of day D. Inputs: past 7 days of load,
calendar (sin/cos hour/day/year, French public holidays, DST), population-weighted temperature over ~8 French
cities, heating and cooling degree-days. All models get **the same inputs**, for fairness.
Split by time: train 2012-2020 · validation 2021 · test 2022-2023 (includes the shift).
Stated limitation: observed temperature is used as a "perfect forecast", and this applies equally to every model.

### D2: Model ladder (5 families + 2 references, each at 2-3 sizes)
| # | Family | Sizes swept | Library |
|---|---|---|---|
| R0 | Seasonal naive (same half-hour, D-7): costs zero energy | n/a | numpy |
| R1 | RTE J-1 official forecast (accuracy only; its energy cost is unknown and stated as such) | n/a | n/a |
| M1 | Ridge regression on engineered features | 1 (+ 2 feature-set variants) | scikit-learn |
| M2 | Decision tree → Random Forest | tree depth 10 / RF 100 / RF 500 | scikit-learn |
| M3 | Gradient boosting | 200 / 1000 / 3000 trees | LightGBM |
| M4 | Shallow MLP (1-2 hidden layers) | 64 / 256 / 1024 units | PyTorch (CPU) |
| M5 | Small Transformer (PatchTST-style) | ~50k / 500k / 5M params | PyTorch (CPU) |

Data-size reality check: one sample per forecast day means about 3,300 training days (2012-2020). Tabular
models see this as about 158k rows (one row per half-hour). A 5M-parameter model on 3.3k sequences is
deliberately oversized: it is the "bigger model" point the critique needs, and it stays trainable on a CPU.

M5 choice (recommendation first):
- **Small Transformer (PatchTST-style).** This is the "bigger model" temptation in its 2026 form, so it makes
  the critique stronger.
- LSTM: simpler and more stable, but a less convincing straw man.
- Both, if time allows (week 9 stretch).

### D3: Measurement machine
Windows 11 bare metal, CPU only (see the decision table above). The brief's "IA responsable" warning applies:
everything runs on this one machine, and each result row carries its hardware fingerprint.
[optional] An Ubuntu live USB (free) for a one-off check of Linux RAPL via CodeCarbon on the same hardware.

## 3. Measurement protocol v1 (deliverable 2 draft)
**Fixed environment.** One machine. Windows power mode fixed to "Best performance" on both mains and battery,
Lenovo vendor mode fixed (e.g. Vantage "Performance"; noted in the fingerprint), Windows Update paused,
antivirus scans scheduled outside run windows, Wi-Fi off during runs, background apps closed, screen
brightness fixed. Fixed `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `torch.set_num_threads`, pinned library
versions (uv lockfile), fixed seeds.

**Hybrid CPU (P-cores and E-cores).** Windows' scheduler moves threads between P-cores and E-cores, which
changes energy for the same work. We pin the process to a fixed set of cores, the P-cores by default, and run
an ablation (P only / E only / all) as an extra finding for the guide.

**Three energy sources, all free:**
| Source | What it measures | When |
|---|---|---|
| CodeCarbon 3.x (Windows Energy Meter Interface; falls back to a CPU-load estimate) | CPU (+ an estimate for RAM) | Every run |
| LibreHardwareMonitor (open source, admin rights; reads RAPL MSRs, polled about 1 s) | CPU package power | Every run |
| Battery discharge rate (WMI `root\wmi\BatteryStatus.DischargeRate`, in mW) | Whole laptop, at the battery | Calibration and short runs, on battery between 90% and 40% |
CodeCarbon's backend must be checked in week 1: if it silently falls back to estimation, the report says so
and LibreHardwareMonitor becomes the primary CPU source.
A fingerprint is logged automatically: CPU, RAM, OS build, BIOS version, power mode, core affinity, library versions, git commit hash.

**Per run:**
1. Cooldown until CPU temperature returns to baseline (or a fixed 120 s), then 60 s of idle measurement → `P_idle`.
2. Measure the phase: `E_gross`. Report `E_net = E_gross − P_idle × duration` (both values kept).
3. Phases measured separately: data preparation (once) · hyperparameter search (fixed budget, e.g. 30 Optuna
   trials per family) · final training · batch inference on the test set · single-day inference (48 predictions,
   the real deployment use case).
4. Logged: energy (CodeCarbon + LibreHardwareMonitor, plus battery for runs in the calibration subset),
   duration, mean power, peak RAM, CPU frequency and temperature, mains/battery state, number of parameters,
   model size on disk, MAE / RMSE / MAPE.

**Repeatability.** n = 5 repetitions per config (more if the coefficient of variation is above 5%). Order is
randomized and interleaved across architectures, so thermal drift is not confounded with model choice.
Reported as mean ± 95% CI.

**Calibrating the meters (week 4).** Run a known synthetic load (fixed-duration matrix multiplication at 1, 4 and
12 threads) on battery with all three sources, and fit how CPU package power relates to whole-system battery
power. That gives a factor to convert "CPU energy" into "laptop energy", with its uncertainty.
Main campaign runs on mains power (long runs would drain the battery); battery spot checks are repeated on a
sample of real model runs.

**Carbon conversion.** kWh × grid intensity, with a sensitivity analysis: Tunisia (STEG mix, source to cite,
e.g. Ember/IEA), France (hourly éCO2mix intensity), EU average.

## 4. Analysis plan (written before the campaign, to avoid p-hacking)
Hypotheses:
- **H1:** gradient boosting lies at or near the knee of the frontier.
- **H2:** the deep model's accuracy gain over the knee is not statistically significant, or is small compared
  with its energy multiple.
- **H3:** hyperparameter search costs more than final training for every family.
- **H4:** the location of the grid shifts CO2e more than the choice of architecture does.

Analyses:
- Pareto frontier: test MAE vs net training energy (log scale), and vs inference energy per 1,000 predictions.
- Marginal cost of accuracy between successive frontier points: Wh per MW of MAE gained. The knee is found with
  Kneedle, and its exact definition is given in the report.
- Diebold-Mariano tests between successive models.
- Data-size curves: 1 / 3 / 6 / 9 years of history (data sobriety).
- Lifecycle scenarios: retraining daily, weekly or monthly over 1 year; which term dominates?
- Robustness: error on the 2022-23 shift period, model by model.
- Hardware lever: the same model on P-cores, on E-cores, and with 1 / 4 / 8 threads.
- Stretch (week 9), sobriety techniques applied to M4/M5: early stopping, float32 vs float64, shorter input
  window, int8 dynamic quantization or ONNX for inference. Each technique gets its saving in % with the CI.

## 5. Deliverables
| Brief deliverable | Our artifact | Due |
|---|---|---|
| State-of-the-art report | `report/` chapter 1-2 (+ standalone PDF) | W3 draft, W11 final |
| Reproducible protocol | `docs/protocol.md` + harness code + calibration results | W4 v1, W6 frozen (git tag `protocol-v1.0`) |
| Quantified comparison of 4-5 architectures | `results/runs.parquet` + analysis notebook + figures | W10 |
| Practical sobriety guide | `docs/guide.pdf`: decision tree + 10-12 rules, each with its evidence | W11 |
| Final report + defense | LaTeX report (French) + slides + rehearsal script | W12 |
| [optional] Live demo | Small interactive "SobrIA Explorer" page: pick a model and see its accuracy, kWh, CO2e and its point on the frontier | W12 |

## 6. Repository and engineering standards
```
sobria/
  pyproject.toml, uv.lock     # pinned environment
  configs/                    # one YAML per experiment / model size
  src/sobria/
    data/      download.py (with SHA256 checksum), clean.py, features.py, splits.py
    models/    common fit/predict interface, one file per family
    measure/   harness.py (idle baseline, trackers, LibreHardwareMonitor + battery loggers), fingerprint.py
    run.py     campaign runner: randomized order, appends to results/runs.parquet
  tests/       no-leakage tests on features and splits, harness smoke test
  notebooks/   analysis only (no logic that the results depend on)
  docs/        protocol.md, guide.md, decisions.md (decision log)
  report/      LaTeX
```
Private GitHub repo, feature branches + pull requests reviewed by the other teammate, ruff + pytest in
pre-commit. Raw data is snapshotted with checksums so the work stays reproducible even if RTE changes its API.

## 7. Twelve-week schedule and team split
**Member A, "Predict":** data, features, models, hyperparameter search, accuracy statistics.
**Member B, "Measure":** machine setup, energy harness, meter calibration, campaign runner, energy and carbon
analysis.
**Both:** state of the art (A: forecasting and "bigger ≠ better" literature; B: measurement methods and tools),
guide, report, slides. Each reviews the other's pull requests, so both can defend everything in Q&A.

| Week | Member A | Member B | Milestone / tutor checkpoint |
|---|---|---|---|
| 1 | Download éCO2mix + ERA5, first data exploration | Repo, environment, check CodeCarbon's backend on Windows, LibreHardwareMonitor, battery WMI logger | Present D1-D3 · **tutor meeting 1** |
| 2 | State of the art (forecasting), features | State of the art (measurement), first sanity checks of the tools | |
| 3 | Splits, R0/R1 scored, M1 Ridge | Harness v0 (CodeCarbon + LibreHardwareMonitor) | **Thin slice:** Ridge trained, energy measured, one row in results · state-of-the-art draft |
| 4 | M2 RF, M3 LightGBM | Idle baseline, battery calibration, P-core/E-core pinning | Protocol v1 written |
| 5 | M4 MLP, hyperparameter search budget | Campaign runner (randomization, cooldown, fingerprint) | |
| 6 | M5 deep model | Small-scale dry run of the full campaign | Protocol frozen (`protocol-v1.0`) · **tutor meeting 2** |
| 7-8 | Monitor the campaign, check accuracy | Run the full campaign (overnight runs) | All 5 families × sizes × 5 repetitions done |
| 9 | Data-size curves, sobriety techniques | Lifecycle scenarios, P-core/E-core and thread-count ablation | |
| 10 | Diebold-Mariano tests, robustness on the shift period | Pareto, knee, carbon sensitivity | **Tutor meeting 3** (results) |
| 11 | Guide + report | Guide + report | Guide v1 |
| 12 | Slides, demo [optional] | Slides, Q&A bank | 3 rehearsals · defense |

## 8. Risks
| Risk | Mitigation |
|---|---|
| CodeCarbon falls back to estimation on Windows | Detected in week 1; LibreHardwareMonitor (RAPL) becomes primary and the battery is used as the reference for the whole laptop; stated in the report |
| LibreHardwareMonitor blocked (driver / antivirus / no admin) | CodeCarbon + battery only, with wider uncertainty stated |
| Thread migration between P-cores and E-cores | Core affinity pinned; documented ablation |
| Laptop throttles under heat | Cooldowns, logging of CPU frequency and temperature, randomized order, overnight runs on mains, laptop on a hard surface |
| Largest Transformer too slow on CPU | Cap at ~5M parameters, early stopping, and a fixed epoch budget stated in the protocol |
| Laptop used for other work during the campaign | Campaign runs at night only, with a "do-not-touch" checklist |
| RTE / ERA5 access changes | Raw-data snapshot + checksums in week 1 |
| "LightGBM wins, so the result is boring" | That is the expected scientific result. The value is in quantifying it and explaining why |
| Uneven workload between teammates | Weekly 30-min sync, PROGRESS.md, cross-reviewed pull requests |

## 9. Core reading list (each reference to be checked before it is cited)
**Measurement and Green AI**
- Strubell et al., 2019, *Energy and Policy Considerations for Deep Learning in NLP* (ACL)
- Schwartz et al., 2020, *Green AI* (CACM)
- Henderson et al., 2020, *Towards the Systematic Reporting of the Energy and Carbon Footprints of ML* (JMLR)
- Lacoste et al., 2019, *Quantifying the Carbon Emissions of ML*
- Lannelongue et al., 2021, *Green Algorithms* (Advanced Science)
- Patterson et al., 2022, *The Carbon Footprint of ML Training Will Plateau, Then Shrink* (IEEE Computer)
- Luccioni et al., 2023, *Estimating the Carbon Footprint of BLOOM* (JMLR)
- Luccioni, Jernite & Strubell, 2024, *Power Hungry Processing* (FAccT): inference
- Wu et al., 2022, *Sustainable AI* (MLSys)
- Bouza et al., 2023, *How to estimate carbon footprint when training deep learning models?*
- Jay et al., 2023, *An experimental comparison of software-based power meters* (CCGrid): **key for our protocol**
- Khan et al., 2018, *RAPL in Action* (ACM TOMPECS)
- Verdecchia et al., 2023, *A systematic review of Green AI*

**Norms**
- AFNOR Spec 2314 (2024): general framework for frugal AI
- Green Software Foundation SCI, ISO/IEC 21031:2024

**"Bigger ≠ better"**
- Zeng et al., 2023, *Are Transformers Effective for Time Series Forecasting?* (AAAI)
- Grinsztajn et al., 2022, *Why do tree-based models still outperform deep learning on tabular data?* (NeurIPS)
- Makridakis et al., M5 competition results (IJF 2022)
- Hong & Fan, 2016, *Probabilistic electric load forecasting: a tutorial review* (IJF)
- Rolnick et al., 2022, *Tackling Climate Change with ML* (ACM CSUR)

**Tools:** CodeCarbon, Scaphandre, Carbontracker, eco2AI, Zeus, PowerJoular. These are compared in the state
of the art. We use CodeCarbon + LibreHardwareMonitor because they run on Windows on CPU, and the report
explains why we chose them.

## 10. Defense storyline (draft, 8 beats)
1. The paradox: "green" AI that consumes energy.
2. The question: how much does an extra point of accuracy cost?
3. The task and data (and the RTE benchmark).
4. The protocol: why you can trust our numbers (meter calibration).
5. The frontier: results.
6. The knee and the lifecycle: where the extra joules stop paying off.
7. The guide: decision tree.
8. Limits and critical view: what we did not measure (embodied hardware emissions, the network) and why that matters.
