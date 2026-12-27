# SobrIA: energy sobriety of predictive AI models on climate/energy data

SUP'COM tutored project (INDP3, SIA option, MASC department), 2026-2027.
**Subject:** *SobrIA: Sobriété énergétique des modèles d'IA prédictifs appliqués aux données
climatiques* (full brief: [`docs/Fiches_Proposition_Projets_SIA_2026_2027-23-25.pdf`](docs/Fiches_Proposition_Projets_SIA_2026_2027-23-25.pdf)).

| | |
|---|---|
| Team | Wassim Hajji · Oussema Harrabi |
| Academic supervisors | Mohamed Ayadi, Nejib Boubaker (SUP'COM) |
| Company supervisor | Soumaya Bouchemi (AIVRA / Get Wireless) |
| Final report | **06/01/2027** |
| Defense | **18/01/2027** |
| Status (27/12/2026) | Code complete and tested · measurement campaign scheduled · report in progress ([`PROGRESS.md`](PROGRESS.md)) |

## The question
AI models used for climate and energy forecasting consume energy themselves. On one realistic
forecasting task, **how much accuracy does each extra joule buy, and from which level of
complexity does the gain stop justifying the energy cost?** The answer becomes a practical
sobriety-by-design guide for data scientists.

## Approach
```mermaid
flowchart LR
    A["RTE éCO2mix load<br/>+ ERA5 temperature"] --> B["Day-ahead forecast<br/>48 half-hours"]
    B --> C["15 models<br/>5 families × 2-3 sizes"]
    C --> D["Measured runs<br/>energy + accuracy"]
    D --> E["Pareto frontier, knee,<br/>significance tests, lifecycle"]
    E --> F["Report + practical guide"]
```

| Brief ("Travail demandé") | What we do |
|---|---|
| 1. State of the art: training and inference energy, sobriety by design | Report chapter 2 (reading list in [`PLAN.md`](PLAN.md) §7) |
| 2. Reference task on a climate/energy dataset | **Day-ahead French national electricity load**, RTE éCO2mix 2012-2026 (a source named in the brief) + ERA5 temperature (Copernicus) |
| 3. 4-5 architectures of increasing complexity | Ridge → decision tree / random forest → LightGBM → MLP → Transformer, each at 2-3 sizes |
| 4. Rigorous measurement protocol | [`docs/protocol.md`](docs/protocol.md): hardware energy counters (RAPL), CodeCarbon and battery cross-checks, idle subtraction, repetitions |
| 5. Performance/footprint ratio, point of diminishing returns | Accuracy-energy Pareto frontier, knee detection, Diebold-Mariano tests, one-year lifecycle, CO2 |
| 6. Practical guide | Report chapter 7 + 2-page annex, every rule backed by a measured number |

### The forecasting task
Forecast the 48 half-hourly values of French national consumption for day D, issued on D-1 at
12:00 (the last known load is D-1 11:00-11:30), as RTE does every day.
Splits: train 2012-2021 · validation 2022 · **test 2023-2024** · holdout 2025-2026.

### The models
| Family | Sizes (increasing complexity) |
|---|---|
| Ridge regression | `basic` (standardized features) · `rich` (+ calendar one-hot and interactions) |
| Decision tree / random forest | `tree` · `rf100` (100 trees) · `rf500` (500 trees) |
| Gradient boosting (LightGBM) | `gb200` · `gb1000` · `gb3000` (boosting rounds) |
| Shallow neural network (MLP) | `h64` (1 × 64) · `h256` (2 × 256) · `h1024` (2 × 1024) |
| Deep neural network (Transformer, patch-based) | `t-small` (~43 k parameters) · `t-medium` (~665 k) · `t-large` (~4.9 M) |
| References (not trained) | naive "same day last week" · RTE's official J-1 forecast |

Every model gets the same information, the same normalization and the same hyperparameter-search
budget. Automated tests check that no feature uses data after the forecast cutoff.

### How energy is measured
- **Primary:** Intel RAPL package counters read through the Windows 11 Energy Meter Interface
  (no admin rights needed).
- **Cross-checks:** CodeCarbon (the tool suggested by the brief) and the laptop battery fuel gauge.
- **Net energy** = measured energy − idle power × duration.
- **Controls:**
  - Each run in a fresh process, with fixed threads and pinned CPU cores.
  - Shuffled run order; phases repeated to at least 30 s; repetitions with confidence intervals.
  - Background load checked before the night.
- **One machine, CPU only** (the brief's "IA responsable" rule). Every result row carries the
  machine's hardware and software fingerprint.

## Documentation
| Document | Content |
|---|---|
| [`PROGRESS.md`](PROGRESS.md) | Current status, preliminary numbers, next steps |
| [`PLAN.md`](PLAN.md) | Compliance with the brief, calendar, two-person task split, risks |
| [`HANDOVER.md`](HANDOVER.md) | Step-by-step guide to run the measurement night on a new machine |
| [`docs/protocol.md`](docs/protocol.md) | Measurement protocol, each rule with its reason |
| [`docs/decisions.md`](docs/decisions.md) | Decision log with the evidence behind each choice |
| [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) | Comparative analysis (Jupyter, as the brief suggests) |
| [`report/`](report/) | Final report (French, LaTeX) |

## Getting started (Windows 11, PowerShell, from the repository root)
Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12), Git, an Intel or AMD
processor for the energy counters.
```powershell
uv sync                                   # pinned environment (uv.lock)
uv run python -m sobria.data.download     # verifies the data snapshot shipped in data/raw (checksums)
uv run python -m sobria.data.clean        # local-time grid, 48 slots per day
uv run python -m sobria.data.features     # tabular and sequence views
uv run pytest -q                          # leakage, split, metric and harness tests (16 tests)
```

## Running the measurements
The machine must be plugged in and left untouched. Full instructions: [`HANDOVER.md`](HANDOVER.md).
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step preflight   # 2-minute GO / NO-GO check
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1                   # the whole night
```
| Profile | Hyperparameter trials | Repetitions | Duration (reference laptop) |
|---|---|---|---|
| `-Profile compact` (default) | 10 per model | 3 | ~8 h, one night |
| `-Profile full` | 20 per model | 5 | ~19 h, two nights |

Every step is resumable: if the night is interrupted, run the same command again.
Outputs go to `results/runs/<campaign>/`: `runs.jsonl` (one line per run), `summary.csv`,
`frontier.csv`, `dm_tests.csv`, `lifecycle.csv`, `carbon.csv`, `figures/`, and `tables/` (LaTeX
tables and `numbers.tex`, the values used by the report).

### Command reference
```powershell
uv run python scripts/sanity_meters.py                                  # idle + synthetic load through every energy source
uv run python scripts/smoke_models.py lgbm:gb200 transformer:t-small    # quick accuracy check, no energy
uv run python scripts/preflight.py                                      # bench compatibility check
uv run python -m sobria.hpo campaign --trials 10                        # measured hyperparameter search
uv run python -m sobria.run campaign configs/campaign_pilot.yaml        # measured campaign
uv run python -m sobria.analysis results/runs/pilot                     # tables, figures, report numbers
uv run python scripts/battery_calibration.py                            # RAPL vs whole laptop (on battery)
uv run jupyter lab notebooks/analysis.ipynb                             # comparative analysis
cd report; tectonic main.tex                                            # build the report PDF
```

## Repository layout
```
src/sobria/
  data/        download.py (snapshot + SHA-256), clean.py (local-time grid), features.py, calendar.py
  models/      base.py (common interface), classical.py, neural.py, registry.py (model ladder)
  measure/     sources.py (RAPL/EMI, battery), harness.py (idle, phases, noise floor),
               affinity.py (P/E cores), fingerprint.py, keepawake.py
  run.py       measured runs and campaigns (one subprocess per run, resumable)
  hpo.py       hyperparameter search with an equal budget, energy-measured
  analysis.py  summary tables, Pareto front, knee, Diebold-Mariano, lifecycle, CO2, report numbers
  metrics.py   MAE/RMSE/MAPE, Diebold-Mariano test
configs/       campaign profiles (pilot, compact, main, hardware), carbon intensities, tuned hyperparameters
scripts/       preflight check, night launcher (run_all.ps1), sanity checks, smoke tests, battery calibration
tests/         no-leakage tests, splits, metrics, harness
data/raw/      data snapshot of 22/12/2026 (tracked; verified by data/checksums.json)
docs/          protocol, decision log, project brief
notebooks/     comparative analysis (Jupyter)
report/        final report (French LaTeX: main.tex, chapters/, references.bib)
results/       preflight checks and campaign outputs (runs, summaries, figures, tables)
```

## Data sources
- RTE éCO2mix national data (consolidated and final), via the ODRÉ Opendatasoft API, Etalab open
  licence.
- ERA5 reanalysis 2 m temperature (Copernicus Climate Change Service), via the Open-Meteo archive
  API, population-weighted over 10 French cities.
