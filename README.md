# SobrIA: energy sobriety of predictive AI models on climate/energy data

SUP'COM tutored project (INDP3, SIA option, MASC department), 2026-2027.
**Subject:** *SobrIA: Sobriété énergétique des modèles d'IA prédictifs appliqués aux données
climatiques* (the full brief is in [`Fiches_Proposition_Projets_SIA_2026_2027-23-25.pdf`](Fiches_Proposition_Projets_SIA_2026_2027-23-25.pdf)).

| | |
|---|---|
| Team | Wassim Hajji · Oussema Harrabi |
| Academic supervisors | Mohamed Ayadi, Nejib Boubaker (SUP'COM) |
| Company supervisor | Soumaya Bouchemi (AIVRA / Get Wireless) |
| Final report | **06/01/2027** |
| Defense | **18/01/2027** |

## Question
Training an AI model to forecast climate or energy itself costs energy. On one realistic forecasting
task, **how much accuracy does each extra joule buy, and from which level of complexity does the
gain stop justifying the energy cost?** The answer is turned into a practical sobriety-by-design
guide for data scientists.

## What we do (mapped to the brief, "Travail demandé" 1-6)
| # | Brief | Implementation |
|---|---|---|
| 1 | State of the art: measuring training and inference energy; sobriety by design | Report chapter (reading list in [`PLAN.md`](PLAN.md)) |
| 2 | Reference prediction task on a climate/energy dataset | **Day-ahead French national electricity load** (RTE éCO2mix, half-hourly, 2012-2026, a source named in the brief) + ERA5 temperature (Copernicus) |
| 3 | 4-5 architectures of increasing complexity | Ridge regression → decision tree / random forest → gradient boosting (LightGBM) → shallow MLP → deep network (Transformer), each at 2-3 sizes, + naive and RTE-official references |
| 4 | Rigorous measurement protocol (training energy, inference energy, accuracy) | [`docs/protocol.md`](docs/protocol.md): RAPL hardware counters + CodeCarbon + battery cross-check, idle subtraction, repetitions, shuffled order |
| 5 | Performance/footprint ratio, diminishing-returns point | Pareto frontier, knee detection, significance tests of accuracy gains |
| 6 | Practical guide | Recommendations backed by our measurements |

"IA responsable" point of the brief: all measurements run on **one documented machine** (CPU only),
and every result row carries its hardware/software fingerprint.

## Bench
Lenovo laptop, Intel Core i5-13420H (4 P-cores + 4 E-cores, 12 threads), 16 GB RAM, Windows 11, no GPU.

## Repository layout
```
src/sobria/
  data/       download.py (snapshot + SHA-256), clean.py (local-time grid), features.py, calendar.py
  models/     base.py (common interface), classical.py, neural.py, registry.py (model ladder)
  measure/    sources.py (RAPL/EMI, battery), harness.py (idle, phases, noise floor),
              affinity.py (P/E cores), fingerprint.py, keepawake.py
  run.py      measured runs and campaigns (one subprocess per run, resumable)
  hpo.py      hyperparameter search with equal budget, energy-measured
  analysis.py summary tables, Pareto front, knee, Diebold-Mariano, lifecycle, CO2
  metrics.py  MAE/RMSE/MAPE, Diebold-Mariano test
configs/      campaign definitions, carbon intensities, tuned hyperparameters
scripts/      preflight check, night launcher (run_all.ps1), sanity checks, smoke tests, battery calibration
tests/        no-leakage tests, splits, metrics, harness
docs/         protocol.md, decisions.md
notebooks/    comparative analysis (Jupyter)
report/       final report
results/      campaign outputs (runs.jsonl, summaries, figures)
```

## Reproduce (Windows, PowerShell, from the repository root)
Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12 (installed by uv), Windows 11 for the
RAPL energy counters.
```powershell
uv sync                                     # pinned environment (uv.lock)
uv run python -m sobria.data.download       # raw data snapshot, checked against data/checksums.json
uv run python -m sobria.data.clean
uv run python -m sobria.data.features
uv run pytest -q                            # tests, including leakage tests

uv run python scripts/sanity_meters.py      # check the energy sources on your machine
uv run python scripts/smoke_models.py lgbm:gb200 mlp:h64   # quick accuracy check, no energy

# Measurement campaign: charger plugged in, laptop untouched (see HANDOVER.md, docs/protocol.md)
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step preflight   # 2-minute GO / NO-GO check
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1                   # one night: HPO + campaign + analysis
```
`run_all.ps1 -Profile compact` (default, ~8 h: 10 HPO trials per config, 3 repetitions) fits in one
night; `-Profile full` (20 trials, 5 repetitions) needs about two. Step by step instructions for the
person running the bench: [`HANDOVER.md`](HANDOVER.md).
Results are written to `results/runs/<campaign>/` (`runs.jsonl`, `summary.csv`, `frontier.csv`,
`dm_tests.csv`, `lifecycle.csv`, `carbon.csv`, `figures/`).

## Status
See [`PROGRESS.md`](PROGRESS.md) (current state) and [`PLAN.md`](PLAN.md) (calendar and task split).
Design decisions and their evidence: [`docs/decisions.md`](docs/decisions.md).

## Data sources
- RTE éCO2mix national data (consolidated and final), via ODRÉ Opendatasoft API, Etalab open licence.
- ERA5 reanalysis 2 m temperature (Copernicus Climate Change Service), via the Open-Meteo archive API.
