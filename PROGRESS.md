# Progress

## How to run (Windows, from the project root)
```powershell
uv sync                                          # environment (pinned in uv.lock)
uv run python -m sobria.data.download            # raw snapshot + checksum verification
uv run python -m sobria.data.clean               # local-time 48-slot grid
uv run python -m sobria.data.features            # tabular.parquet + sequences.npz
uv run pytest -q                                 # leakage, split, metric and harness tests
uv run python scripts/sanity_meters.py           # idle + synthetic load through every energy source
uv run python scripts/smoke_models.py lgbm:gb200 transformer:t-small   # accuracy only, no energy
uv run python -m sobria.run campaign configs/campaign_pilot.yaml        # measured runs
uv run python -m sobria.analysis results/runs/pilot                     # tables + figures
uv run python -m sobria.hpo campaign --trials 20                        # measured hyperparameter search
```

Deadlines: final report **06/01/2027**, defense **18/01/2027**. Calendar and task split: `PLAN.md`.

## Status (2026-12-22)
| Area | State |
|---|---|
| Data: download, checksums, cleaning, DST, features, splits | Done and tested |
| Measurement: RAPL/EMI, CodeCarbon, battery, idle baseline, noise floor, core pinning, fingerprint | Done; sanity-checked on the bench |
| Models: naive, RTE, Ridge (2 sizes), tree/RF (3), LightGBM (3), MLP (3), Transformer (3) | Implemented; smoke-tested |
| Runner (subprocess per run, shuffled order, resume) + HPO + analysis | Implemented |
| Protocol document | `docs/protocol.md` v0.9 |
| Main campaign | Not started: needs a free night with the laptop untouched |

## Smoke-test accuracy (test 2023-2024, seed 0, before HPO; not final results)
| Model | Test MAE (MW) | MAPE |
|---|---|---|
| Naive D-7 | 3,339 | 6.27% |
| RTE J-1 (official, real weather forecasts) | 1,341 | 2.71% |
| Ridge basic / rich | 1,713 / 1,444 | 3.49% / 2.90% |
| Decision tree | 1,620 | 3.11% |
| LightGBM 200 / 1000 rounds | 915 / 873 | 1.77% / 1.69% |
| MLP h64 | 951 | 1.87% |
| Transformer small (before level-feature fixes on the tabular side) | 709 | 1.39% |

Our models use observed temperature (perfect forecast), so beating RTE is **not** a fair claim
yet. See the analysis TODO below.

## Pilot results (1 run each, 2026-12-22, only to validate the chain)
| Config | Net CPU energy per training fit | Per daily forecast (48 values) | Test MAE |
|---|---|---|---|
| naive-d7 | ~0 J | 0.2 mJ | 3,339 MW |
| ridge-basic | 1.95 J (68 fits in the 10 s window) | 25 mJ | 1,713 MW |
| lgbm-gb200 | 51 J (8 fits) | 59 mJ | 915 MW |
Hyperparameter-search test: 4 Ridge-rich trials = 2,344 J, already 46x one LightGBM fit (early hint for H3).
Pruning works (MLP: 1 trial out of 8 pruned).

## Measurement nights (team's action: laptop plugged in and left untouched)
| Night | Command | Duration (estimate) | Output |
|---|---|---|---|
| 1 | `powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -Night 1` | 6-10 h | `results/runs/hpo/`, `configs/best_params.yaml` |
| 2 | `... -Night 2` | 8-10 h | `results/runs/main/` (75 runs) + analysis + data preparation |
| 3 | `... -Night 3` | 4-6 h | `results/runs/hardware/` (54 runs: P/E/all cores × 1/4/8 threads) |
| Day, 15 min | `uv run python scripts/battery_calibration.py` with the charger **unplugged**, battery ≥ 60% | ~20 min | `results/runs/calibration/` |
Every step is resumable: if it is interrupted, re-run the same command.

## Next (see PLAN.md §3-4 for dates and owners)
1. Night 1 (22/12) → check → battery calibration + protocol freeze + Night 2 (23/12).
2. Analysis + `notebooks/analysis.ipynb` (24/12): frontier, knee, Diebold-Mariano, lifecycle, CO2.
3. Report chapters (24/12 → 02/01), review, submission 06/01.
4. [optional] Night 3 hardware ablation, temperature-noise scenario, data-size curves.
