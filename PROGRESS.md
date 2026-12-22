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
uv run jupyter lab notebooks/analysis.ipynb                             # comparative analysis (brief)
cd report; tectonic main.tex                                            # build the report PDF
```

Deadlines: final report **06/01/2027**, defense **18/01/2027**. Calendar and task split: `PLAN.md`.

## Status (2026-12-22, evening)
| Area | State |
|---|---|
| Data: download, checksums, cleaning, DST, features, splits | Done and tested |
| Measurement: RAPL/EMI, CodeCarbon, battery, idle baseline, noise floor, core pinning, fingerprint | Done; sanity-checked on the bench |
| Models: naive, RTE, Ridge (2 sizes), tree/RF (3), LightGBM (3), MLP (3), Transformer (3) | Implemented; smoke-tested |
| Runner (subprocess per run, shuffled order, resume) + HPO + analysis | Implemented; pilot campaign and HPO tested end to end |
| Pre-flight: every one of the 15 model sizes fits without error | Done (22/12) |
| Analysis outputs: training and inference frontiers, knee, Diebold-Mariano, lifecycle, CO2, CodeCarbon-vs-RAPL bias, HPO vs training, battery calibration fit, LaTeX table | Done; tested on pilot data |
| `notebooks/analysis.ipynb` (Jupyter comparison, as the brief suggests) | Done; executes without errors on pilot data; will switch to `main` automatically |
| Report skeleton `report/` (French LaTeX, 9 chapters + annexes, owners, outlines, `references.bib` to verify) | Done; compiles with tectonic |
| Results tracked in git (`results/runs/*`, predictions excluded) | Done; pilot results committed |
| Protocol document | `docs/protocol.md` v0.9, to be frozen (`protocol-v1.0`) before Night 2 |
| HPO night / main campaign | Not started: Night 1 to launch on 22/12 |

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
Measurement bias (pilot): CodeCarbon CPU part = RAPL (ratio 1.0000), but its total is 1.4-2.0x the net
RAPL energy because of its constant RAM model (20-38% of its total).

## Pre-flight fits (22/12, 4 threads, accuracy only, not energy results)
| Config | Fit time | Test MAE |
|---|---|---|
| forest-rf100 | 93 s | 1,040 MW |
| forest-rf500 | 391 s (4.2x rf100) | 1,036 MW (only 4 MW better) |
| lgbm-gb3000 | 94 s | 869 MW |
| mlp-h256 (3 epochs only) | 20 s | 870 MW |
| Per-epoch time: transformer t-medium 1.7 s, t-large 10.7 s, mlp h1024 11.6 s | | |
Night 1 (20 trials for each of the 14 trained configs) is estimated at **9-10 h**: start it early in the evening.

## Measurement nights (team's action: laptop plugged in and left untouched)
| Night | Command | Duration (estimate) | Output |
|---|---|---|---|
| 1 | `powershell -ExecutionPolicy Bypass -File scripts\overnight.ps1 -Night 1` | 9-10 h | `results/runs/hpo/`, `configs/best_params.yaml` |
| 2 | `... -Night 2` | 8-10 h | `results/runs/main/` (75 runs) + analysis + data preparation |
| 3 | `... -Night 3` | 4-6 h | `results/runs/hardware/` (54 runs: P/E/all cores × 1/4/8 threads) |
| Day, 15 min | `uv run python scripts/battery_calibration.py` with the charger **unplugged**, battery ≥ 60% | ~20 min | `results/runs/calibration/` |
Every step is resumable: if it is interrupted, re-run the same command.

## Git branches
`main` ← `docs/readme-plan` (README, plan v2) ← `feat/analysis-notebook` (notebook, analysis outputs,
report skeleton, pilot results). Merge in that order via pull requests.

## Next (see PLAN.md §3-4 for dates and owners)
1. **Wassim, 22/12 evening:** launch Night 1 (laptop plugged in, untouched until morning).
2. **Wassim, 23/12:** check `results/runs/night1.log` + `configs/best_params.yaml`; battery calibration;
   tag `protocol-v1.0`; launch Night 2.
3. **Oussema, from 22/12:** clone, `uv sync`, run tests; open `report/` and start chapter 2 (state of the
   art) from the outline; verify each entry of `report/references.bib`.
4. **24/12:** results checked, notebook run on `main`, numbers frozen and pushed.
5. Report chapters (24/12 → 02/01), cross-review, submission **06/01/2027**.
6. [optional] Night 3 hardware ablation, temperature-noise scenario, data-size curves.
