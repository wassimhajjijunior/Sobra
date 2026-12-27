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
uv run python scripts/preflight.py                                      # bench GO / NO-GO (2 min)
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1            # the whole measurement night
uv run jupyter lab notebooks/analysis.ipynb                             # comparative analysis (brief)
cd report; tectonic main.tex                                            # build the report PDF
```

Deadlines: final report **06/01/2027**, defense **18/01/2027**. Calendar and task split: `PLAN.md`.

## Status (2026-12-27)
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
| Protocol document | `docs/protocol.md` v0.9, to be frozen (`protocol-v1.0`) before the measurement night |
| Handover to the bench machine: `scripts/preflight.py` (GO/NO-GO), `scripts/run_all.ps1` (one command, compact or full profile), `HANDOVER.md`, raw data snapshot tracked in git | Done; preflight GO on Wassim's laptop (27/12) |
| Report numbers filled automatically: `tables/numbers.tex` + `\val{key}` in LaTeX | Done; tested on pilot (55 values, compiles) |
| HPO + main campaign | **Not run yet.** Night 1 never ran on 22/12. Bench moves to Oussema's laptop (preflight first) |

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
These timings fed the compact profile: 10 trials per config + 3 repetitions ≈ **8 h** at reference speed (the preflight estimated 9.9 h on 27/12, with some background load left).

## Measurement night (bench: Oussema's laptop, plugged in and left untouched)
Follow `HANDOVER.md`. Summary:
| Step | Command | Duration | Output |
|---|---|---|---|
| Compatibility | `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step preflight` | 2 min | `results/preflight/<machine>.json`, GO / NO-GO + night estimate |
| Night (compact) | `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1` | ~8 h at reference speed (the preflight prints the estimate for the machine) | `results/runs/hpo/`, `configs/best_params.yaml`, `results/runs/main/` (48 runs), analysis, `tables/numbers.tex`, executed notebook |
| Battery calibration [kept, 20 min] | `uv run python scripts/battery_calibration.py`, charger **unplugged**, battery ≥ 60% | ~20 min | `results/runs/calibration/` |
| [optional] Hardware ablation | `... run_all.ps1 -Step hardware` | 4-6 h | `results/runs/hardware/` |
Every step is resumable: if it is interrupted, re-run the same command.

Finding of 27/12: with Docker Desktop/WSL and Chrome open, the system sat at 44% CPU at idle and the
benchmark ran 4x slower (47.5 s vs 10.9 s). The preflight now measures background load and the
launcher prints a checklist (quit Docker, `wsl --shutdown`, close browsers, pause Windows Update).

## Git branches
`main` contains `docs/readme-plan` and `feat/analysis-notebook` (PR #2). `feat/handover`: preflight,
one-command launcher, compact profile, auto-filled report numbers, `HANDOVER.md`, tracked data snapshot.

## Next (see PLAN.md §3-4 for dates and owners)
1. **Oussema, 28-29/12:** clone, `uv sync`, tests, then `run_all.ps1 -Step preflight`; send the
   result (`results/preflight/*.json`) to Wassim.
2. **Oussema, night of 29/12 (backup 30/12):** the compact night, then the battery calibration
   (20 min); push the results on branch `results/compact-night` (see `HANDOVER.md`).
3. **31/12:** analysis checked, numbers frozen; the report fills in by itself through `\val{}`.
4. **Report drafts** (Claude, 27-29/12) → review and completion by both, submission **06/01/2027**.
5. Slides + `SCRIPT.md` (8 beats, measured numbers only), rehearsals, defense **18/01/2027**.
6. [optional] Hardware ablation night, temperature-noise scenario, data-size curves.
