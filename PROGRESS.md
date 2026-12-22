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

## Next
1. Pilot campaign (`configs/campaign_pilot.yaml`) → check every column of `runs.jsonl`.
2. Battery calibration run (needs the charger unplugged: the user's action).
3. HPO campaign (overnight), then main campaign (overnight, 5 repetitions).
4. Analysis: frontier, knee, Diebold-Mariano tests, lifecycle, carbon, temperature-noise
   scenario, P/E-core ablation, data-size curves.
5. State-of-the-art report, guide, final report, slides.
