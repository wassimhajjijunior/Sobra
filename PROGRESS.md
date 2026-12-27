# Progress

**Last updated:** 27/12/2026 · **Report due:** 06/01/2027 · **Defense:** 18/01/2027
Calendar and task split: [`PLAN.md`](PLAN.md) · commands: [`README.md`](README.md)

## Summary
The code is complete and tested: data pipeline, 15 models, measurement system, hyperparameter
search, analysis and notebook. A pilot campaign validated the whole chain. **The main measurement
campaign has not run yet**: it is handed over to Oussema's laptop and planned for the night of 29/12.
The report numbers fill in automatically from its results. The report chapters are outlined and
being drafted.

## Status
| Area | State | Evidence |
|---|---|---|
| Data: download, checksums, cleaning, daylight saving, features, splits | ✅ Done | No-leakage and split tests pass |
| Models: 2 references + 15 configurations (Ridge, tree/forest, LightGBM, MLP, Transformer) | ✅ Done | Every size fits without error (22/12) |
| Measurement: RAPL/EMI, CodeCarbon, battery, idle baseline, noise floor, core pinning, fingerprint | ✅ Done | `scripts/sanity_meters.py` on the development laptop |
| Runner (fresh process per run, shuffled order, resumable), measured hyperparameter search | ✅ Done | Pilot campaign and HPO tested end to end |
| Analysis: frontiers, knee, Diebold-Mariano, lifecycle, CO2, CodeCarbon bias, calibration, LaTeX tables | ✅ Done | Runs on pilot data |
| Report numbers generated automatically (`tables/numbers.tex`, `\val{key}` in LaTeX) | ✅ Done | 55 values from the pilot, PDF compiles |
| Notebook `notebooks/analysis.ipynb` | ✅ Done | Executes on pilot data; reads `main` once it exists |
| Handover: preflight check, one-command night, `HANDOVER.md`, data snapshot in git | ✅ Done | Preflight **GO** on the development laptop (27/12) |
| Protocol `docs/protocol.md` | 🟡 v0.10 | Frozen as `protocol-v1.0` before the night |
| Report `report/` (French LaTeX, 9 chapters + annexes) | 🟡 Outlines | Chapter drafts in progress |
| **Main measurement campaign** (HPO + 48 runs + calibration) | ⏳ Not run | Planned 29/12 on Oussema's laptop, after preflight |
| Results analysis, guide with measured numbers | ⏳ Waiting for the campaign | n/a |
| Slides and spoken script | ⏳ From 07/01 | n/a |

## Next steps
| # | Task | Owner | Date |
|---|---|---|---|
| 1 | Clone, install, tests, **preflight**; send `results/preflight/<machine>.json` ([`HANDOVER.md`](HANDOVER.md) §1-3) | Oussema | 28-29/12 |
| 2 | **Measurement night**, compact profile ([`HANDOVER.md`](HANDOVER.md) §4) | Oussema | Night of 29/12 (backup 30/12) |
| 3 | Battery calibration (20 min), push results on branch `results/compact-night` (§5) | Oussema | 30/12 |
| 4 | Draft the report chapters with `\val{}` placeholders | Claude | 27-29/12 |
| 5 | Check results, freeze numbers and protocol (`protocol-v1.0`) | Wassim | 31/12 |
| 6 | Finish chapters, cross-review, verify references | Both | 30/12-05/01 |
| 7 | **Submit the report** | Both | **06/01** |
| 8 | Slides + `SCRIPT.md` (8 beats, measured numbers only), 3 rehearsals | Both | 07-17/01 |
| 9 | [optional] Hardware ablation night, temperature-noise scenario, data-size curves | Both | If time allows |

## Preliminary evidence (not report results)
These numbers validated the code and the protocol. The report uses only the main campaign.

### Accuracy smoke test (test set 2023-2024, seed 0, before hyperparameter search)
| Model | Test MAE (MW) | MAPE |
|---|---|---|
| Naive D-7 | 3,339 | 6.27% |
| RTE J-1 (official forecast) | 1,341 | 2.71% |
| Ridge basic / rich | 1,713 / 1,444 | 3.49% / 2.90% |
| Decision tree | 1,620 | 3.11% |
| LightGBM 200 / 1000 rounds | 915 / 873 | 1.77% / 1.69% |
| MLP h64 | 951 | 1.87% |
| Transformer t-small (measured before decision 10, to be re-measured) | 709 | 1.39% |

Our models use the observed temperature of day D (a perfect weather forecast), while RTE uses
real weather forecasts. Beating RTE is therefore **not** a fair claim: the report uses RTE as an
operational reference, not as a competitor ([`docs/protocol.md`](docs/protocol.md) §8).

### Pilot campaign (22/12, one run per configuration)
| Configuration | Net CPU energy per training fit | Per daily forecast (48 values) | Test MAE |
|---|---|---|---|
| naive-d7 | ~0 J | 0.2 mJ | 3,339 MW |
| ridge-basic | 1.95 J (68 fits in the 10 s pilot window) | 25 mJ | 1,713 MW |
| lgbm-gb200 | 51 J (8 fits) | 59 mJ | 915 MW |

- **Hyperparameter search can cost more than training:** 4 Ridge-rich trials used 2,344 J, 46×
  one LightGBM fit. Pruning works (MLP: 1 trial out of 8 pruned).
- **CodeCarbon bias:** its CPU part equals RAPL (ratio 1.0000), but its total is 1.4-2.0× the net
  RAPL energy because of its constant RAM model (20-38% of its total).

### Fit times (22/12, 4 threads, accuracy only)
| Configuration | Fit time | Test MAE |
|---|---|---|
| forest-rf100 | 93 s | 1,040 MW |
| forest-rf500 | 391 s (4.2× rf100) | 1,036 MW (only 4 MW better) |
| lgbm-gb3000 | 94 s | 869 MW |
| mlp-h256 (3 epochs only) | 20 s | 870 MW |

Time per epoch: Transformer t-medium 1.7 s, t-large 10.7 s; MLP h1024 11.6 s. These timings set
the compact profile: 10 trials per model and 3 repetitions ≈ 8 h at reference speed.

### Bench compatibility check (27/12, development laptop)
**GO:**
- RAPL package power: 4.2 W at idle, 38.7 W under load.
- CodeCarbon reads the same counter (`windows_emi`).
- Reference benchmark: 13.5 s against 10.9 s for the reference, which gives an estimated night of 9.9 h.

**Finding:** with Docker Desktop/WSL and Chrome open, the system used 44% CPU at idle and the
benchmark ran 4× slower (47.5 s). The preflight now measures background load, and the launcher
prints a checklist of programs to close (decision 15 in [`docs/decisions.md`](docs/decisions.md)).

## Branches
- `main`: README and plan (`docs/readme-plan`), analysis and notebook (`feat/analysis-notebook`, PR #2).
- `feat/handover`: preflight, one-command night, compact profile, auto-filled report numbers,
  `HANDOVER.md`, data snapshot. To be merged before Oussema clones.
- `results/compact-night` (to come): results of the measurement night.
