# Decision log

Each entry: date · decision · reason · evidence. Newest last.

| # | Date | Decision | Reason / evidence |
|---|---|---|---|
| 1 | 2026-12-22 | Task: day-ahead French national load (RTE éCO2mix, half-hourly) + ERA5 temperature | Real operational task, 15 years of clean public data, RTE's own J-1 forecast as a benchmark, 2022-23 demand-shift stress test |
| 2 | 2026-12-22 | Bench: the team's Windows 11 laptop, CPU only, no purchase | Team constraints; the only machine available. All results are reported for this bench |
| 3 | 2026-12-22 | Primary energy source: Intel RAPL read through the Windows Energy Meter Interface | Available without admin rights (checked: PKG, PP0, PP1, DRAM channels). LibreHardwareMonitor was dropped (needs admin and a kernel driver) |
| 4 | 2026-12-22 | Report the RAPL package energy as the primary metric, and the CodeCarbon total only as secondary | CodeCarbon CPU = EMI package (within 0.3%), but its RAM part is a constant ~10 W model (~75% of the total during idle) that would hide differences between light models |
| 5 | 2026-12-22 | Idle baseline measured with all observers running; mean (not median) idle power | A control phase gave a negative net energy (−14.7 J) when idle was measured without the observers |
| 6 | 2026-12-22 | Minimum measurement window of 30 s (short phases repeated *k* times) | Idle noise σ ≈ 0.17 W per 5 s window; a Ridge fit (~0.2 s, ~2 J) is below the noise floor otherwise |
| 7 | 2026-12-22 | Pin each run to the P-cores; P/E/all is a separate ablation | Hybrid CPU: Windows moves threads between core types, which have different energy per operation |
| 8 | 2026-12-22 | Local-time grid with 48 slots per day (DST: interpolate 2 slots in spring, average the repeated hour in fall) | Fixed-size outputs for every model; affects 2 days per year |
| 9 | 2026-12-22 | Tabular view gets yesterday's load for the morning slots (`load_lag1`, afternoon slots imputed from D-2 + the observed morning shift) | Smoke test: the sequence view had this information and the tabular view did not, which made the comparison unfair (Transformer 709 MW vs LightGBM 1,108 MW) |
| 10 | 2026-12-22 | Same level normalization for every family (load inputs and target relative to the past-7-day mean) | Without it, tabular models over-forecast 2023-24 by +761 MW (bias), because trees cannot extrapolate the post-2022 demand drop. With it, LightGBM goes from 1,108 to 873 MW |
| 11 | 2026-12-22 | Splits: train 2012-2021, validation 2022, test 2023-2024, holdout 2025-2026 | The test set covers the period after the sobriety plan; the holdout is kept for the lifecycle/retraining experiment |
| 12 | 2026-12-22 | Transformer sizes capped at ~5M parameters | CPU-only bench; 3.6k training days |
| 13 | 2026-12-27 | The measurement night runs on the machine that passes the 2-minute preflight (planned: Oussema's laptop); every reported number comes from that one machine | The night of 22/12 did not run. Preflight checks the RAPL/EMI counters (idle vs load > +3 W), CodeCarbon's backend, background load and speed against the reference benchmark (10.92 s) |
| 14 | 2026-12-27 | Compact profile: 10 hyperparameter trials per config, 3 repetitions, 30 s idle → one night (~8 h at reference speed) | Time left before 06/01. Cost: wider confidence intervals (Student factor 4.30 instead of 2.78). The full profile (20 trials, 5 repetitions) stays available and extends the same campaign |
| 15 | 2026-12-27 | Background load is measured before the night and heavy programs are closed | Evidence: Docker/WSL + Chrome = 44% system CPU at idle; reference benchmark 47.5 s instead of 10.9 s. After closing them and pinning 4 threads to the P-cores: 13.5 s |
| 16 | 2026-12-27 | Raw data snapshot (22/12/2026, 36 MB) tracked in git, byte-exact (`.gitattributes: -text`) | Every machine trains on identical data; a fresh download on 27/12 gave the same checksum, but the API can change |
| 17 | 2026-12-27 | Report numbers are generated (`tables/numbers.tex`, LaTeX `\val{key}`), never typed by hand | A missing value shows as a red `??key` in the PDF; traceability rule of the plan |
| 18 | 2026-12-27 | Battery source skipped automatically when the machine has no battery | Lets a desktop lab PC serve as the bench; the RAPL counters remain the primary source |
