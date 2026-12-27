# Handover: running the SobrIA measurements on a new machine

**For:** Oussema Harrabi, or whoever runs the measurement night.
**Your time:** about 45 min of setup, one night where the machine runs alone, and 30 min the next morning.

The machine that runs the night **becomes the bench of the report**: every energy number in the
report comes from it, and its hardware is recorded automatically. The code is finished and tested.
Your job is to run it on a quiet machine and send back the results.

## Overview
| When | What | Time | Section |
|---|---|---|---|
| Day 1 | Install, prepare the data, run the tests | ~20 min | [1](#1-install-once-15-min), [2](#2-prepare-the-data-and-run-the-tests-5-min) |
| Day 1 | Compatibility check: GO or NO-GO | ~3 min | [3](#3-compatibility-check-3-min) |
| Night | Close everything, start one command, leave the machine alone | ~8-10 h | [4](#4-the-night-8-10-h) |
| Next morning | Battery calibration, then publish the results | ~30 min | [5](#5-next-morning-battery-calibration-then-publish-the-results) |

## Requirements
- **Windows 11** on an **Intel or AMD** processor. It must be a real machine: no virtual machine,
  no Colab or cloud. The check in step 3 tells you whether your machine qualifies.
- At least 8 GB RAM, 3 GB free disk and 4 logical CPUs.
- For a laptop, the charger stays plugged in for the whole night.
- Access to the GitHub repository. If it is private, accept Wassim's invitation first.

## 1. Install (once, ~15 min)
Open **PowerShell** (not as administrator) and run:
```powershell
# uv: the Python package manager used by the project (it installs Python 3.12 by itself)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# close and reopen PowerShell, then:
git clone https://github.com/wassimhajjijunior/Sobra.git
cd Sobra
uv sync
```
- If `git` is missing, install [Git for Windows](https://git-scm.com/download/win), then reopen PowerShell.
- If `scripts\run_all.ps1` does not exist after the clone, the handover branch is not merged yet.
  Run `git checkout feat/handover`.

## 2. Prepare the data and run the tests (~5 min)
The data snapshot is already in the repository (`data/raw/`); nothing is downloaded.
```powershell
uv run python -m sobria.data.download     # verifies the snapshot against data/checksums.json
uv run python -m sobria.data.clean
uv run python -m sobria.data.features
uv run pytest -q                          # expected: "16 passed"
```

## 3. Compatibility check (~3 min)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step preflight
```
Read the last lines of the newest `results\runs\night_compact_*.log`:

| Result | Meaning | What to do |
|---|---|---|
| **`==> GO`** | Your machine qualifies. The line `Benchmark ... estimated night: compact X h` gives the duration | Send `results\preflight\<machine>.json` to Wassim |
| **`==> NO-GO`** | The reason is printed (for example: not Windows 11, energy counters not readable) | Send the log to Wassim. **Do not start the night** |
| **`WARN` lines** | Something to fix before the night: usually programs to close (Docker, Chrome, Teams...) or low free RAM | Fix them and run the check again, until no warning is left |

## 4. The night (~8-10 h)
Before starting:
1. Plug in the charger. Put the laptop on a hard surface, not on a bed or a sofa.
2. Quit Docker Desktop, then run `wsl --shutdown`.
3. Close Chrome/Edge, Teams, Discord, Notion and Steam, and pause OneDrive syncing.
4. In Windows Settings → Windows Update, choose *Pause updates* (1 week).

Then run:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```
After the 30 s countdown, turn Wi-Fi off and **do not touch the machine until morning**. The
screen may turn off, but the machine will not go to sleep: the code prevents it.

**What runs, in order:**
1. The compatibility check.
2. The hyperparameter search (10 trials per model).
3. The main campaign: 16 configurations × 3 repetitions = 48 measured runs.
4. The energy of data preparation.
5. The analysis and the notebook.

The log is `results\runs\night_compact_<date>.log`.

**If it stopped** (power cut, crash, you had to use the machine): run the same command again.
Finished work is skipped and it continues where it stopped.

## 5. Next morning: battery calibration, then publish the results
The last lines of the log should say `=== notebook finished with exit code 0`.

**Battery calibration (~20 min, laptops only).** It compares the processor's energy counter with
the energy of the whole laptop.
1. Charge to at least 60%.
2. **Unplug the charger** and keep the screen brightness fixed.
3. Run the command below and do not touch the laptop while it runs:
```powershell
uv run python scripts/battery_calibration.py
```
It refuses to start on the charger or below 60%. Its output is `results/runs/calibration/battery.jsonl`.
Then re-run the analysis so the calibration numbers reach the report:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step analysis
```

**Publish the results:**
```powershell
git checkout -b results/compact-night
git add results configs\best_params.yaml notebooks\analysis.ipynb
git commit -m "Measurement campaign results (compact night)"
git push -u origin results/compact-night
```
Then open a pull request on GitHub and tell Wassim. If something failed, send the log file instead.
If Git asks who you are, run these two commands once, then commit again:
```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## Troubleshooting
| Problem | Fix |
|---|---|
| `uv` is not recognized | Close and reopen PowerShell after installing uv |
| "running scripts is disabled on this system" | Always start the launcher with `powershell -ExecutionPolicy Bypass -File ...` as shown above |
| `checksum mismatch` in step 2 | Do not run `--force`. Send the message to Wassim: the data files were changed |
| Tests fail | Send the output of `uv run pytest -q` to Wassim before going further |
| The night stopped halfway | Run the same command again: it resumes |
| A step in the log ends with a non-zero exit code | Send the log file to Wassim |

## What each output is
| File | Content |
|---|---|
| `results/preflight/<machine>.json` | Your machine's description and the compatibility check |
| `results/runs/hpo/hpo.jsonl` | Hyperparameter search: best settings and the energy it cost |
| `configs/best_params.yaml` | Best settings per model (used by the main campaign) |
| `results/runs/main/runs.jsonl` | One line per measured run: energy, time, accuracy, machine state |
| `results/runs/main/*.csv`, `figures/`, `tables/` | Analysis outputs used in the report |
| `results/runs/calibration/battery.jsonl` | Battery calibration measurements |
| `notebooks/analysis.ipynb` | The comparative analysis, executed on your results |
| `results/runs/night_compact_<date>.log` | The full log of the night |
