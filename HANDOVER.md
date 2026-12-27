# Handover: running the SobrIA measurements on a new machine

For: Oussema Harrabi (or whoever runs the measurement night). Time needed from you: about 45 min of
setup, then one night where the machine runs alone.

The machine that runs the night **becomes the bench of the report**: every energy number in the
report will come from it. Its hardware is recorded automatically.

## Requirements
- **Windows 11** on an **Intel or AMD** processor, a real machine (not a virtual machine, not Colab).
  The check in step 3 tells you if your machine qualifies.
- At least 8 GB RAM, 3 GB free disk, 4 logical CPUs.
- The charger (laptop) plugged in for the whole night.

## 1. Install (once, ~15 min)
Open **PowerShell** (not as administrator) and run:
```powershell
# uv: the Python package manager used by the project (installs Python 3.12 by itself)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# close and reopen PowerShell, then:
git clone https://github.com/wassimhajjijunior/Sobra.git
cd Sobra
uv sync
```
If `git` is missing: install Git for Windows (https://git-scm.com/download/win), then reopen PowerShell.

## 2. Prepare the data and run the tests (~5 min)
```powershell
uv run python -m sobria.data.download     # checks the data snapshot shipped in the repo (no download)
uv run python -m sobria.data.clean
uv run python -m sobria.data.features
uv run pytest -q                          # expected: "16 passed"
```

## 3. Compatibility check (~3 min)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step preflight
```
Read the last lines of `results\runs\night_compact_*.log`:
- **`==> GO`**: your machine qualifies. The line `Benchmark ... estimated night: compact X h` says
  how long the night will take. Send this file to Wassim: `results\preflight\<machine>.json`.
- **`==> NO-GO`**: the reason is printed (e.g. not Windows 11, counters not readable). Send the log
  to Wassim; do not start the night.
- **Warnings** (`WARN`): things to fix *before* the night, typically programs to close (Docker,
  Chrome, Teams...) or low free RAM. Fix them and run the check again: you want no warning.

## 4. The night (~8-10 h)
Before starting:
1. Charger plugged in. Laptop on a hard surface (not a bed or a sofa).
2. Quit Docker Desktop, then run `wsl --shutdown`. Close Chrome/Edge, Teams, Discord, Notion, Steam.
   Pause OneDrive syncing.
3. Windows Settings → Windows Update → *Pause updates* (1 week).
4. Run:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```
5. After the 30 s countdown, turn Wi-Fi off and **do not touch the machine until morning**. The
   screen may turn off; the machine will not sleep (prevented automatically).

What runs, in order: check → hyperparameter search (10 trials per model) → main campaign (15 models
× 3 repetitions) → energy of data preparation → analysis + notebook. The log is in
`results\runs\night_compact_<date>.log`.

**If it stopped** (power cut, crash, you had to use the machine): run the same command again. Work
already finished is skipped and it continues where it stopped.

## 5. In the morning: battery calibration, then publish the results
The last lines of the log should say `=== notebook finished with exit code 0`.

**Battery calibration (~20 min, laptops only).** It compares the processor counter with the energy
of the whole laptop. Charge to at least 60%, **unplug the charger**, keep the screen brightness fixed,
do not touch the laptop while it runs:
```powershell
uv run python scripts/battery_calibration.py
```
It refuses to start on the charger or below 60%. Output: `results/runs/calibration/battery.jsonl`.
Then re-run the analysis so the calibration numbers reach the report:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Step analysis
```

**Publish:**
```powershell
git checkout -b results/compact-night
git add results configs\best_params.yaml notebooks\analysis.ipynb
git commit -m "Measurement campaign results (compact night)"
git push -u origin results/compact-night
```
Then open a pull request on GitHub and tell Wassim. If something failed, send the log file instead.

## What each output is
| File | Content |
|---|---|
| `results/preflight/<machine>.json` | Your machine's description and the compatibility check |
| `results/runs/hpo/hpo.jsonl` | Hyperparameter search: best settings and the energy it cost |
| `configs/best_params.yaml` | Best settings per model (used by the main campaign) |
| `results/runs/main/runs.jsonl` | One line per measured run: energy, time, accuracy, machine state |
| `results/runs/main/*.csv`, `figures/`, `tables/` | Analysis outputs used in the report |
| `notebooks/analysis.ipynb` | The comparative analysis, executed on your results |
