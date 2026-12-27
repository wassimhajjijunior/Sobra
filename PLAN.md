# SobrIA: project plan (v3, 2026-12-27)

**Team:** Wassim Hajji · Oussema Harrabi
**Deadlines:** final report **Wednesday 06/01/2027** · defense in front of the jury **Monday 18/01/2027**
**Scope rule:** we work on what the brief asks (objectives, "Travail demandé" 1-6, deliverables,
evaluation criteria). Anything beyond it is marked **[optional]** and done only if the
core is finished.

Detailed protocol: `docs/protocol.md` · design decisions: `docs/decisions.md` · status: `PROGRESS.md`.

**v3 change (27/12):** the measurement night of 22/12 did not run. The code is finished and handed
over: the measurements run on **Oussema's laptop** in **one night** (compact profile), started with one
command (`scripts/run_all.ps1`, instructions in `HANDOVER.md`). The report numbers fill in
automatically from the results (`\val{}` macros). Chapter drafts are written before the results
arrive; the dates in §3-4 replace those of v2.

---

## 1. Compliance with the brief
### Pedagogical objectives
| Objective (brief) | Where it is covered |
|---|---|
| Understand and apply the methods for measuring training and inference energy | State of the art (ch. 2) + protocol (ch. 5) + harness code |
| Compare several architectures on the same problem (performance vs footprint) | 5 families on the same task, same data and same information set (ch. 4, 6) |
| Write reusable sobriety-by-design recommendations | Guide (ch. 7 + standalone annex) |
| Critically question "bigger model = better prediction" | Frontier, knee, significance tests, critical discussion (ch. 6, 8) |

### Work required
| # | Brief | Status 27/12 | What remains |
|---|---|---|---|
| 1 | State of the art: energy measurement (training/inference), sobriety by design | Reading list (§7), chapter outline in `report/` | Draft, then finish and verify each reference (Oussema) |
| 2 | Reference task from subjects 6-9 *or an equivalent climate/energy dataset* | **Done**: RTE éCO2mix load forecasting (dataset named in the brief) + ERA5 temperature | Describe it in the report |
| 3 | 4-5 architectures of increasing complexity (regression, tree, boosting, shallow NN, deep NN) | **Done**: Ridge, decision tree/random forest, LightGBM, MLP, Transformer | n/a |
| 4 | Rigorous protocol: training energy, inference energy, accuracy | **Done**: pilot validated, preflight check and one-command night ready | Run the night, battery calibration, freeze protocol v1.0 |
| 5 | Performance/footprint ratio, point of diminishing returns | **Done** (code): frontier, knee, tests, lifecycle; report numbers generated automatically | Run the campaign, interpret the results |
| 6 | Practical guide for data scientists on climate data | Outline in `report/chapters/07_guide.tex` | Write it with the measured numbers |

### Other requirements of the brief
| Requirement | How |
|---|---|
| "IA responsable": stable environment, hardware documented, no mixing of GPU and CPU | One machine, CPU only, fingerprint on every result row |
| Suggested tools: Python, scikit-learn, PyTorch, CodeCarbon, **Jupyter for the comparative analysis** | All used. A Jupyter notebook `notebooks/analysis.ipynb` will present the comparison |
| Data sources: NOAA, Copernicus, **RTE éCO2mix**, FAOSTAT, OpenAQ | RTE éCO2mix + Copernicus ERA5 |
| Grading: protocol rigor · trade-off analysis · honest, actionable guide · critical view | Each chapter is checked against these 4 criteria before submission |

### What is beyond the brief: kept in support of a grading criterion, or optional
| Item | Decision |
|---|---|
| Battery calibration (20 min) | **Kept**: it answers "contrôle des biais de mesure" (criterion 1) |
| Hyperparameter search energy (first half of the night) | **Kept**: needed for a fair comparison anyway; it is part of the training energy |
| CO2 conversion (Tunisia / France / EU) | **Kept, short**: "empreinte" in the title; a simple conversion of measured kWh |
| Lifecycle (training + retraining + inference over 1 year) | **Kept**: computed from the measured numbers, no extra runs; it combines training and inference energy (work item 4) |
| P-core / E-core / thread ablation (second night) | **[optional]** |
| Temperature-forecast-noise scenario, data-size curves, quantization | **[optional]** |
| Interactive demo for the defense | **[optional]** |

---

## 2. Deliverables (from the brief) and owners
| Deliverable (brief) | Form | Owner | Reviewer |
|---|---|---|---|
| State-of-the-art report on sobriety by design in ML | Chapter 2 of the report | Oussema | Wassim |
| Reproducible measurement protocol (energy and performance) | Chapter 5 + `docs/protocol.md` + code | Wassim | Oussema |
| Quantified comparison of 4-5 architectures on the same task | Chapter 6 + notebook + `results/` | Wassim | Oussema |
| Practical guide to sobriety by design | Chapter 7 + 2-page annex | Oussema (Wassim supplies the numbers) | Wassim |
| Final report and defense | PDF on 06/01, slides on 18/01 | Both | Both |

Report language: **French** (assumed, as the brief is in French).

---

## 3. Calendar (27/12/2026 → 18/01/2027)
The brief's 12-week planning is compressed into the real time available. The measurement night
needs **Oussema's laptop, plugged in and untouched**; it must pass the preflight check first.

| Date | Milestone |
|---|---|
| Sun 27/12 - Tue 29/12 | Handover tools done; chapter drafts written with `\val{}` placeholders |
| Mon 28/12 - Tue 29/12 | Oussema: install, tests, **preflight GO** |
| Tue 29/12 (night) | **Measurement night** (compact profile). Backup: Wed 30/12 |
| Wed 30/12 | Battery calibration (20 min) · results pushed · **protocol frozen (`protocol-v1.0`)** |
| Thu 31/12 | Results checked, analysis run → **numbers frozen** |
| Sat 02/01 | Full report assembled (v1), every `\val{}` resolved |
| Mon 04/01 | Cross-review done, corrections in progress |
| Tue 05/01 | Final proofreading, PDF |
| **Wed 06/01** | **Report submitted** |
| Sat 09/01 | Slides v1 + spoken script (SCRIPT.md) |
| Tue 12/01 | Rehearsal 1 (timed) |
| Thu 14/01 | Rehearsal 2 + Q&A drill |
| Sat 16/01 | Rehearsal 3 (final) |
| **Mon 18/01** | **Defense** |

---

## 4. Two-person work plan

### Wassim Hajji: protocol, results and their defense
Owns: the protocol, the reading of the numbers, report chapters 5 and 6.

| Date | Tasks | Done when |
|---|---|---|
| Sun 27/12 - Tue 29/12 | Read the drafts of ch. 5 and 6; make sure you can explain every step of the protocol (`docs/protocol.md`) | Can explain the protocol without notes |
| Wed 30/12 - Thu 31/12 | Check `results/runs/main/` (48 runs, no failures, CV of energy < 10%), the analysis and the notebook; send them to Claude for review | Numbers frozen |
| Fri 01/01 - Sat 02/01 | Finish **ch. 5 Protocol** and **ch. 6 Results** from the drafts and the real numbers | Ch. 5, 6 final |
| Sat 02/01 - Mon 04/01 | Review ch. 2, 3, 4, 7; fix own chapters after Oussema's review; ch. 8 with Oussema | Comments resolved |
| Tue 05/01 | Final check: every number in the PDF comes from `numbers.tex` (no red `??` left) | Every number traceable |
| 07/01 - 09/01 | Slides: protocol, results, knee, lifecycle (beats 4-6) | Slides drafted |
| 10/01 - 17/01 | Rehearsals; answers on measurement questions (why RAPL, why idle subtraction, why CPU only, noise floor, CodeCarbon limits, background load) | Q&A bank of 15+ questions |

### Oussema Harrabi: the bench night, state of the art, guide, report assembly
Owns: running the measurements on his laptop, the literature, the task and models, the guide,
the LaTeX document. Report chapters 2, 3, 4, 7.

| Date | Tasks | Done when |
|---|---|---|
| Mon 28/12 - Tue 29/12 | Follow `HANDOVER.md` §1-3: clone, `uv sync`, tests, **preflight**; send `results/preflight/*.json` | Preflight GO |
| Tue 29/12 (night) | `HANDOVER.md` §4: close the heavy apps, charger on, `scripts\run_all.ps1`; do not use the laptop until the end | Log ends with "done" |
| Wed 30/12 | Battery calibration (20 min, charger unplugged); push the results on branch `results/compact-night` (`HANDOVER.md` §5) | PR opened |
| Wed 30/12 - Thu 31/12 | Finish **ch. 2 State of the art** from the draft; verify each entry of `report/references.bib` against its DOI | Ch. 2 final, references checked |
| Fri 01/01 | Finish **ch. 3 Task and data** and **ch. 4 Architectures** from the drafts | Ch. 3, 4 final |
| Sat 02/01 | Finish **ch. 7 Guide** with the measured numbers; assemble the full report | Report v1 PDF |
| Sun 03/01 - Mon 04/01 | Review ch. 5 and 6; fix own chapters after Wassim's review; introduction, conclusion; ch. 8 with Wassim | Comments resolved |
| Tue 05/01 | Final layout, spelling, page numbers, table of contents | Final PDF |
| Wed 06/01 | **Submit the report** | Submitted |
| 07/01 - 09/01 | Slides: context, question, state of the art, task, guide, conclusion (beats 1-3, 7-8); SCRIPT.md | Slides drafted |
| 10/01 - 17/01 | Rehearsals; answers on literature/task/guide questions (why this dataset, why these models, why not a GPU, how the guide is "honest") | Q&A bank of 15+ questions |

### Shared rules
- 15-min sync every day at a fixed time until 06/01, then every 2 days.
- Each chapter is reviewed by the other person, so both can defend every part in front of the jury.
- Every number in the report comes from `results/` (no number typed by hand without a source file).
- Git: one branch per task, merged into `main` by the other person after review.

---

## 5. Report outline (French, ~40-50 pages + annexes)
| # | Chapter | Owner | Pages |
|---|---|---|---|
| | Résumé / Abstract | Both | 1 |
| 1 | Introduction: context, problem, objectives, contributions | Both | 3 |
| 2 | État de l'art: energy measurement, tools, sobriety by design, "bigger ≠ better" | Oussema | 10-12 |
| 3 | Tâche de référence et données | Oussema | 5 |
| 4 | Architectures comparées | Oussema | 5 |
| 5 | Protocole de mesure | Wassim | 6-8 |
| 6 | Résultats et analyse du compromis performance/empreinte | Wassim | 8-10 |
| 7 | Guide pratique de sobriété par design | Oussema (+ Wassim's numbers) | 4-5 |
| 8 | Discussion critique et limites | Both | 3 |
| 9 | Conclusion et perspectives | Both | 1-2 |
| A | Annexes: hardware fingerprint, reproduction instructions, guide (2 pages), full tables | Both | n/a |

Each chapter is checked against the 4 grading criteria of the brief.

## 6. Defense outline (8 beats, roughly 15-20 min + questions)
1. The paradox: AI "for the climate" that consumes energy (Oussema)
2. The question: how much does an extra point of accuracy cost? (Oussema)
3. Task and data, RTE benchmark (Oussema)
4. Protocol: why the numbers can be trusted (Wassim)
5. Results: the accuracy-energy frontier (Wassim)
6. The knee and the lifecycle: where extra energy stops paying (Wassim)
7. The guide (Oussema)
8. Limits and critical view, conclusion (both)

## 7. State-of-the-art reading list (check each reference before citing it)
**Measurement and Green AI:** Strubell et al. 2019 (ACL) · Schwartz et al. 2020 *Green AI* (CACM) ·
Henderson et al. 2020 (JMLR) · Lacoste et al. 2019 · Lannelongue et al. 2021 *Green Algorithms* ·
Patterson et al. 2022 (IEEE Computer) · Luccioni et al. 2023 *BLOOM* (JMLR) · Luccioni, Jernite &
Strubell 2024 *Power Hungry Processing* (FAccT) · Wu et al. 2022 *Sustainable AI* (MLSys) · Bouza et
al. 2023 · **Jay et al. 2023, software power meters vs wattmeters (CCGrid)** · Khan et al. 2018 *RAPL in
Action* · Verdecchia et al. 2023 *Systematic review of Green AI*.
**Norms:** AFNOR Spec 2314 (2024), *IA frugale* · Green Software Foundation SCI, ISO/IEC 21031:2024.
**"Bigger ≠ better":** Zeng et al. 2023 (AAAI) · Grinsztajn et al. 2022 (NeurIPS) · Makridakis et
al. M5 (IJF 2022) · Hong & Fan 2016 (IJF) · Rolnick et al. 2022 (ACM CSUR).
**Tools:** CodeCarbon, Carbontracker, eco2AI, Scaphandre, Zeus, PowerJoular.

## 8. Risks
| Risk | Mitigation |
|---|---|
| The measurement night fails or is interrupted | Every step is resumable: re-run the same command the next night. Buffer: night of 30/12 |
| Oussema's laptop is not compatible (no RAPL counters, not Windows 11, AMD without EMI) | The 2-minute preflight says so before any night is spent; fallback: Wassim's laptop (preflight GO on 27/12) or a university lab PC |
| Background programs inflate the energy (Docker/WSL, browsers) | Preflight measures the background load; the launcher prints the closing checklist |
| Not enough time for everything | Optional items are cut first; the core (brief 1-6) has priority |
| Results disagree with our hypotheses (e.g. the deep model wins) | That is a valid result: the analysis question is whether its gain justifies its energy |
| One teammate unavailable over the holidays | Daily sync; each chapter has a reviewer who knows it |
| Reference errors in the state of the art | Each reference is checked against the original (DOI) before citing |
