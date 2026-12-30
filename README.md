# SmartWater: Essential-First Water Allocation

Final project for Introduction to Reinforcement Learning (Dr. Teddy Lazebnik).
Netanel Siso, Yarin Azulay, Niv Sofir, Tomer Berkovich.

**Version control (Git):** the project is on GitHub, at <https://github.com/Yarin-code/Reinforcement-Learning-Smart-Water>.

## Final solution in one paragraph

A synthetic 30-day reservoir serves two towns and two farms. Essential household water always comes first, and the
agent controls only the discretionary release (15 actions).

Four studies lead to the final solution:
- **Study 1:** tabular Q-Learning and SARSA were tuned on validation seeds and tested once against six rule-based
  baselines. They did not significantly beat the strongest baseline in any scenario.
- **Study 2:** better-tuned tabular agents came closest in drought, but not significantly against the two
  strongest rules.
- **Study 3:** linear semi-gradient SARSA with tile coding.
- **Study 4:** the same method with corrected training, after asking why Study 3's agent still lost outside drought.

**The final solution is SARSA with tile coding.** Study 3's agent was tested once under a pre-registered protocol
(Gate B) on 1,000 fresh test episodes per scenario:
- **Drought (statistically significant):** it beat matched tabular SARSA, with D = +0.300, 95 % CI [+0.251, +0.349]
  and crossed bootstrap [+0.137, +0.461]. It also beat each of the six baselines (Bonferroni), with less avoidable
  essential shortfall but lower crop health.
- **Normal, heatwave and urban_demand_spike:** the strongest baseline is still better, and the comparison with
  tabular SARSA is mixed.

Study 4 then trained one agent for each scenario, with a step size that decreases linearly toward zero, 256,000 training
episodes and finer tiles. On 2,000 further fresh episodes per scenario it beat all six rules on average in all four scenarios
(24 comparisons, Bonferroni). The gain over the best rule was +0.234 in normal, +1.207 in drought, +0.627 in heatwave and
+0.574 in urban_demand_spike. Controls show why Study 3's agent had lost: it trained only on normal months, and its step
size never decreased. The finer tiles contributed little.

These are specialists, one per scenario, and the scenario is known in advance. The gain is an average in simulation, not a win
in every month. No single agent that is best under all conditions is claimed.

## Contents

| Folder | What it holds |
|---|---|
| `1_report/` | The written report, `SmartWater_Report.pdf` (Arial 12, 1.5 line spacing, one-inch margins; 15 pages and a page of references). `source/` holds the scripts that build it and its figures from the saved results. |
| `2_presentation/` | The presentation in Hebrew, `SmartWater_Presentation.pptx` and `.pdf`: 13 slides for a 10-minute talk. The PDF shows the slides without the videos and animations. The four small files in `demo/` open the simulator at prepared moments (day 23, the heatwave, more water, your own decision); they need `4_demo/`, so keep the folder structure when you extract the package. |
| `3_code/` | Source code, configuration, tests, and the saved models and results that the report is based on. |
| `4_demo/` | `SmartWater_Simulator.html`, an interactive simulator in Hebrew. Open it in Chrome or Edge; it needs no installation or internet connection. `source/` holds its engine, its data and the test of the engine. |

## Where each part of the report comes from

| Report | Study | Documentation | Saved results |
|---|---|---|---|
| §2–3: problem formulation, simulator, calibration, rules, evaluation | — | `docs/MDP.md`, `docs/CALIBRATION.md` | `configs/` |
| §4.2, §5.1: tabular Q-Learning and SARSA | Study 1 | this README | `outputs/phase4c/`, `outputs/phase5/`, `outputs/phase6/` |
| §4.5, §5.1: tuned tables on fresh months | Study 2 | `docs/STUDY2_PROTOCOL.md`, `docs/STUDY2_RESULTS.md` | `outputs/study2/` |
| §4.3, §4.5: tile coding and its validation screening (Gate A) | Study 3 | `docs/STUDY3_PROTOCOL.md`, `docs/STUDY3_GATE_A_REPORT.md`, `docs/STUDY3_EXTENSION_*.md` | `outputs/study3/validation/`, `outputs/study3/diagnostics/`, `outputs/study3_extension/` |
| §5.2: confirmatory test (Gate B) | Study 3 | `docs/STUDY3_GATE_B_PREREGISTRATION.md`, `docs/STUDY3_GATE_B_REPORT.md` | `outputs/study3/gate_b/`, `outputs/study3/models/final/` |
| §4.4, §5.3–5.5: why the agent lost, corrected training, the final agent | Study 4 | `docs/STUDY4_PROTOCOL.md`, `docs/STUDY4_RESULTS.md` | `outputs/study4/` |
| §5.5, Figures 2b and 5: behaviour of the frozen agents on development months | Study 4 | `1_report/source/policy_behaviour.py` | `1_report/source/data/behaviour.json` |

The report also briefly mentions Double DQN experiments (§4.1). They were explored on validation seeds and did not show
a sufficiently consistent improvement. Their code and results are kept in a separate research archive and are **not**
part of this package.

## Code (`3_code/`)

**Language and dependencies.** Python 3 with NumPy and Matplotlib. All RL algorithms (Q-Learning, SARSA, and SARSA
with tile coding) are written from scratch, without RL libraries.

```
pip install -r requirements.txt
```

**Package `smartwater/`:**

| Module | What it implements |
|---|---|
| `environment.py`, `actions.py`, `rewards.py`, `water_balance.py` | the 30-day reservoir MDP, the 15 actions with weighted water-filling, the reward, and the invariant checks |
| `state_encoding.py` | the 2,592-state tabular encoding |
| `agents.py` | tabular Q-Learning and SARSA |
| `baselines.py` | the six rule-based baselines |
| `train.py`, `evaluate.py`, `tune.py`, `refine.py`, `final_experiments.py` | Study 1: training, evaluation, validation tuning, and the frozen models with the final evaluation |
| `metrics.py`, `visualize.py`, `replay_export.py` | statistics, report figures, and the export of an earlier replay of Study 1 (not included; `4_demo/` replaces it) |
| `study2_train.py`, `study2.py`, `oracle.py` | Study 2: training the variants, the selection table and confirmatory test, and the perfect-foresight reference |
| `tile_coding.py`, `tile_sarsa.py` | Study 3: tile coder (3 groups × 8 tilings, 24 active features out of 35,112) and linear semi-gradient SARSA |
| `study3_train.py`, `study3.py`, `study3_gate_b.py`, `study3_report.py` | Study 3: training stages, validation screening, the Gate B freeze, single-use test and analysis, and figures |
| `study3_ext.py` | Study 3 Extension: a longer-training and step-size check on validation only (not adopted) |
| `study4.py` | Study 4: configurable tile groups, decreasing step size, training per scenario, controls, freeze, single-use test, analysis and figures |
| `cli.py`, `config.py` | seed guards and configuration loading |

**Configuration.**
- `configs/default.json`: the model parameters.
- `configs/scenarios.json`: the four scenarios.
- `configs/study2.json`, `configs/study3.json`, `configs/study3_extension.json` and `configs/study4.json`: identical to
  `default.json` except for their seed ranges and a study block.

**Documentation.**
- `docs/MDP.md`: the formal MDP.
- `docs/CALIBRATION.md`: the farm-demand calibration.
- The study protocols and reports listed above. Every protocol was fixed before its experiment was run.
- `docs/README.md`: maps the code's "SPEC §" references to report sections.

**Saved results (`outputs/`).**
- `phase4c/`, `phase5/`, `phase6/`: Study 1. The models, the final evaluation (`phase5/eval/episodes.csv`), and the
  statistics and figures.
- `study2/`: Study 2.
- `study3/gate_b/`: the confirmatory result (`confirmatory_result.json`), comparisons, figures, freeze records, and
  the 148,000 test episodes (`test/episodes.csv.gz`).
- `study3/models/final/`: the 30 frozen Gate B models (`.npz` weights with `.json` metadata). Their SHA-256 values are
  in `study3/gate_b/frozen_models.json`.
- `study3/validation/`: the Gate A screening results.
- `study3_extension/`: the Extension's validation results.
- `study4/`: the result (`result.json`), tables, figures, freeze records, the test months (`test/episodes.csv.gz`) and the
  models: the weights of the 40 Study 4 agents, and the metadata of all 105 models. The control weights (`.npz`) are left
  out to save space; training regenerates them, and their SHA-256 values are in `frozen_models.json`.

## Examples (from `3_code/`)

Train one tabular agent with the selected Study 1 hyperparameters:

```
python -m smartwater.train --algo qlearning --alpha 0.01 --gamma 0.90 --episodes 8000 --seed 11 --config configs/default.json --out-dir <new folder>
python -m smartwater.train --algo sarsa --alpha 0.01 --gamma 0.97 --episodes 8000 --seed 11 --config configs/default.json --out-dir <new folder>
```

Re-run the Gate B analysis from the saved test episodes. It writes no new test episodes and recomputes every number
in report §5.2:

```
python -m smartwater.study3_gate_b analyze
```

Re-run the Study 4 analysis from its saved test months. It recomputes the Study 4 results of the report
(§5.3–5.5, Tables 1, 9, 10 and 11):

```
python -m smartwater.study4 analyze
```

Rebuild the report from the saved results (from `1_report/source/`; also needs `pip install reportlab pillow pymupdf`):

```
python policy_behaviour.py
python make_figures.py
python build_report.py
```

Rebuild the Study 1 figures of `outputs/phase6/` from the saved results (about 30 seconds):

```
python -m smartwater.visualize --out <new folder>
```

## Simulator (`4_demo/`)

`SmartWater_Simulator.html` runs the environment, the six rules and the frozen agents live in the browser. It has four screens:
two policies side by side in the same month, a month that the user controls, the action values behind a decision, and the
results of the four studies. The agents are one training run of each kind (seed 42 for Study 3, seed 71 for Study 4), so a
single month is an example and not a result.

The environment and the agents were rewritten in JavaScript (`source/engine.js`). The test compares this engine with 49 months
recorded by the Python code, and needs only Node.js (from `4_demo/source/`):

```
node test_engine.js
```

`source/export_data.py` exported the agents, the recorded months and the results from `3_code/`.

## Tests

```
python -m pytest -q
```

Result for Studies 1–3: **299 passed, 95 skipped, 0 failed** (Python 3.13, NumPy 2.4, 2026-12-18). Study 4 adds 17 tests
(`tests/test_study4.py`); all 316 pass (Python 3.12, NumPy 2.5, 2026-12-29). The skipped tests need internal
or large outputs that are not shipped, such as the Phase 5 per-day traces or the Phase 6A visualisation manifest.
`python -m pytest -rs` shows each reason.

## Reproducibility

**Seed ranges.** The ranges are disjoint. Each study used its own test range for its original evaluation, after its models were
frozen, and the code refuses the test ranges unless they are explicitly allowed. The exploratory check that informed the design
of Study 4 also examined the test months of Study 3 (61000–61999). Study 4 was then confirmed on separate, previously unused
test months (63000–64999), after its models were frozen.

| Study | Training | Validation | Development | Test |
|---|---|---|---|---|
| Study 1 | 11–15 | 20000–20099 | 50000–50999 | 30000–30199 |
| Study 2 | 16–30 | 21000–21199 | — | 60000–60199 |
| Study 3 (Gate A / Gate B) | 31–33 / 41–50 | 22000–22199 | 51000–51099 | 61000–61999 |
| Study 3 Extension | 51–53 | 23000–23199 | 52000–52099 | none (62000–62999 reserved, unused) |
| Study 4 | 71–80 | — (settings from an exploratory check on other seeds and on Study 3's test months, see its protocol §5) | 53000–53199 | 63000–64999 |

**Study 1 final evaluation.** Re-training reproduces the saved models bit for bit, and re-running the final evaluation
reproduced all 13,600 test episodes exactly (`outputs/verification/phase5_recompute_check.json`). To reproduce it,
run from `3_code/` (about 75 seconds):

```
python -m smartwater.evaluate --scenario all --episodes 200 --seed-start 30000 --allow-test-seeds --include-baselines --models "outputs/phase4c/runs/*_s1[123]_*.npz" "outputs/phase5/runs/*.npz" --out <new folder>
```

Compare `<new folder>/episodes.csv` with `outputs/phase5/eval/episodes.csv`.

**Study 3 Gate B.**
- `python -m smartwater.study3_gate_b analyze` recomputes `confirmatory_result.json` from the shipped test episodes
  and frozen models.
- `outputs/study3/reproduce_gate_b.ps1` lists the full pipeline: freeze, train the 30 models (about 13 minutes on 4
  workers), freeze the models, single-use evaluation, analysis, and figures.
- The freeze steps refuse to overwrite existing records, and the evaluation refuses a second use of the test seeds. To
  repeat the full pipeline from scratch, work in a fresh copy without `outputs/study3/gate_b/` and
  `outputs/study3/models/final/`.
- Training is deterministic given the seeds.
- Re-running `analyze` reproduces every statistic and table exactly (checked 2026-12-18), but it reports
  `analysis_code_changed_since_freeze: true`. This is expected:
  - the source fingerprint covers every file in `smartwater/*.py` and `configs/*.json`;
  - after the freeze, `smartwater/study3_report.py` moved one figure label (the cosmetic change disclosed in the
    Gate B report);
  - the Study 3 Extension added `smartwater/study3_ext.py` and `configs/study3_extension.json`, and Study 4 added
    `smartwater/study4.py` and `configs/study4.json`.

  Every file used for training, evaluation and analysis is byte-identical to the version that was frozen.

**Study 4.**
- `python -m smartwater.study4 analyze` recomputes `outputs/study4/result.json` from the shipped test months.
- `outputs/study4/reproduce_study4.ps1` lists the full pipeline. Training the 105 models took 102 minutes with 10 parallel
  processes. As in Gate B, the records are written once and the test months are refused a second time.
- With Study 3's settings, the Study 4 trainer reproduces the frozen Study 3 model of seed 41 bit for bit
  (`outputs/study4/trainer_equivalence.json`).

**Per-day traces (optional, about 2 minutes).** The six Study 1 timeline figures in `outputs/phase6/` read
`outputs/phase5/eval/daily_<scenario>.csv.gz`. These files total about 42 MB and are not shipped. Rebuild
them with:

```
python tools/rebuild_phase5_traces.py
```

**Calibration diagnostics.** `docs/CALIBRATION.md` lists the commands that regenerate them.
