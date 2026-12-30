# Study 3, Gate A: full reproduction (run from the 3_code folder in PowerShell).
# Deterministic: same code + same seeds give bit-identical models (checked by the smoke re-train).
# Approximate wall time on a 6-core Ryzen 5 3600 with 4 workers: 15-20 minutes.
$ErrorActionPreference = "Stop"

# 0. tests (old + new)
python -m pytest -q

# 1. protocol record (refuses to overwrite an existing record; delete outputs/study3/protocol_record.json only in a fresh copy)
# python -m smartwater.study3 record-protocol

# 2. smoke run (seed 31, 500 episodes) + reproducibility re-train + evaluation on development seeds 51000-51099
python -m smartwater.study3_train smoke --out outputs/study3/smoke/models --workers 2
python -m smartwater.study3_train smoke --out outputs/study3/smoke/models_repro --workers 2 --no-trace-memory
python -m smartwater.study3 evaluate --mode smoke --scenarios normal drought --include-baselines --models "outputs/study3/smoke/models/*.npz" --workers 3 --out outputs/study3/smoke/eval
python -m smartwater.study3_report smoke
python -m smartwater.study3_report overlap

# 3. screening: 9 tile SARSA runs (alpha_eff 0.01/0.05/0.10 x seeds 31-33) + 3 matched tabular SARSA runs, 32,000 episodes
python -m smartwater.study3_train screen --out outputs/study3/models/screen --workers 4

# 4. frozen greedy evaluation on validation seeds 22000-22199, all scenarios, six baselines + counterfactual
python -m smartwater.study3 evaluate --mode validation --include-baselines --models "outputs/study3/models/screen/*.npz" --workers 4 --out outputs/study3/validation/eval_screen

# 5. pre-registered selection rule + comparison tables
python -m smartwater.study3 select --inputs outputs/study3/validation/eval_screen/episodes.csv.gz --out outputs/study3/validation

# 6. attribution control (diagnostic; uses the selected alpha printed by step 5) and its evaluation
python -m smartwater.study3_train coarse --alpha 0.1 --out outputs/study3/models/coarse --workers 3
python -m smartwater.study3 evaluate --mode validation --models "outputs/study3/models/coarse/*.npz" --workers 3 --out outputs/study3/validation/eval_coarse
python -m smartwater.study3 select --inputs outputs/study3/validation/eval_screen/episodes.csv.gz outputs/study3/validation/eval_coarse/episodes.csv.gz --out outputs/study3/validation/with_coarse_control

# 7. figures and coverage tables
python -m smartwater.study3_report screening --models outputs/study3/models/screen outputs/study3/models/coarse
python -m smartwater.study3_report validation --dir outputs/study3/validation
python -m smartwater.study3_report validation --dir outputs/study3/validation/with_coarse_control
