# Study 4: reproduction (PowerShell, from the 3_code folder). Deterministic given the same code and seeds.
# The records are written once and the test months 63000-64999 are refused a second time: to reproduce from scratch,
# work in a fresh copy without outputs/study4/.
$ErrorActionPreference = "Stop"
python -m pytest -q
python -m smartwater.study4 record-protocol
python -m smartwater.study4 verify-trainer
python -m smartwater.study4 train --workers 10
python -m smartwater.study4 freeze-models
python -m smartwater.study4 evaluate --workers 10
python -m smartwater.study4 analyze
python -m smartwater.study4 figures
