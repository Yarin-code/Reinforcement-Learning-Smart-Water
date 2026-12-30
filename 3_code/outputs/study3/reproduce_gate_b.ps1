# Study 3, Gate B: reproduction (PowerShell, from the 3_code folder). Deterministic given the same code and seeds.
# The freeze steps refuse to overwrite existing records, and confirm-evaluate refuses a second use of 61000-61999:
# to reproduce from scratch, work in a fresh copy without outputs/study3/gate_b/ and outputs/study3/models/final/.
$ErrorActionPreference = "Stop"
python -m pytest -q
python -m smartwater.study3_gate_b freeze-protocol
python -m smartwater.study3_train final --out outputs/study3/models/final --workers 4
python -m smartwater.study3_gate_b freeze-models
python -m smartwater.study3_gate_b confirm-evaluate --workers 4
python -m smartwater.study3_gate_b analyze
python -m smartwater.study3_report gate-b
python -m smartwater.study3_report screening --models outputs/study3/models/final --out outputs/study3/gate_b
