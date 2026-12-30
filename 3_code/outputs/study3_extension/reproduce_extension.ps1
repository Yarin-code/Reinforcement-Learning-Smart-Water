# Study 3 Extension: reproduction (PowerShell, from the 3_code folder). Deterministic for the same code and seeds.
# record-protocol refuses to overwrite an existing record: to start from scratch, use a copy without
# outputs/study3_extension/. Training resumes automatically from the last saved snapshot if interrupted.
$ErrorActionPreference = "Stop"
python -m pytest -q
# python -m smartwater.study3_ext record-protocol
python -m smartwater.study3_ext train --workers 6          # 9 runs x 128k episodes, snapshots at 32k/64k/128k (~21 min)
python -m smartwater.study3_ext verify-control             # original Study 3 trainer == extension 32k snapshot (bitwise)
python -m smartwater.study3_ext evaluate --workers 4       # 27 snapshots + 30 Study 3 Gate B models + baselines, 23000-23199
python -m smartwater.study3_ext select                     # frozen screening rule + comparison tables
python -m smartwater.study3_ext figures
