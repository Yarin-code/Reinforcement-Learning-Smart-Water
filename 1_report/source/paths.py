"""Where the report finds the project code and its saved results."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def code_dir() -> Path:
    """``3_code`` of the project: next to the report folder, in the Study 4 package, or given by SMARTWATER_CODE."""
    candidates = [Path(os.environ["SMARTWATER_CODE"])] if "SMARTWATER_CODE" in os.environ else []
    for base in HERE.parents:
        candidates += [base / "3_code", base / "SmartWater_Submission_Study4" / "SmartWater_Submission" / "3_code"]
    for c in candidates:
        if (c / "outputs" / "study4" / "result.json").exists():
            return c.resolve()
    raise SystemExit("3_code with outputs/study4 was not found; set SMARTWATER_CODE to its path")
