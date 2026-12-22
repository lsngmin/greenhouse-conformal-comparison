"""Portable locations for the final-submission experiment sources."""
from pathlib import Path
import os, sys
REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RESCP_DATA_ROOT", str(REPO / "data_archive"))).resolve()
def code_path(name, suffix=""):
    return REPO / name / suffix
def data_path(name, suffix=""):
    return DATA / name / suffix
for folder in ["experiments", "experiments/base", "experiments/phase2_mod3", "experiments/phase2_mod6", "experiments/phase3_mod12", "experiments/extra", "experiments/forecasting", "experiments/simulation", "third_party/reservoir-conformal-prediction"]:
    sys.path.insert(0, str(REPO / folder))
