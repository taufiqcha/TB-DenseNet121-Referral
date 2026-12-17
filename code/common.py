import glob
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = Path(os.environ.get("CXR_RAW", ROOT / "data" / "raw"))
DATA_LIST = ROOT / "data" / "data_list.csv"
WORK = ROOT / "work"
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
MODELS = WORK / "models"
SEED = 42
FOLDS = 5
CLASSES = ["Non-TB", "Normal", "TB"]
NON_TB, NORMAL, TB = range(3)
NLM = ["Montgomery", "Shenzhen"]
CHOSEN = json.loads((RESULTS / "evaluation.json").read_text())["chosen"]
AGE_EDGES = [0, 18, 35, 50, 65, 200]
AGE_BANDS = ["under 18", "18-34", "35-49", "50-64", "65 and over"]


def find(folder, pattern):
    found = sorted(glob.glob(f"{folder}/**/{pattern}", recursive=True))
    if not found:
        raise FileNotFoundError(f"{pattern} in {folder}")
    return found


def age_band(age):
    return pd.cut(age, AGE_EDGES, right=False, labels=AGE_BANDS).astype(object)


def read_data_list():
    return pd.read_csv(DATA_LIST, low_memory=False)
