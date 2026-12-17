import os
import re

import numpy as np

from common import RAW, find


def parse_reading(text):
    text = text.replace("\x00", "").strip()
    age = re.search(r"(\d+)\s*(y|month|day)", text, re.I)
    years = float(age.group(1)) / {"y": 1, "m": 12, "d": 365}[age.group(2)[0].lower()] if age else np.nan
    lines = [line.strip() for line in text.splitlines()]
    finding = " ".join(line for line in lines[1:] if line and not re.match(r"Patient's (Sex|Age)", line))
    return {"age": years, "finding": finding or lines[0]}


def read_all(stems):
    texts = {os.path.splitext(os.path.basename(p))[0]: p for p in find(RAW, "ClinicalReadings/*.txt")}
    return [parse_reading(open(texts[stem], errors="replace").read()) for stem in stems]
