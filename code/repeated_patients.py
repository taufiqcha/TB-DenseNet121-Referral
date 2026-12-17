import json

import pandas as pd

from common import NLM, RESULTS, read_data_list

REPEATED = {"P1": ["MCUCXR_0113_1.png", "MCUCXR_0117_1.png"],
            "P2": ["MCUCXR_0162_1.png", "MCUCXR_0166_1.png", "MCUCXR_0170_1.png"]}


def sensitivity(images, missed):
    detected = int((~images.filename.isin(missed)).sum())
    return {"detected": detected, "images": len(images), "sensitivity": detected / len(images)}


data = read_data_list()
missed = set(pd.read_csv(RESULTS / "missed_tb.csv").filename)
repeated = sum(REPEATED.values(), [])
internal = data[data.fold >= 0]
tb = internal[internal.label == "TB"]
subsets = {"Montgomery": tb[tb.source == "Montgomery"], "Montgomery + Shenzhen": tb[tb.source.isin(NLM)], "internal": tb}
surplus = sum(len(names) - 1 for names in REPEATED.values())
report = {"repeated": REPEATED, "folds": internal[internal.filename.isin(repeated)].set_index("filename").fold.astype(int).to_dict(),
          "units_recorded": int(internal.unit.nunique()), "units_corrected": int(internal.unit.nunique()) - surplus,
          "montgomery_patients_corrected": int((internal.source == "Montgomery").sum()) - surplus,
          "all": {name: sensitivity(images, missed) for name, images in subsets.items()},
          "without_repeated": {name: sensitivity(images[~images.filename.isin(repeated)], missed) for name, images in subsets.items()}}
with open(RESULTS / "repeated_patients.json", "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps(report, indent=1))
