import json

import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from common import CHOSEN, NLM, RESULTS, read_data_list

NULL = 0.5
FAMILY = ["internal", "Montgomery + Shenzhen"]


def test(normal, non_tb):
    result = binomtest(normal, normal + non_tb, NULL, alternative="two-sided")
    interval = result.proportion_ci(confidence_level=0.95, method="exact")
    return {"to Normal": normal, "to Non-TB": non_tb, "missed": normal + non_tb, "share to Normal": normal / (normal + non_tb),
            "exact 95% CI low": interval.low, "exact 95% CI high": interval.high, "p two-sided": result.pvalue}


def internal_counts(missed, data):
    units = missed.merge(data[["filename", "source", "unit"]], on=["filename", "source"], how="left", validate="one_to_one")
    return units.groupby("source").agg(images=("filename", "size"), units=("unit", "nunique"),
                                        normal=("guess", lambda g: int((g == "Normal").sum())),
                                        non_tb=("guess", lambda g: int((g == "Non-TB").sum())))


def confusion_counts(confusion, part):
    rows = confusion[(confusion.part == part) & (confusion.truth == "TB")].set_index("source")
    return rows[["Normal", "Non-TB", "TB", "models"]]


missed = pd.read_csv(RESULTS / "missed_tb.csv")
data = read_data_list()
confusion = pd.read_csv(RESULTS / "confusion_chosen.csv")
counts = internal_counts(missed, data)
internal = confusion_counts(confusion, "test")
internal = internal[internal.Normal + internal["Non-TB"] > 0]
match = bool((counts.normal.reindex(internal.index) == internal.Normal).all()
             and (counts.non_tb.reindex(internal.index) == internal["Non-TB"]).all()
             and counts.index.equals(internal.index) and (internal.models == 1).all())
external = confusion_counts(confusion, "external").loc["TBX11K"]
tests = {"internal": test(int(counts.normal.sum()), int(counts.non_tb.sum())),
         "Montgomery + Shenzhen": test(int(counts.normal[NLM].sum()), int(counts.non_tb[NLM].sum()))}
holm = multipletests([tests[name]["p two-sided"] for name in FAMILY], method="holm")[1]
for name, value in zip(FAMILY, holm):
    tests[name]["p Holm"] = float(value)
report = {
    "chosen": CHOSEN,
    "null share to Normal": NULL,
    "internal by source": {source: {"images": int(row.images), "units": int(row.units), "to Normal": int(row.normal),
                                    "to Non-TB": int(row.non_tb), "confusion to Normal": int(internal.Normal[source]),
                                    "confusion to Non-TB": int(internal["Non-TB"][source])}
                           for source, row in counts.iterrows()},
    "internal matches confusion": match,
    "Holm family": FAMILY,
    **tests,
    "TBX11K pooled over models": {"models": int(external.models), "to Normal": int(external.Normal),
                                  "to Non-TB": int(external["Non-TB"]), "detected": int(external.TB),
                                  "share to Normal": external.Normal / (external.Normal + external["Non-TB"]),
                                  "mean to Normal per model": external.Normal / external.models,
                                  "mean to Non-TB per model": external["Non-TB"] / external.models,
                                  "test": None},
}
with open(RESULTS / "binomial_missed.json", "w") as handle:
    json.dump(report, handle, indent=1)
print(json.dumps(report, indent=1))
