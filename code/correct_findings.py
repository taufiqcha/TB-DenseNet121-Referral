import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from common import RESULTS, ROOT

findings = pd.read_csv(RESULTS / "findings.csv").set_index("filename")
missed = set(pd.read_csv(RESULTS / "missed_tb.csv").filename)
fixes = pd.read_csv(ROOT / "data" / "finding_corrections.csv")
before = findings.copy()
for fix in fixes.itertuples():
    findings.loc[fix.filename, fix.column] = fix.value
tb = findings[findings.label == "TB"]
table = []
for column in findings.columns.drop("label"):
    images = tb[tb[column]]
    caught = int((~images.index.isin(missed)).sum())
    low, high = proportion_confint(caught, len(images), method="wilson") if len(images) else (None, None)
    table.append({"finding": column, "images_before": int(before[before.label == "TB"][column].sum()),
                  "images": len(images), "detected": caught,
                  "sensitivity": caught / len(images) if len(images) else None, "low": low, "high": high})
table = pd.DataFrame(table)
table.to_csv(RESULTS / "findings_corrected.csv", index=False)
print(table.to_string(index=False, float_format="%.3f"))
