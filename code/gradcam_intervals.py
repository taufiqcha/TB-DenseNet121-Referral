import json

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from common import RESULTS, SEED

REPLICATES = 2000
MEASURES = {"hit rate": "hit", "share in boxes": "share_in_boxes", "box share of image": "box_share",
            "share over box share": "share_over_box", "empty map share": "empty"}


def bootstrap_weights(count):
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(count, np.full(count, 1 / count), REPLICATES)
    return np.vstack([np.ones(count, np.int64), draws]).astype(float)


def weighted_means(weights, values):
    present = ~np.isnan(values)
    return weights[:, present] @ values[present] / weights[:, present].sum(axis=1)


def interval(draws, images):
    value = float(draws[0])
    if value in (0.0, 1.0):
        low, high = proportion_confint(round(value * images), images, method="wilson")
        return {"value": value, "low": float(low), "high": float(high), "method": "Wilson over images"}
    low, high = np.percentile(draws[1:], [2.5, 97.5])
    return {"value": value, "low": float(low), "high": float(high), "method": "percentile bootstrap over images"}


def group_intervals(table, weights):
    rows = weights[:, table.image.to_numpy()]
    images = int(table.image.nunique())
    report = {"maps": len(table), "images": images}
    for name, column in MEASURES.items():
        report[name] = interval(weighted_means(rows, table[column].to_numpy(float)), images)
    return report


results = pd.read_csv(RESULTS / "gradcam_images.csv")
results["image"] = pd.factorize(results.filename)[0]
results["empty"] = results.hit.isna().astype(float)
with open(RESULTS / "gradcam_summary.json") as handle:
    summary = json.load(handle)["groups"]
weights = bootstrap_weights(int(results.image.max()) + 1)
groups = {"all": results, "detected": results[results.detected], "missed": results[~results.detected]}
groups.update({f"type {t}": results[results.tb_type == t] for t in sorted(results.tb_type.dropna().unique())})
report = {name: group_intervals(table, weights) for name, table in groups.items()}
matches = all(np.isclose(report[name][measure]["value"], summary[name][measure])
              for name in summary for measure in MEASURES if measure in summary[name])
output = {"seed": SEED, "replicates": REPLICATES, "unit": "image", "models per image": int(results.groupby("image").size().max()),
          "matches summary": bool(matches), "groups": report}
with open(RESULTS / "gradcam_ci.json", "w") as handle:
    json.dump(output, handle, indent=1)
print(json.dumps(output, indent=1))
