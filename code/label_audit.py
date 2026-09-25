"""Label audit of the Non-TB class against the official Darwin (V7 Labs) image tags (Section 3.4).

All Darwin images entered the study with the Non-TB label. The public Darwin
annotation archive tags each image with a pneumonia type or as healthy. This
script matches the 200 held-out Non-TB images to those tags and recomputes the
metrics under three scenarios:
  A  labels as used in the study
  B  images tagged healthy counted as Normal
  C  images tagged healthy excluded
Tags come from
https://github.com/v7labs/covid-19-xray-dataset/raw/master/annotations/all-images.zip
(matched through the Darwin sequence number at the start of each filename; 200 of 200 matched).

Input : results/heldout_predictions.csv, results/darwin_tags_nonTB.csv
Output: results/darwin_label_metrics.json
Run   : python3 label_audit.py [path to all-images.zip to rebuild darwin_tags_nonTB.csv]
"""
import collections
import csv
import json
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
CSV = os.path.join(RESULTS, "heldout_predictions.csv")
TAGS_CSV = os.path.join(RESULTS, "darwin_tags_nonTB.csv")
CLASSES = ["Normal", "Tuberculosis", "NonTuberculosis"]
LABEL = {"Normal": "Normal", "Tuberculosis": "TB", "NonTuberculosis": "Non-TB"}
RNG = np.random.default_rng(42)
N_BOOT = 2000

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))

# ------------------------------------------------------------------ Darwin tag of each held-out Non-TB image
if len(sys.argv) > 1:
    z = zipfile.ZipFile(sys.argv[1])
    meta = {}
    for name in z.namelist():
        j = json.loads(z.read(name))
        tags = sorted({a["name"] for a in j["annotations"] if "tag" in a})
        meta[j["image"]["seq"]] = (j["image"]["original_filename"], tags)
    with open(TAGS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "darwin_seq", "darwin_original_filename", "darwin_tags"])
        for r in rows:
            if r["reference_label"] != "NonTuberculosis":
                continue
            seq = int(r["filename"].split("_")[0])
            of, tags = meta[seq]
            assert r["filename"].split("_", 1)[1].rsplit(".", 1)[0][:12].lower() in of.lower()
            w.writerow([r["filename"], seq, of, " | ".join(tags)])

tag = {t["filename"]: t for t in csv.DictReader(open(TAGS_CSV, encoding="utf-8"))}


def category(t):
    tags = t["darwin_tags"]
    if "No Pneumonia (healthy)" in tags:
        return "healthy"
    if "Bacterial Pneumonia" in tags:
        return "bacterial pneumonia"
    if "Fungal Pneumonia" in tags:
        return "fungal pneumonia"
    if "COVID-19" in tags:
        return "COVID-19"
    if "Viral Pneumonia" in tags or re.search(r"_virus_", t["darwin_original_filename"]):
        return "other viral pneumonia"  # 12 untagged files named personN_virus_N (Kermany et al.)
    return "other or unspecified"


def kermany(t):
    return bool(re.match(r"(person\d+_(virus|bacteria)|IM-|NORMAL2-IM-)", t["darwin_original_filename"]))


# ------------------------------------------------------------------ metrics
def wilson(k, m, z=1.96):
    ph = k / m
    d = 1 + z * z / m
    c = (ph + z * z / (2 * m)) / d
    h = z * np.sqrt(ph * (1 - ph) / m + z * z / (4 * m * m)) / d
    return [ph, c - h, c + h]


def confusion(yt, yp):
    cm = np.zeros((3, 3), int)
    for a, b in zip(yt, yp):
        cm[a, b] += 1
    return cm


def kappa(yt, yp):
    cm = confusion(yt, yp).astype(float)
    tot = cm.sum()
    po = np.trace(cm) / tot
    pe = (cm.sum(0) * cm.sum(1)).sum() / tot ** 2
    return (po - pe) / (1 - pe)


def metrics(yt, yp):
    n = len(yt)
    def boot(fn):
        vals = [fn(yt[i], yp[i]) for i in (RNG.integers(0, n, n) for _ in range(N_BOOT))]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    out = {"n": int(n), "class_counts": {LABEL[c]: int((yt == k).sum()) for k, c in enumerate(CLASSES)},
           "confusion_rows_true_cols_pred": confusion(yt, yp).tolist(),
           "accuracy": [float((yt == yp).mean())] + boot(lambda a, b: (a == b).mean()),
           "kappa": [float(kappa(yt, yp))] + boot(kappa), "per_class": {}}
    for k, c in enumerate(CLASSES):
        tp = int(((yp == k) & (yt == k)).sum())
        fn = int(((yp != k) & (yt == k)).sum())
        tn = int(((yp != k) & (yt != k)).sum())
        fp = int(((yp == k) & (yt != k)).sum())
        out["per_class"][LABEL[c]] = {"sensitivity": wilson(tp, tp + fn), "specificity": wilson(tn, tn + fp),
                                      "ppv": wilson(tp, tp + fp)}
    return out


y = np.array([CLASSES.index(r["reference_label"]) for r in rows])
p = np.array([CLASSES.index(r["predicted_label"]) for r in rows])
healthy = np.array([r["filename"] in tag and category(tag[r["filename"]]) == "healthy" for r in rows])

yb = y.copy()
yb[healthy] = CLASSES.index("Normal")
keep = ~healthy

res = {"note": "Tags from the official Darwin (V7 Labs) annotations. Scenario A = labels as used, "
               "B = images tagged healthy counted as Normal, C = images tagged healthy excluded.",
       "nonTB_test_by_tag": {}, "nonTB_test_from_kermany": 0,
       "A_as_labelled": metrics(y, p), "B_healthy_as_normal": metrics(yb, p), "C_healthy_excluded": metrics(y[keep], p[keep])}
cat = collections.Counter()
for r in rows:
    if r["filename"] in tag:
        t = tag[r["filename"]]
        cat[(category(t), LABEL[r["predicted_label"]])] += 1
        res["nonTB_test_from_kermany"] += kermany(t)
for (c, pr), v in sorted(cat.items()):
    res["nonTB_test_by_tag"].setdefault(c, {})[pr] = v
res["nonTB_test_lateral_views"] = sum("View/Lateral" in t["darwin_tags"] for t in tag.values())
json.dump(res, open(os.path.join(RESULTS, "darwin_label_metrics.json"), "w"), indent=2)

print(json.dumps(res["nonTB_test_by_tag"], indent=1), "| Kermany:", res["nonTB_test_from_kermany"],
      "| lateral:", res["nonTB_test_lateral_views"])
for s in ("A_as_labelled", "B_healthy_as_normal", "C_healthy_excluded"):
    r = res[s]
    pc = r["per_class"]
    print(f"{s}: n={r['n']} acc={r['accuracy'][0]:.4f} ({r['accuracy'][1]:.4f}-{r['accuracy'][2]:.4f}) "
          f"kappa={r['kappa'][0]:.3f} | Normal sens={pc['Normal']['sensitivity'][0]:.3f} spec={pc['Normal']['specificity'][0]:.3f} "
          f"| TB sens={pc['TB']['sensitivity'][0]:.3f} spec={pc['TB']['specificity'][0]:.3f} "
          f"| NonTB sens={pc['Non-TB']['sensitivity'][0]:.3f} spec={pc['Non-TB']['specificity'][0]:.3f} ppv={pc['Non-TB']['ppv'][0]:.3f}")
