"""Held-out evaluation of the archived DenseNet121 run (Sections 3.2, 3.3, and 3.5).

Input : results/heldout_predictions.csv, the per-image predictions of the 1,181 held-out
        images (reference label, predicted label, confidence, source).
Output: results/metrics.json with accuracy, Cohen's kappa, and macro F1-score (percentile
        bootstrap 95% CI, 2,000 resamples, seed 42), per-class sensitivity, specificity, and
        PPV (Wilson 95% CI), per-source accuracy and TB sensitivity, the ECE, and the
        referral analysis of Algorithm 1 (Tables 3 and 4 of the article).
Run   : python3 heldout_analysis.py
"""
import csv
import json
import os

import numpy as np

from referral import TAUS, referral_analysis

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
CSV = os.path.join(RESULTS, "heldout_predictions.csv")

CLASSES = ["Normal", "Tuberculosis", "NonTuberculosis"]
LABEL = {"Normal": "Normal", "Tuberculosis": "TB", "NonTuberculosis": "Non-TB"}
SOURCES = ["TB Chest X-ray Database", "Shenzhen", "Montgomery", "Darwin"]
RNG = np.random.default_rng(42)
N_BOOT = 2000


def wilson(k, m, z=1.96):
    if m == 0:
        return [None, None, None]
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


def f1s(yt, yp):
    out = []
    for c in range(3):
        tp = ((yp == c) & (yt == c)).sum()
        fp = ((yp == c) & (yt != c)).sum()
        fn = ((yp != c) & (yt == c)).sum()
        out.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return out


def boot_ci(fn, y, p):
    n = len(y)
    vals = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, n, n)
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    y = np.array([CLASSES.index(r["reference_label"]) for r in rows])
    p = np.array([CLASSES.index(r["predicted_label"]) for r in rows])
    conf = np.array([float(r["confidence"]) for r in rows])
    src = np.array([r["source"] for r in rows])
    correct = y == p
    n = len(y)

    m = {"n_test": int(n), "class_counts": {LABEL[c]: int((y == k).sum()) for k, c in enumerate(CLASSES)}}
    m["confusion_matrix_rows_true_cols_pred"] = {"order": [LABEL[c] for c in CLASSES],
                                                 "matrix": confusion(y, p).tolist()}
    m["accuracy"] = [float(correct.mean())] + boot_ci(lambda a, b: (a == b).mean(), y, p)
    m["kappa"] = [float(kappa(y, p))] + boot_ci(kappa, y, p)
    m["macro_f1"] = [float(np.mean(f1s(y, p)))] + boot_ci(lambda a, b: float(np.mean(f1s(a, b))), y, p)
    m["per_class"] = {}
    for k, c in enumerate(CLASSES):
        tp = int(((p == k) & (y == k)).sum())
        m["per_class"][LABEL[c]] = {
            "sensitivity": wilson(tp, int((y == k).sum())),
            "specificity": wilson(int(((p != k) & (y != k)).sum()), int((y != k).sum())),
            "ppv": wilson(tp, int((p == k).sum())),
            "f1": f1s(y, p)[k],
        }

    # Algorithm 1 with Eqs. (1)-(3), and the AUC of the confidence for correct versus incorrect
    table, ece = referral_analysis(conf, y, p, src, SOURCES, TAUS, tb=CLASSES.index("Tuberculosis"))
    m["ece_10bins"] = ece
    pos, neg = conf[correct], conf[~correct]
    m["auroc_confidence_correct_vs_error"] = float(
        (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))
    m["median_conf_correct"] = float(np.median(pos))
    m["median_conf_error"] = float(np.median(neg))
    m["referral"] = table

    m["by_source"] = {}
    for s in SOURCES:
        sm = src == s
        tbm = sm & (y == 1)
        nm = sm & (y == 0)
        m["by_source"][s] = {
            "n": int(sm.sum()),
            "class_counts": {LABEL[c]: int((sm & (y == k)).sum()) for k, c in enumerate(CLASSES)},
            "accuracy": wilson(int((sm & correct).sum()), int(sm.sum())),
            "tb_sensitivity": wilson(int((tbm & (p == 1)).sum()), int(tbm.sum())),
            "normal_to_tb_fp": [int((nm & (p == 1)).sum()), int(nm.sum())],
        }

    json.dump(m, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2)
    print(json.dumps({k: m[k] for k in ["accuracy", "kappa", "macro_f1", "ece_10bins",
                                         "auroc_confidence_correct_vs_error"]}, indent=1))


if __name__ == "__main__":
    main()
