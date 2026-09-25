"""Hypothesis tests for the main claims of the article (Sections 2.4, 3.2, 3.3, 3.4, and 3.5).

All tests use the per-image held-out predictions and the Darwin tags of the
held-out Non-TB images. Holm correction covers the four tests.
  T1  TB error direction: exact binomial test, H0 errors split equally between Normal and Non-TB
  T2  source effect: chi-square test of independence, H0 accuracy equal across the four sources
  T3  Non-TB labels: Fisher exact test, H0 equal probability of a Non-TB prediction for
      Darwin images from the Kermany collection and from other sources
  T4  model confidence: Mann-Whitney U test, H0 equal confidence of correct and incorrect predictions
Input : results/heldout_predictions.csv, results/darwin_tags_nonTB.csv
Output: results/hypothesis_tests.json
Run   : python3 hypothesis_tests.py
"""
import csv
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
CSV = os.path.join(RESULTS, "heldout_predictions.csv")
TAGS_CSV = os.path.join(RESULTS, "darwin_tags_nonTB.csv")

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
tags = {t["filename"]: t for t in csv.DictReader(open(TAGS_CSV, encoding="utf-8"))}
correct = np.array([r["reference_label"] == r["predicted_label"] for r in rows])
conf = np.array([float(r["confidence"]) for r in rows])
src = [r["source"] for r in rows]

res = {}

# T1 direction of TB errors
tb_err = [r["predicted_label"] for r in rows if r["reference_label"] == "Tuberculosis" and r["predicted_label"] != "Tuberculosis"]
k_norm, k_non = tb_err.count("Normal"), tb_err.count("NonTuberculosis")
b = stats.binomtest(k_norm, k_norm + k_non, 0.5)
res["T1_tb_error_direction"] = {"test": "exact binomial, two-sided", "to_normal": k_norm, "to_nonTB": k_non,
                                "p": b.pvalue}

# T2 accuracy by source
order = ["TB Chest X-ray Database", "Shenzhen", "Montgomery", "Darwin"]
table = [[sum(1 for c, s in zip(correct, src) if s == o and c), sum(1 for c, s in zip(correct, src) if s == o and not c)]
         for o in order]
chi2, p, dof, _ = stats.chi2_contingency(table)
n = sum(map(sum, table))
res["T2_accuracy_by_source"] = {"test": "chi-square test of independence", "sources": order,
                                "correct_incorrect": table, "chi2": chi2, "df": dof, "p": p,
                                "cramers_v": float(np.sqrt(chi2 / n))}

# T3 Non-TB prediction by origin of the Darwin image
kermany = lambda t: bool(re.match(r"(person\d+_(virus|bacteria)|IM-|NORMAL2-IM-)", t["darwin_original_filename"]))
k_yes = [r["predicted_label"] == "NonTuberculosis" for r in rows if r["filename"] in tags and kermany(tags[r["filename"]])]
o_yes = [r["predicted_label"] == "NonTuberculosis" for r in rows if r["filename"] in tags and not kermany(tags[r["filename"]])]
t3 = [[sum(k_yes), len(k_yes) - sum(k_yes)], [sum(o_yes), len(o_yes) - sum(o_yes)]]
_, p3 = stats.fisher_exact(t3)
res["T3_nonTB_prediction_by_origin"] = {"test": "Fisher exact, two-sided", "kermany_yes_no": t3[0],
                                        "other_yes_no": t3[1], "p": p3}

# T4 confidence of correct versus incorrect predictions
u = stats.mannwhitneyu(conf[correct], conf[~correct], alternative="two-sided")
res["T4_confidence_correct_vs_incorrect"] = {"test": "Mann-Whitney U, two-sided", "n_correct": int(correct.sum()),
                                             "n_incorrect": int((~correct).sum()), "U": float(u.statistic),
                                             "auc": float(u.statistic / (correct.sum() * (~correct).sum())),
                                             "p": u.pvalue}

# Holm correction over the four tests
keys = list(res)
ps = [res[k]["p"] for k in keys]
idx = np.argsort(ps)
m = len(ps)
adj, running = [0.0] * m, 0.0
for rank, i in enumerate(idx):
    running = max(running, min(1.0, (m - rank) * ps[i]))
    adj[i] = running
for k, a in zip(keys, adj):
    res[k]["p_holm"] = a

json.dump(res, open(os.path.join(RESULTS, "hypothesis_tests.json"), "w"), indent=2, default=float)
for k in keys:
    print(k, {kk: v for kk, v in res[k].items() if kk not in ("test", "sources")})
