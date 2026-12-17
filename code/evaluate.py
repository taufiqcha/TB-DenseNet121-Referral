import json
import os

import numpy as np
import pandas as pd

from common import AGE_BANDS, CLASSES, FOLDS, NLM, NON_TB, NORMAL, PREDICTIONS, RESULTS, SEED, TB, find, read_data_list

REPLICATES = 2000
ARMS = ["original_labels", "corrected_labels", "adult_added", "fine_tuned", "weighted", "adults_only",
        "weighted_densenet169", "weighted_resnet50", "weighted_mobilenetv2", "weighted_448"]
COMPARISONS = [("corrected_labels", "original_labels"), ("adult_added", "corrected_labels"), ("fine_tuned", "adult_added"),
               ("weighted", "fine_tuned")] + [(arm, "weighted") for arm in ARMS[5:]]
TARGETS = [0.90, 0.95]
CONFIDENCE = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
WORKLOADS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]


data = read_data_list()
truth = data.label.map(CLASSES.index).to_numpy()
runs = {os.path.basename(p)[5:-4]: p for p in find(PREDICTIONS, "pred_*.npz")}
missing = [f"{arm}_{k}" for arm in ARMS for k in range(FOLDS) if f"{arm}_{k}" not in runs]
if missing:
    raise RuntimeError(f"missing runs: {missing}")


def load(arm, part):
    frames = []
    for k in range(FOLDS):
        with np.load(runs[f"{arm}_{k}"]) as saved:
            prob = saved[f"prob_{part}"]
            frames.append(pd.DataFrame({"row": saved[f"rows_{part}"], "rotation": k, **dict(enumerate(prob.T))}))
    table = pd.concat(frames, ignore_index=True)
    prob = table[[0, 1, 2]].to_numpy()
    if not np.isfinite(prob).all() or np.abs(prob.sum(axis=1) - 1).max() > 1e-3:
        raise RuntimeError(f"invalid probabilities: {arm} {part}")
    return table.assign(truth=truth[table.row], guess=prob.argmax(axis=1), confidence=prob.max(axis=1), tb=prob[:, TB],
                        source=data.source.to_numpy()[table.row], role=data.role.to_numpy()[table.row],
                        age_band=data.age_band.to_numpy()[table.row])


scores = {part: {arm: load(arm, part) for arm in ARMS} for part in ("validation", "test", "external")}
expected = {"validation": lambda k: data.fold == (k + 1) % FOLDS, "test": lambda k: data.fold == k,
            "external": lambda k: data.role == "external"}
for part, tables in scores.items():
    reference = np.concatenate([np.flatnonzero(expected[part](k)) for k in range(FOLDS)])
    if any(not np.array_equal(reference, table.row) for table in tables.values()):
        raise RuntimeError(f"predictions do not match the data list: {part}")


def auc(score, positive, weights=None):
    weights = np.ones((1, len(score))) if weights is None else weights
    up, down = np.flatnonzero(positive), np.flatnonzero(~positive)
    if not len(up) or not len(down):
        return np.full(len(weights), np.nan)
    down = down[np.argsort(score[down], kind="stable")]
    below = np.concatenate([np.zeros((len(weights), 1)), np.cumsum(weights[:, down], axis=1, dtype=float)], axis=1)
    left, right = (np.searchsorted(score[down], score[up], side) for side in ("left", "right"))
    total = weights[:, up].sum(axis=1, dtype=float) * below[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (weights[:, up] * (below[:, left] + below[:, right]) / 2).sum(axis=1) / total


def validation_auc(arm):
    table = scores["validation"][arm]
    table = table[table.source.isin(NLM) & table.truth.isin([NORMAL, TB])]
    return [auc(part.tb.to_numpy(), part.truth.to_numpy() == TB)[0] for _, part in table.groupby("rotation")]


selection = pd.DataFrame({arm: validation_auc(arm) for arm in ARMS}).T.rename(columns="rotation_{}".format)
selection.insert(0, "mean_auc", selection.mean(axis=1))
selection["candidate"] = selection.index != "original_labels"
CHOSEN = selection[selection.candidate].mean_auc.idxmax()
selection["chosen"] = selection.index == CHOSEN
selection.rename_axis("configuration").to_csv(f"{RESULTS}/selection.csv")
PER_ROTATION = "chosen_per_rotation"
best = [selection[selection.candidate][f"rotation_{k}"].idxmax() for k in range(FOLDS)]
for tables in scores.values():
    tables[PER_ROTATION] = pd.concat([tables[arm][tables[arm].rotation == k] for k, arm in enumerate(best)])
print(selection.to_string(), "\nchosen:", CHOSEN, "\nper rotation:", best, flush=True)


def bootstrap_weights():
    first = data.drop_duplicates("unit").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    weights = np.ones((REPLICATES + 1, len(first)), np.uint8)
    for rows in first.groupby(["source", "role", "label"]).indices.values():
        weights[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), REPLICATES)
    return weights[:, first.reset_index().set_index("unit")["index"].reindex(data.unit)]


WEIGHTS = bootstrap_weights()


def rate(table, hit, base):
    rows, hit, base = table.row.to_numpy(), np.asarray(hit), np.asarray(base)
    below = WEIGHTS[:, rows[base]].sum(axis=1, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return WEIGHTS[:, rows[hit & base]].sum(axis=1, dtype=float) / below


def mean_auc(table, negatives):
    table = table[table.truth.isin([TB, *negatives])]
    parts = [auc(p.tb.to_numpy(), p.truth.to_numpy() == TB, WEIGHTS[:, p.row]) for _, p in table.groupby("rotation")]
    return np.mean(parts, axis=0) if parts else np.full(len(WEIGHTS), np.nan)


def patients(table, base):
    return data.unit.to_numpy()[table.row.to_numpy()[np.asarray(base)]]


def wilson(value, n, z=1.959964):
    centre, half = (value + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(value * (1 - value) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(centre - half, 0.0), min(centre + half, 1.0)


def interval(draws, units=()):
    draws = np.asarray(draws, float)
    if np.isnan(draws[0]):
        return {"value": np.nan, "low": np.nan, "high": np.nan}
    if len(units) and draws[0] in (0, 1):
        low, high = wilson(draws[0], len(np.unique(units)))
        return {"value": draws[0], "low": low, "high": high}
    low, high = np.nanpercentile(draws[1:], [2.5, 97.5])
    return {"value": draws[0], "low": low, "high": high}


def subsets(part, table):
    if part == "external":
        return {"TBX11K": table}
    original = table[table.role != "adult"]
    named = {"internal": table, "internal without added adults": original, "Montgomery + Shenzhen": table[table.source.isin(NLM)]}
    return {**named, **{source: rows for source, rows in table.groupby("source")}}


def performance(table):
    truth_, guess = table.truth.to_numpy(), table.guess.to_numpy()
    everything = np.ones(len(table), bool)
    rates = {"accuracy": (guess == truth_, everything), "sensitivity TB": (guess == TB, truth_ == TB),
             "specificity TB": (guess != TB, truth_ != TB), "recall Normal": (guess == NORMAL, truth_ == NORMAL),
             "recall Non-TB": (guess == NON_TB, truth_ == NON_TB)}
    result = {name: (rate(table, hit, base), patients(table, base)) for name, (hit, base) in rates.items()}
    recalls = [result[name][0] for name in ("sensitivity TB", "recall Normal", "recall Non-TB")]
    areas = {"TB vs Normal": [NORMAL], "TB vs Non-TB": [NON_TB], "TB vs rest": [NORMAL, NON_TB]}
    return {**result, "balanced accuracy": (np.mean(recalls, axis=0), ()),
            **{f"AUC {name}": (mean_auc(table, negatives), ()) for name, negatives in areas.items()}}


draws = {(arm, name, metric): values for part in ("test", "external") for arm in [*ARMS, PER_ROTATION]
         for name, rows in subsets(part, scores[part][arm]).items() for metric, values in performance(rows).items()}
metrics = pd.DataFrame([{"configuration": a, "set": s, "metric": m, **interval(*v)} for (a, s, m), v in draws.items()])
metrics = metrics.dropna(subset="value")
metrics.to_csv(f"{RESULTS}/metrics.csv", index=False)
differences = pd.DataFrame([{"configuration": new, "reference": old, "set": s, "metric": m, **interval(v[0] - draws[old, s, m][0])}
                            for new, old in COMPARISONS for (a, s, m), v in draws.items() if a == new]).dropna(subset="value")
differences.to_csv(f"{RESULTS}/differences.csv", index=False)
for name in ("internal", "Montgomery + Shenzhen", "TBX11K"):
    print(name, metrics[metrics.set == name].pivot(index="metric", columns="configuration", values="value")[[*ARMS, PER_ROTATION]].round(3).T.to_string(), sep="\n", flush=True)
confusion = pd.concat({(part, source): pd.crosstab(rows.truth, rows.guess).reindex(index=range(3), columns=range(3), fill_value=0)
                       for part in ("test", "external") for source, rows in scores[part][CHOSEN].groupby("source")})
confusion = confusion.rename(index=dict(enumerate(CLASSES)), columns=dict(enumerate(CLASSES))).rename_axis(["part", "source", "truth"])
confusion["models"] = np.where(confusion.index.get_level_values("part") == "external", FOLDS, 1)
confusion.to_csv(f"{RESULTS}/confusion_chosen.csv")


def referral(table, flagged, referred):
    truth_, guess = table.truth.to_numpy(), table.guess.to_numpy()
    everything = np.ones(len(table), bool)
    quantities = {"flagged": (flagged, everything), "referred": (referred, everything), "TB sensitivity": (flagged, truth_ == TB),
                  "TB miss rate": (~flagged, truth_ == TB), "specificity": (~flagged, truth_ != TB),
                  "accuracy of images not referred": (guess == truth_, ~referred)}
    return [{**counts(table, (~flagged & (truth_ == TB)).sum()), "quantity": name, **interval(rate(table, hit, base), patients(table, base))}
            for name, (hit, base) in quantities.items()]


def counts(table, missed):
    models = len(table) / table.row.nunique()
    return {"images": table.row.nunique(), "TB images": table.row[table.truth == TB].nunique(), "TB missed": missed / models}


def confidence_rule(table, threshold):
    referred = table.confidence.to_numpy() < threshold
    return referred | (table.guess.to_numpy() == TB), referred


def tb_thresholds(arm, target):
    table = scores["validation"][arm]
    table = table[table.source.isin(NLM) & (table.truth == TB)]
    return table.groupby("rotation").tb.agg(lambda p: np.sort(p)[::-1][int(np.ceil(target * len(p) - 1e-9)) - 1])


def workload(table, score, shares):
    caught, positives, total = np.zeros((len(shares), 2, len(WEIGHTS))), 0, 0
    for _, part in table.assign(score=score).groupby("rotation"):
        part = part.sort_values("score", ascending=False, kind="stable")
        weights, tb = WEIGHTS[:, part.row].astype(np.int32), (part.truth == TB).to_numpy()
        before = np.cumsum(weights, axis=1) - weights
        size = weights.sum(axis=1)
        for k, share in enumerate(shares):
            taken = np.clip(np.round(share * size)[:, None] - before, 0, weights)
            caught[k] += taken[:, tb].sum(axis=1), taken.sum(axis=1)
        positives, total = positives + weights[:, tb].sum(axis=1), total + size
    rows = []
    everyone = np.ones(len(table), bool)
    for share, (found_tb, flagged) in zip(shares, caught):
        with np.errstate(invalid="ignore", divide="ignore"):
            quantities = {"flagged": (flagged / total, everyone), "TB sensitivity": (found_tb / positives, table.truth == TB),
                          "TB miss rate": (1 - found_tb / positives, table.truth == TB),
                          "specificity": (1 - (flagged - found_tb) / (total - positives), table.truth != TB)}
        rows += [{"setting": share, **counts(table, positives[0] - found_tb[0]), "quantity": name, **interval(values, patients(table, base))}
                 for name, (values, base) in quantities.items()]
    return rows


def operating_points(arm, part):
    rows = []
    thresholds = {target: tb_thresholds(arm, target) for target in TARGETS}
    for name, table in subsets(part, scores[part][arm]).items():
        labelled = table.guess.to_numpy() == TB
        order = {"TB probability": table.tb.to_numpy(), "confidence": np.where(labelled, 1 + table.tb, 1 - table.confidence)}
        rules = [("confidence threshold", t, *confidence_rule(table, t)) for t in CONFIDENCE]
        for target in TARGETS:
            flagged = labelled | (table.tb.to_numpy() >= table.rotation.map(thresholds[target]).to_numpy())
            rules.append(("TB threshold, target sensitivity", target, flagged, flagged & ~labelled))
        rows += [{"configuration": arm, "set": name, "rule": rule, "setting": setting, **row}
                 for rule, setting, flagged, referred in rules for row in referral(table, flagged, referred)]
        rows += [{"configuration": arm, "set": name, "rule": f"fixed workload, {rule}", **row}
                 for rule, score in order.items() for row in workload(table, score, WORKLOADS)]
    return rows


points = pd.DataFrame([row for arm in dict.fromkeys([CHOSEN, PER_ROTATION, "original_labels", "corrected_labels"])
                       for part in ("test", "external") for row in operating_points(arm, part)])
points.to_csv(f"{RESULTS}/operating_points.csv", index=False)
thresholds = pd.DataFrame({target: tb_thresholds(CHOSEN, target) for target in TARGETS})
thresholds.to_csv(f"{RESULTS}/tb_thresholds_chosen.csv")
shown = points[(points.configuration == CHOSEN) & points.set.isin(["internal", "Montgomery + Shenzhen", "TBX11K"])]
print(shown.pivot_table(index=["set", "rule", "setting"], columns="quantity", values="value").round(3).to_string(), flush=True)


def age_groups(table):
    return {**{band: table.age_band == band for band in AGE_BANDS},
            "18 and over": table.age_band.notna() & (table.age_band != AGE_BANDS[0])}


def grouped(arm, part, kind, table, members):
    guess, truth_ = table.guess.to_numpy(), table.truth.to_numpy()
    rows = []
    for name, member in members.items():
        for metric, hit, base in (("sensitivity TB", guess == TB, truth_ == TB), ("specificity TB", guess != TB, truth_ != TB)):
            base = base & np.asarray(member)
            if base.any():
                rows.append({"configuration": arm, "set": part, "group_kind": kind, "group": name, "metric": metric,
                             "images": table.row[base].nunique(), **interval(rate(table, hit, base), patients(table, base))})
    return rows


findings = pd.read_csv(RESULTS / "findings.csv").set_index("filename").drop(columns="label")
found = findings.reindex(data.filename, fill_value=False).reset_index(drop=True)
rows = []
for arm in ARMS:
    test, external = scores["test"][arm], scores["external"][arm]
    for name, table in {**{s: test[test.source == s] for s in NLM + ["TBDB", "RSNA"]}, "Montgomery + Shenzhen": test[test.source.isin(NLM)]}.items():
        rows += grouped(arm, name, "age", table, age_groups(table))
    nlm = test[test.source.isin(NLM) & (test.truth == TB)]
    rows += grouped(arm, "Montgomery + Shenzhen", "finding", nlm, {name: found[name].to_numpy()[nlm.row] for name in found.columns})
    kinds = data.tb_type.to_numpy()[external.row]
    rows += grouped(arm, "TBX11K", "TB type", external, {kind: kinds == kind for kind in data.tb_type.dropna().unique()})
groups = pd.DataFrame(rows)
groups.to_csv(f"{RESULTS}/groups.csv", index=False)
print(groups[groups.configuration == CHOSEN].drop(columns="configuration").round(3).to_string(), flush=True)


test = scores["test"][CHOSEN]
wrong = test[(test.truth == TB) & (test.guess != TB)]
details = data.loc[wrong.row, ["filename", "source", "age_band"]].reset_index(drop=True)
details = pd.concat([details, wrong[["rotation", "guess", "confidence", "tb"]].reset_index(drop=True)], axis=1)
details["guess"] = details.guess.map(dict(enumerate(CLASSES)))
details.sort_values("tb").to_csv(f"{RESULTS}/missed_tb.csv", index=False)
print(details.groupby(["source", "guess"]).size().to_string(), flush=True)
settings = {"chosen": CHOSEN, "replicates": REPLICATES, "seed": SEED, "missed_tb_internal": len(details),
            "images_internal": int((data.fold >= 0).sum()), "images_external": int((data.role == "external").sum())}
with open(f"{RESULTS}/evaluation.json", "w") as handle:
    json.dump(settings, handle, indent=1)
print(json.dumps(settings, indent=1), flush=True)
