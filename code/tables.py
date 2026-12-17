from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from common import AGE_BANDS, CHOSEN, RESULTS

NUMBERED = {"original_labels": "1 Original labels", "corrected_labels": "2 Corrected labels", "adult_added": "3 + Adult Non-TB images",
            "fine_tuned": "4 + Fine-tuning", "weighted": "5 + Class weights", "adults_only": "6 Adults only",
            "weighted_densenet169": "7 DenseNet169", "weighted_resnet50": "8 ResNet50", "weighted_mobilenetv2": "9 MobileNetV2",
            "weighted_448": "10 448 x 448 pixels", "chosen_per_rotation": "Per-rotation selection"}
NLM_SET = "Montgomery + Shenzhen"
SETS = ["internal", "internal without added adults", NLM_SET, "Montgomery", "Shenzhen", "TBDB", "Kermany", "RSNA", "TBX11K"]
SOURCES = ["Montgomery", "Shenzhen", "TBDB", "Kermany", "RSNA"]
PERFORMANCE = ["accuracy", "sensitivity TB", "specificity TB", "recall Normal", "recall Non-TB", "AUC TB vs Normal", "AUC TB vs rest"]
TABLE_3 = [(s, m) for s in (NLM_SET, "TBX11K") for m in ("sensitivity TB", "specificity TB", "AUC TB vs Normal")][:5]
TABLE_S1 = [("internal", "accuracy"), ("internal", "sensitivity TB"), (NLM_SET, "accuracy"), ("TBX11K", "accuracy"), ("TBX11K", "AUC TB vs rest")]
CONFIDENCE, THRESHOLD, WORKLOAD = "confidence threshold", "TB threshold, target sensitivity", "fixed workload, TB probability"
PER_SOURCE = [(CONFIDENCE, 0.0), (CONFIDENCE, 0.7), (CONFIDENCE, 0.9), (THRESHOLD, 0.9), (THRESHOLD, 0.95)]


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def rounded(value):
    return str(Decimal(str(round(float(value), 9))).quantize(Decimal("0.001"), ROUND_HALF_UP))


def estimate(row):
    return f"{rounded(row.value)} ({rounded(row.low)}-{rounded(row.high)})"


def lookup(table, keys, show):
    return {key: show(row) for key, row in zip(table[keys].itertuples(index=False, name=None), table.itertuples())}


def configurations(metrics, columns):
    values = lookup(metrics, ["configuration", "set", "metric"], estimate)
    return pd.DataFrame({f"{s}, {m}": [values[c, s, m] for c in NUMBERED] for s, m in columns}, index=list(NUMBERED.values()))


def table_3(metrics):
    table = configurations(metrics, TABLE_3)
    mean = read("selection").set_index("configuration").mean_auc
    table.insert(0, "validation AUC", [rounded(mean[c]) if c in mean else "-" for c in NUMBERED])
    return table


def table_4(metrics, points):
    values = lookup(metrics[metrics.configuration == CHOSEN], ["set", "metric"], estimate)
    table = pd.DataFrame({m: [values.get((s, m), "-") for s in SETS] for m in PERFORMANCE}, index=SETS)
    table.insert(0, "images", points.drop_duplicates("set").set_index("set").images.reindex(SETS).to_numpy())
    return table


def table_5(groups):
    age = groups[(groups.group_kind == "age") & groups.set.ne(NLM_SET)]
    values = lookup(age, ["group", "set", "metric"], lambda row: f"{estimate(row)}, n={row.images}")
    columns = [(s, m) for s in ("Montgomery", "Shenzhen") for m in ("sensitivity TB", "specificity TB")] + [("TBDB", "specificity TB"), ("RSNA", "specificity TB")]
    bands = [*AGE_BANDS, "18 and over"]
    return pd.DataFrame({f"{s}, {m}": [values.get((b, s, m), "-") for b in bands] for s, m in columns}, index=bands)


def tb_types(groups):
    rows = groups[groups.group_kind == "TB type"]
    return pd.DataFrame({"n": rows.images.to_numpy(), "sensitivity TB": [estimate(r) for r in rows.itertuples()]}, index=rows.group)


def finding_groups():
    rows = read("findings_corrected")
    rows = rows[rows.images > 0].rename(columns={"sensitivity": "value"})
    return pd.DataFrame({"detected/n": [f"{r.detected}/{r.images}" for r in rows.itertuples()],
                         "sensitivity TB": [estimate(r) for r in rows.itertuples()]}, index=rows.finding)


def table_6(points):
    share = lookup(points, ["rule", "setting", "set", "quantity"], lambda row: rounded(row.value))
    full = lookup(points, ["rule", "setting", "set", "quantity"], estimate)
    settings = [pair for rule in (CONFIDENCE, THRESHOLD, WORKLOAD)
                for pair in points[points.rule == rule][["rule", "setting"]].drop_duplicates().itertuples(index=False, name=None)]
    columns = {}
    for name in ("internal", NLM_SET, "TBX11K"):
        columns[f"{name}, F"] = [share[(*pair, name, "flagged")] for pair in settings]
        columns[f"{name}, sensitivity TB"] = [full[(*pair, name, "TB sensitivity")] for pair in settings]
    sources = {s: [share[(*pair, s, "flagged")] for pair in PER_SOURCE] for s in SOURCES}
    return (pd.DataFrame(columns, index=[f"{rule}, {setting}" for rule, setting in settings]),
            pd.DataFrame(sources, index=[f"{rule}, {setting}" for rule, setting in PER_SOURCE]))


def main():
    metrics, groups, points = read("metrics"), read("groups"), read("operating_points")
    groups, points = groups[groups.configuration == CHOSEN], points[points.configuration == CHOSEN]
    operating, sources = table_6(points)
    tables = {"Table 3": table_3(metrics), "Table 4": table_4(metrics, points), "Table 5, age": table_5(groups),
              "Table 5, TB type": tb_types(groups), "Table 5, finding": finding_groups(), "Table 6": operating,
              "Table 6, F per source": sources, "Table S1": configurations(metrics, TABLE_S1)}
    text = "\n\n".join(f"{name}\n{table.rename_axis(None).to_csv(sep='|', lineterminator=chr(10)).strip()}" for name, table in tables.items())
    (RESULTS / "tables.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
