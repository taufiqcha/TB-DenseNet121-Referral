import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA_LIST, FOLDS, NLM, RAW, RESULTS, SEED, WORK, age_band, find
from radiograph import CACHE_SIZE, prepare, read_scan
from readings import read_all

MAPPING = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/pneumonia-challenge-dataset-mappings_2018.json"
WORKERS = os.cpu_count() or 4
SAME_IMAGE = 0.95
N_KERMANY = 1000
N_ADULT = 1000
ADULT_CLASSES = ["Lung Opacity", "No Lung Opacity / Not Normal"]
AGE_BINS = [18, 35, 50, 65, 101]
MAX_AGE = 100
cv2.setNumThreads(1)
WORK.mkdir(exist_ok=True)


manifest = pd.read_csv(WORK / "duplicate_check" / "manifest.csv", low_memory=False)
pairs = pd.read_csv(WORK / "duplicate_check" / "pairs.csv", low_memory=False)
same = pairs.loc[pairs.score >= SAME_IMAGE, ["i", "j", "score"]]
links = pd.concat([same, same.rename(columns={"i": "j", "j": "i"})], ignore_index=True)
links["source_i"] = manifest.source.to_numpy()[links.i]
links["source_j"] = manifest.source.to_numpy()[links.j]
manifest["stem"] = manifest.filename.str.rsplit(".", n=1).str[0]
manifest["age"] = pd.to_numeric(manifest.age, errors="coerce")
manifest["folder"] = manifest.path.map(os.path.dirname)


def load_mapping():
    target = WORK / "rsna_nih_mapping.json"
    if not target.exists():
        urllib.request.urlretrieve(MAPPING, target)
    with open(target) as handle:
        rows = json.load(handle)
    return {row["subset_img_id"]: row["img_id"] for row in rows}


nih_image = load_mapping()
rsna_class = pd.read_csv(find(RAW, "stage_2_detailed_class_info.csv")[0]).drop_duplicates().set_index("patientId")["class"]
rsna = manifest.source == "RSNA"
manifest.loc[rsna, "rsna_class"] = manifest.stem[rsna].map(rsna_class)
manifest.loc[rsna, "nih_image"] = manifest.stem[rsna].map(nih_image)
if manifest.loc[rsna, ["rsna_class", "nih_image"]].isna().any().any():
    raise RuntimeError(f"RSNA images without class or NIH link: {manifest.loc[rsna, ['rsna_class', 'nih_image']].isna().sum().to_dict()}")
manifest.loc[rsna, "patient"] = "NIH-" + manifest.nih_image[rsna].str.split("_").str[0]
print("RSNA images", int(rsna.sum()), "NIH patients", manifest.patient[rsna].nunique(), flush=True)


def nlm_images():
    table = manifest[manifest.source.isin(NLM)].copy()
    table["age"] = [reading["age"] for reading in read_all(table.stem)]
    table["label"] = np.where(table.stem.str.endswith("_1"), "TB", "Normal")
    return table.assign(patient=table.stem, role="base")


def tbdb_images():
    table = manifest[manifest.source == "TBDB"].copy()
    copy = links[(links.source_i == "TBDB") & (links.source_j == "RSNA")]
    copy = copy.sort_values("score", ascending=False).drop_duplicates("i").set_index("i").j
    table["label"] = np.where(table.stem.str.startswith("Normal"), "Normal", "TB")
    missing = table.index[table.label == "Normal"].difference(copy.index)
    if len(missing):
        raise RuntimeError(f"{len(missing)} Normal images without an RSNA copy")
    for column in ("age", "sex", "view", "patient", "rsna_class"):
        table[column] = manifest[column].reindex(copy.reindex(table.index)).to_numpy()
    table["rsna_row"] = copy.reindex(table.index)
    if table.rsna_row.dropna().duplicated().any() or (table.rsna_class.dropna() != "Normal").any():
        raise RuntimeError("an RSNA image is used twice or is not Normal")
    table["patient"] = table.patient.fillna(table.stem)
    return table.assign(role="base")


nlm, tbdb = nlm_images(), tbdb_images()


def kermany_patient(stem):
    person = re.match(r"person(\d+)_", stem)
    return f"KER-person{person.group(1)}" if person else "KER-" + re.match(r"((?:NORMAL2-)?IM-\d+)", stem).group(1)


def kermany_images():
    table = manifest[manifest.source == "Kermany"].copy()
    table["patient"] = table.stem.map(kermany_patient)
    size = table.patient.value_counts().sort_index().sample(frac=1, random_state=SEED)
    table = table[table.patient.isin(size.index[size.cumsum() <= N_KERMANY])].copy()
    table["label"] = np.where(table.folder.str.endswith("NORMAL"), "Normal", "Non-TB")
    return table.assign(old_label="Non-TB", role="paediatric")


kermany = kermany_images()


def strata(table):
    band = pd.cut(table.age, AGE_BINS, right=False).astype(str)
    return table["view"].astype(str) + "|" + table.sex.astype(str) + "|" + band


def adults(table):
    return table[table.age.between(AGE_BINS[0], MAX_AGE)]


def quotas(reference, total):
    exact = strata(reference).value_counts(normalize=True).sort_index() * total
    floor = np.floor(exact).astype(int)
    extra = (exact - floor).sort_values(ascending=False, kind="stable").index[:total - floor.sum()]
    floor[extra] += 1
    return floor


def adult_pool():
    foreign = manifest[manifest.source.ne("RSNA")].group.unique()
    pool = adults(manifest[rsna & ~manifest.group.isin(foreign)])
    pool = pool[pool.rsna_class.isin(ADULT_CLASSES)].sample(frac=1, random_state=SEED)
    common = pool.rsna_class.ne(ADULT_CLASSES[0]) * 2 + pool["view"].ne("PA")
    return pool.loc[common.sort_values(kind="stable").index].drop_duplicates("patient")


def matched_sample(pool, reference):
    key = strata(pool)
    available = key.value_counts()
    for total in range(N_ADULT, 0, -1):
        quota = quotas(reference, total)
        if (quota <= available.reindex(quota.index, fill_value=0)).all():
            return pd.concat([pool[key == stratum].head(n) for stratum, n in quota.items()])
    raise RuntimeError("no matched sample")


def adult_images():
    pool, reference = adult_pool(), adults(tbdb[tbdb.label == "Normal"])
    parts = [matched_sample(pool[pool.rsna_class == name], reference) for name in ADULT_CLASSES]
    for name, part in zip(ADULT_CLASSES, parts):
        print(name, "available", int((pool.rsna_class == name).sum()), "wanted", N_ADULT, "matched", len(part), flush=True)
    return pd.concat(parts).assign(label="Non-TB", role="adult")


adult = adult_images()


TBX_LABEL = {"health": "Normal", "sick": "Non-TB", "tb": "TB"}
TBX_TYPE = {"ActiveTuberculosis": "active", "ObsoletePulmonaryTuberculosis": "latent", "PulmonaryTuberculosis": "uncertain"}


def tbx_boxes():
    with open(find(RAW, "TBX11K_trainval.json")[0]) as handle:
        data = json.load(handle)
    images = {row["id"]: os.path.basename(row["file_name"]) for row in data["images"]}
    types = {row["id"]: TBX_TYPE[row["name"]] for row in data["categories"]}
    return pd.DataFrame([{"filename": images[row["image_id"]], "type": types[row["category_id"]],
                          **dict(zip(("x", "y", "w", "h"), row["bbox"]))} for row in data["annotations"]])


def first_of_same(table):
    keep = pd.Series(True, index=table.index)
    for a, b in zip(links.i, links.j):
        if a < b and a in keep.index and b in keep.index:
            keep[b] = False
            keep[a] = keep[a] and table.label[a] == table.label[b]
    return table[keep]


def external_images(boxes):
    table = manifest[(manifest.source == "TBX11K") & manifest.folder.map(os.path.basename).isin(TBX_LABEL)].copy()
    table["label"] = table.folder.map(os.path.basename).map(TBX_LABEL)
    foreign = manifest[~manifest.source.isin(["TBX11K", "TBX_extra"])].group.unique()
    clean = table[~table.group.isin(foreign)]
    single = first_of_same(clean).copy()
    print("TBX11K labelled", len(table), "without copies elsewhere", len(clean), "single", len(single), flush=True)
    types = boxes.groupby("filename").type.agg(lambda t: "+".join(sorted(set(t))))
    single["tb_type"] = single.filename.map(types)
    return single.assign(patient="TBX-" + single.stem, role="external")


boxes = tbx_boxes()
external = external_images(boxes)
boxes.to_csv(WORK / "tbx_boxes.csv", index=False)


def units(table):
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for patient, group in zip(table.patient, table.group):
        parent[root(f"p{patient}")] = root(f"g{group}")
    return [root(f"p{patient}") for patient in table.patient]


def assign_folds(table):
    mixed = table.sample(frac=1, random_state=SEED)
    key = mixed.source + "|" + mixed.role + "|" + mixed.label
    fold = pd.Series(-1, index=mixed.index)
    for k, (_, test) in enumerate(StratifiedGroupKFold(FOLDS).split(mixed, key, mixed.unit)):
        fold.iloc[test] = k
    return fold.reindex(table.index)


internal = first_of_same(pd.concat([nlm, tbdb, kermany, adult]).sort_index()).copy()
internal["unit"] = units(internal)
internal["fold"] = assign_folds(internal)
external["unit"], external["fold"] = external.patient, -1
COLUMNS = ["path", "filename", "source", "role", "label", "old_label", "fold", "unit", "patient", "group", "age_band",
           "rsna_class", "tb_type", "rsna_row", "height", "width"]
data = pd.concat([internal, external])
data["old_label"] = data.old_label.fillna(data.label)
data.loc[~data.age.between(0, MAX_AGE), "age"] = np.nan
data["age_band"] = age_band(data.age)
data = data[COLUMNS].rename_axis("manifest_row").reset_index()
if data[data.fold >= 0].groupby("unit").fold.nunique().max() != 1:
    raise RuntimeError("a unit straddles folds")
print(pd.crosstab([data.source, data.role], data.label, margins=True).to_string(), flush=True)
print(pd.crosstab([data.source, data.role, data.label], data.fold).to_string(), flush=True)
print(pd.crosstab([data.source, data.role, data.label], data.age_band).to_string(), flush=True)
print(data.tb_type.value_counts().to_string(), flush=True)


def load_prepared(path):
    return prepare(read_scan(RAW / path)[0])


def build_cache(paths, target):
    cache = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint8, shape=(len(paths), CACHE_SIZE, CACHE_SIZE))
    trims = np.zeros((len(paths), 4))

    def work(k):
        cache[k], trims[k] = load_prepared(paths[k])

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, range(len(paths))))
    cache.flush()
    return cache, trims


cache, trims = build_cache(data.path.tolist(), WORK / f"images_{CACHE_SIZE}.npy")
data[["trim_left", "trim_top", "trim_right", "trim_bottom"]] = trims.round(4)
data.to_csv(DATA_LIST, index=False)


def pipeline_difference(n=200):
    rows = data[data.rsna_row.notna()].sample(min(n, int(data.rsna_row.notna().sum())), random_state=SEED)
    original = [load_prepared(manifest.path[int(r)])[0].astype(float) for r in rows.rsna_row]
    return pd.Series([np.abs(cache[k] - o).mean() for k, o in zip(rows.index, original)], name="mean grey-level difference")


difference = pipeline_difference()
print(difference.describe().round(2).to_string(), flush=True)
print((data[["trim_left", "trim_top"]].gt(0.01).any(axis=1) | data[["trim_right", "trim_bottom"]].lt(0.99).any(axis=1))
      .groupby([data.source, data.label]).mean().round(3).to_string(), flush=True)


summary = {
    "images": data.groupby(["source", "role", "label"]).size().rename("n").reset_index().to_dict("records"),
    "patients_or_units_internal": int(data[data.fold >= 0].unit.nunique()),
    "old_label_changed": int((data.label != data.old_label).sum()),
    "removed_repeats_internal": int(len(nlm) + len(tbdb) + len(kermany) + len(adult) - len(internal)),
    "grey_level_difference_to_rsna_median": round(float(difference.median()), 3),
    "settings": {"SEED": SEED, "SIZE": CACHE_SIZE, "FOLDS": FOLDS, "SAME_IMAGE": SAME_IMAGE, "N_KERMANY": N_KERMANY,
                 "N_ADULT": N_ADULT, "AGE_BINS": AGE_BINS},
}
with open(RESULTS / "data_summary.json", "w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=1), flush=True)
