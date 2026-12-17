import hashlib
import json
import math
import multiprocessing as mp
import os
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import matplotlib
import numpy as np
import pandas as pd

from common import NLM, RAW, RESULTS, SEED, WORK
from radiograph import PERCENTILES, read_scan, stretch, trim

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = WORK / "duplicate_check"
REPORT = RESULTS / "duplicate_check"
WORKERS = os.cpu_count() or 4
SIZE = 256
INDEX_SIZE = 48
ALIGN_SIZE = 128
TOP_K = 5
CAND_MIN = 0.35
CAND_SURE = 0.80
MAX_CANDIDATES = 15
FOCUS_TOP = 5
TBDB_NLM_NORMAL = 406
DUP_MIN = 0.80
REVIEW_MIN = 0.60
MAX_LOG_SCALE = math.log(1.8)
MIN_OVERLAP = 0.5
MAX_UNREADABLE = 0.05
RECALL_PER_SOURCE = 40
VIEWS = [(0, 0, 1, 1), (.04, .04, .96, .96), (.08, .08, .92, .92), (0, 0, 1, .88), (0, .08, 1, 1),
         (.08, 0, 1, 1), (0, 0, .92, 1), (.08, 0, 1, .92), (0, 0, .92, .92), (.08, .08, 1, 1), (0, .08, .92, 1)]
REQUIRED = {"RSNA": 26684, "TBX11K": 11200, "Kermany": 5856, "TBDB": 4200, "Shenzhen": 662, "Montgomery": 138}
cv2.setNumThreads(1)
OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)


EXTENSIONS = (".png", ".jpg", ".jpeg", ".dcm")
SKIP = re.compile(r"mask|annotation|segmentation|stage_2_test|__macosx|chest_xray/chest_xray/", re.I)


def source_of(path):
    name, low = os.path.basename(path), path.lower()
    if "tbx11k" in low or "tbx-11" in low:
        return "TBX_extra" if "/extra/" in low else "TBX11K"
    if name.startswith("CHNCXR_"):
        return "Shenzhen"
    if name.startswith("MCUCXR_"):
        return "Montgomery"
    if re.match(r"(Normal|Tuberculosis)-\d+\.png$", name):
        return "TBDB"
    if "rsna" in low:
        return "RSNA"
    if re.match(r"(\d{8}_)?(person\d+_|(NORMAL2?-)?IM-\d)", name):
        return "Kermany"
    return "unknown"


def list_images(root):
    rows = []
    for folder, _, files in os.walk(root):
        for name in files:
            path = os.path.join(folder, name)
            if name.lower().endswith(EXTENSIONS) and not name.startswith(".") \
                    and not SKIP.search(os.path.relpath(path, root)):
                rows.append({"path": path, "filename": name, "source": source_of(os.path.relpath(path, root))})
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


def check_sources(files):
    count = files.source.value_counts()
    short = {s: int(count.get(s, 0)) for s, n in REQUIRED.items() if count.get(s, 0) < n}
    if short:
        raise RuntimeError(f"fewer images than expected: {short}")


files = list_images(RAW)
print(files.source.value_counts().to_string(), flush=True)
check_sources(files)
print(files[files.source == "unknown"].path.head(10).to_string(), flush=True)


def tags(scan):
    if scan is None:
        return {}
    return {"age": str(scan.get("PatientAge", "")), "sex": str(scan.get("PatientSex", "")),
            "view": str(scan.get("ViewPosition", "")), "patient": str(scan.get("PatientID", ""))}


def normalise(img):
    small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(small, PERCENTILES)
    if hi <= lo:
        raise ValueError("constant image")
    inner, _ = trim(img, stretch(small))
    return (stretch(cv2.resize(inner, (SIZE, SIZE), interpolation=cv2.INTER_AREA)) * 255).astype(np.uint8)


def load(path):
    try:
        img, scan = read_scan(path)
        with open(path, "rb") as handle:
            md5 = hashlib.md5(handle.read()).hexdigest()
        return normalise(img), {"height": img.shape[0], "width": img.shape[1], "md5": md5, "error": None, **tags(scan)}
    except Exception as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"}


def load_all(files):
    with ThreadPoolExecutor(WORKERS) as pool:
        loaded = list(pool.map(load, files.path))
    table = pd.concat([files, pd.DataFrame([meta for _, meta in loaded])], axis=1)
    failed = table.error.notna()
    share = failed.groupby(table.source).mean()
    if (share > MAX_UNREADABLE).any():
        raise RuntimeError(f"unreadable share {share.to_dict()}, first error {table.error.dropna().iloc[0]}")
    images = np.stack([img for img, _ in loaded if img is not None])
    return table[~failed].drop(columns="error").reset_index(drop=True), images, table[failed]


df, G, unreadable = load_all(files)
unreadable[["path", "source", "error"]].to_csv(f"{OUT}/unreadable.csv", index=False)
print("read", len(df), "unreadable", len(unreadable), flush=True)


def detail(img, fine, coarse):
    x = img.astype(np.float32)
    x = cv2.GaussianBlur(x, (0, 0), fine) - cv2.GaussianBlur(x, (0, 0), coarse)
    x /= cv2.sqrt(cv2.GaussianBlur(x * x, (0, 0), coarse * 2)) + 2.0
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def signature(img, view):
    x0, y0, x1, y1 = (round(v * SIZE) for v in view)
    small = cv2.resize(img[y0:y1, x0:x1], (INDEX_SIZE, INDEX_SIZE), interpolation=cv2.INTER_AREA)
    return detail(small, 1.0, 4.0).ravel()


def signatures(images, view):
    with ThreadPoolExecutor(WORKERS) as pool:
        return np.stack(list(pool.map(lambda img: signature(img, view), images))).astype(np.float32)


def best_view(query_sets, index):
    sims = np.stack([q @ index.T for q in query_sets])
    view = sims.argmax(axis=0)
    return np.take_along_axis(sims, view[None], axis=0)[0], view


def kth_best(sim, k):
    if sim.shape[1] < k:
        return np.full(len(sim), -1.0, np.float32)
    return -np.partition(-sim, k - 1, axis=1)[:, k - 1]


def cutoff(sim):
    wanted = np.minimum(kth_best(sim, TOP_K), CAND_SURE)
    return np.maximum(np.maximum(wanted, kth_best(sim, MAX_CANDIDATES)), CAND_MIN)


def search(query_sets, index):
    found, crowd = [], []
    for start in range(0, len(index), 512):
        sim, view = best_view([q[start:start + 512] for q in query_sets], index)
        rows = np.arange(len(sim))
        sim[rows, rows + start] = -1
        crowd.extend((sim >= CAND_SURE).sum(axis=1).tolist())
        for r, c in zip(*np.nonzero(sim >= cutoff(sim)[:, None])):
            found.append((int(start + r), int(c), float(sim[r, c]), int(view[r, c])))
    return found, crowd


def focus_search(query_sets, source):
    queries = np.flatnonzero(source.isin(NLM))
    targets = np.flatnonzero(source == "TBDB")
    if not len(queries) or not len(targets):
        return []
    sim, view = best_view([q[queries] for q in query_sets], query_sets[0][targets])
    keep = sim >= kth_best(sim, FOCUS_TOP)[:, None]
    return [(int(queries[r]), int(targets[c]), float(sim[r, c]), int(view[r, c])) for r, c in zip(*np.nonzero(keep))]


def candidate_pairs(found, md5):
    best = {}
    for query, match, sim, view in found:
        key = (min(query, match), max(query, match))
        if key not in best or sim > best[key][0]:
            best[key] = (sim, query, match, view)
    for members in pd.Series(md5).groupby(md5).indices.values():
        for other in members[1:]:
            best.setdefault((int(members[0]), int(other)), (1.0, int(members[0]), int(other), 0))
    return [best[key] for key in sorted(best)]


QUERY = [signatures(G, view) for view in VIEWS]
found, df["crowd"] = search(QUERY, QUERY[0])
candidates = candidate_pairs(found + focus_search(QUERY, df.source), df.md5.to_numpy())
print("candidate pairs", len(candidates), flush=True)
print(df.groupby("source").crowd.describe().round(1).to_string(), flush=True)


def initial_warp(view, size):
    x0, y0, x1, y1 = view
    sx, sy = 1 / (x1 - x0), 1 / (y1 - y0)
    return np.array([[sx, 0, -x0 * size * sx], [0, sy, -y0 * size * sy]], np.float32)


def shrink(img):
    small = cv2.resize(img, (ALIGN_SIZE, ALIGN_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), 1).astype(np.float32) / 255


def refine(a, b, warp):
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
    try:
        return cv2.findTransformECC(shrink(a), shrink(b), warp.copy(), cv2.MOTION_AFFINE, criteria, None, 3)[1]
    except cv2.error:
        return warp


def overlap_box(warp):
    inside = cv2.warpAffine(np.ones((SIZE, SIZE), np.uint8), warp, (SIZE, SIZE),
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    ys, xs = np.flatnonzero(inside.mean(axis=1) > 0.4), np.flatnonzero(inside.mean(axis=0) > 0.4)
    if not len(ys) or not len(xs):
        return None
    margin = 5
    return xs[0] + margin, ys[0] + margin, xs[-1] + 1 - margin, ys[-1] + 1 - margin


def aligned_score(a, b, warp):
    if abs(math.log(max(abs(np.linalg.det(warp[:, :2])), 1e-6))) > 2 * MAX_LOG_SCALE:
        return 0.0
    full = warp.copy()
    full[:, 2] *= SIZE / ALIGN_SIZE
    box = overlap_box(full)
    if box is None or (box[2] - box[0]) * (box[3] - box[1]) < MIN_OVERLAP * SIZE * SIZE:
        return 0.0
    moved = cv2.warpAffine(b, full, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    x0, y0, x1, y1 = box
    return float((detail(a[y0:y1, x0:x1], 1.5, 8) * detail(moved[y0:y1, x0:x1], 1.5, 8)).sum())


def pair_score(a, b, view):
    start = initial_warp(view, ALIGN_SIZE)
    first = aligned_score(a, b, start)
    return first if first > 0.95 else max(first, aligned_score(a, b, refine(a, b, start)))


def verify(candidate):
    _, query, match, view = candidate
    return 1.0 if MD5[query] == MD5[match] else pair_score(G[query], G[match], VIEWS[view])


def verify_all(items):
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("fork")) as pool:
        return list(pool.map(verify, items, chunksize=64))


MD5 = df.md5.to_numpy()
pairs = pd.DataFrame(candidates, columns=["stage1", "i", "j", "view"])
pairs["score"] = verify_all(candidates)
for side in "ij":
    pairs[f"source_{side}"] = df.source.to_numpy()[pairs[side]]
    pairs[f"file_{side}"] = df.filename.to_numpy()[pairs[side]]
pairs["duplicate"] = pairs.score >= DUP_MIN
pairs = pairs.sort_values("score", ascending=False).reset_index(drop=True)
pairs[pairs.score >= REVIEW_MIN].to_csv(f"{OUT}/pairs.csv", index=False)
pairs[["i", "j", "stage1", "score"]].round(4).to_csv(f"{OUT}/pairs_all.csv.gz", index=False)
print("duplicate pairs", int(pairs.duplicate.sum()), flush=True)


def connected_groups(n, links):
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = root(a), root(b)
        parent[max(ra, rb)] = min(ra, rb)
    return [root(x) for x in range(n)]


def weakest_link(members):
    scores = [max(pair_score(G[a], G[b], view) for view in VIEWS)
              for k, a in enumerate(members) for b in members[k + 1:]]
    return min(scores)


def images_shared(links, df):
    shared = {}
    for a, b in links:
        for x, y in ((a, b), (b, a)):
            shared.setdefault(f"{df.source[x]} images with a copy in {df.source[y]}", set()).add(x)
    return {key: len(value) for key, value in sorted(shared.items())}


def tbdb_part(name):
    label, number = re.match(r"(\w+)-(\d+)", name).groups()
    if label == "Tuberculosis":
        return "Tuberculosis"
    return f"Normal 1-{TBDB_NLM_NORMAL}" if int(number) <= TBDB_NLM_NORMAL else f"Normal {TBDB_NLM_NORMAL + 1}-3500"


def tbdb_origin(links, df):
    copies = {}
    for a, b in links:
        for x, y in ((a, b), (b, a)):
            if df.source[x] == "TBDB":
                copies.setdefault(x, set()).add(df.source[y])
    tbdb = df[df.source == "TBDB"]
    table = pd.DataFrame({"part": tbdb.filename.map(tbdb_part),
                          "RSNA": [("RSNA" in copies.get(x, ())) for x in tbdb.index],
                          "NLM": [bool(set(NLM) & copies.get(x, set())) for x in tbdb.index]})
    return table.groupby("part").agg(images=("RSNA", "size"), copy_in_RSNA=("RSNA", "sum"), copy_in_NLM=("NLM", "sum"))


links = pairs.loc[pairs.duplicate, ["i", "j"]].to_numpy().tolist()
origin = tbdb_origin(links, df)
origin.to_csv(f"{REPORT}/tbdb_origin.csv")
print(origin.to_string(), flush=True)
df["group"] = connected_groups(len(df), links)
df["group_size"] = df.groupby("group").group.transform("size")
large = [(g, list(m)) for g, m in df.groupby("group").indices.items() if len(m) > 2]
review = pd.DataFrame([{"group": g, "size": len(m), "weakest": weakest_link(m[:20]),
                        "files": " | ".join(df.filename[m[:20]])} for g, m in large],
                      columns=["group", "size", "weakest", "files"])
review[review.weakest < DUP_MIN].sort_values("weakest").to_csv(f"{OUT}/groups_to_review.csv", index=False)
df.assign(path=[os.path.relpath(p, RAW) for p in df.path]).to_csv(f"{OUT}/manifest.csv", index=False)


VARIANTS = {"unchanged": lambda x: x, "mirrored": lambda x: x[:, ::-1].copy(), "inverted": lambda x: 255 - x,
            "mirrored and inverted": lambda x: 255 - x[:, ::-1]}


def variant_rows(variant, queries, targets):
    images = [VARIANTS[variant](G[q]) for q in queries]
    sim, view = best_view([signatures(images, v) for v in VIEWS], QUERY[0][targets])
    keep = sim >= kth_best(sim, FOCUS_TOP)[:, None]
    return [{"variant": variant, "file_i": df.filename[queries[r]], "file_j": df.filename[targets[c]],
             "score": pair_score(images[r], G[targets[c]], VIEWS[view[r, c]])} for r, c in zip(*np.nonzero(keep))]


NLM_ROWS = np.flatnonzero(df.source.isin(NLM))
TBDB_ROWS = np.flatnonzero(df.source == "TBDB")
variants = pd.DataFrame([row for name in VARIANTS for row in variant_rows(name, NLM_ROWS, TBDB_ROWS)])
variants.sort_values("score", ascending=False).round(4).to_csv(f"{REPORT}/nlm_tbdb_variants.csv", index=False)
variant_table = variants.groupby("variant", sort=False).score.agg(
    pairs="size", highest="max", copies=lambda x: int((x >= DUP_MIN).sum()))
print(variant_table.round(3).to_string(), flush=True)


def crop(img, left, top, right, bottom):
    h, w = img.shape
    return img[round(top * h):round((1 - bottom) * h), round(left * w):round((1 - right) * w)]


def jpeg(img, quality):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_GRAYSCALE)


def gamma(img, power):
    return (255 * (img / 255.0) ** power).astype(np.uint8)


def border(img, share):
    n = round(share * img.shape[0])
    return cv2.copyMakeBorder(img, n, n, n, n, cv2.BORDER_CONSTANT, value=0)


CHANGES = {
    "resize to 128": lambda x: cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA),
    "JPEG quality 20": lambda x: jpeg(x, 20),
    "gamma 2": lambda x: gamma(x, 2.0),
    "CLAHE": lambda x: cv2.createCLAHE(3.0, (8, 8)).apply(x),
    "crop 3% and CLAHE": lambda x: cv2.createCLAHE(3.0, (8, 8)).apply(crop(x, .03, .03, .03, .03)),
    **{f"crop {p}% per side": (lambda x, s=p / 100: crop(x, s, s, s, s)) for p in (2, 4, 6, 8, 10)},
    "bottom 15% removed": lambda x: crop(x, 0, 0, 0, .15),
    "left 8% removed": lambda x: crop(x, .08, 0, 0, 0),
    "right 8% removed": lambda x: crop(x, 0, 0, .08, 0),
    "left and bottom 8% removed": lambda x: crop(x, .08, 0, 0, .08),
    "right and bottom 8% removed": lambda x: crop(x, 0, 0, .08, .08),
    "left and top 6% removed": lambda x: crop(x, .06, .06, 0, 0),
    "right and top 5%, left 3% removed": lambda x: crop(x, .03, .05, .05, 0),
    "black border 5%": lambda x: border(x, .05),
}


def detect(original, change):
    copy = normalise(CHANGES[change](G[original]).astype(np.float32))
    forward, view_f = best_view([signature(copy, v)[None] for v in VIEWS], QUERY[0])
    back, view_b = best_view([q[original][None] for q in QUERY], signature(copy, VIEWS[0])[None])
    own, _ = best_view([q[original][None] for q in QUERY], QUERY[0])
    others = GROUP != GROUP[original]
    cut_forward, cut_back = cutoff(forward[:, others])[0], cutoff(own[:, others])[0]
    hits = []
    if forward[0, original] >= cut_forward:
        hits.append((forward[0, original], copy, G[original], view_f[0, original]))
    if back[0, 0] >= cut_back:
        hits.append((back[0, 0], G[original], copy, view_b[0, 0]))
    if not hits:
        return False
    _, a, b, view = max(hits, key=lambda h: h[0])
    return pair_score(a, b, VIEWS[view]) >= DUP_MIN


def detection_rate(df):
    rng = np.random.default_rng(SEED)
    picks = [(s, int(i)) for s, idx in df.groupby("source").indices.items()
             for i in rng.choice(idx, min(RECALL_PER_SOURCE, len(idx)), replace=False)]
    rows = [{"source": s, "change": c, "found": detect(i, c)} for c in CHANGES for s, i in picks]
    return pd.DataFrame(rows).pivot_table(index="change", columns="source", values="found", aggfunc="mean",
                                          margins=True, margins_name="all", sort=False)


GROUP = df.group.to_numpy()
recall = detection_rate(df)
recall.round(3).to_csv(f"{REPORT}/detection_rate.csv")
print(recall.round(3).to_string(), flush=True)


summary = {
    "images_read": df.source.value_counts().to_dict(),
    "unreadable": unreadable.source.value_counts().to_dict(),
    "total_read": len(df),
    "unique_groups": int(df.group.nunique()),
    "images_in_groups_of_two_or_more": df[df.group_size > 1].source.value_counts().to_dict(),
    "images_with_direct_copy": images_shared(links, df),
    "tbdb_origin": origin.astype(int).to_dict("index"),
    "nlm_tbdb_variants": variant_table.round(4).to_dict("index"),
    "largest_group": int(df.group_size.max()),
    "groups_of_three_or_more": len(large),
    "groups_to_review": int((review.weakest < DUP_MIN).sum()),
    "pairs_to_review": int(pairs.score.between(REVIEW_MIN, DUP_MIN, inclusive="left").sum()),
    "detection_rate_all_sources": recall["all"].round(3).to_dict(),
    "settings": {"TOP_K": TOP_K, "CAND_MIN": CAND_MIN, "CAND_SURE": CAND_SURE,
                 "MAX_CANDIDATES": MAX_CANDIDATES, "FOCUS_TOP": FOCUS_TOP, "DUP_MIN": DUP_MIN,
                 "REVIEW_MIN": REVIEW_MIN, "SEED": SEED},
}
with open(f"{REPORT}/summary.json", "w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2), flush=True)


def histogram(scores, path):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(scores, bins=np.linspace(-0.2, 1, 121), color="#2a78d6")
    ax.axvline(DUP_MIN, color="black", lw=1, ls="--")
    ax.set(xlabel="Correlation after alignment", ylabel="Candidate pairs", yscale="log")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sheet(selection, path):
    if not len(selection):
        return
    fig, axes = plt.subplots(len(selection), 2, figsize=(5, 2.6 * len(selection)), squeeze=False)
    for row, pair in zip(axes, selection.itertuples()):
        for ax, index, source, name in ((row[0], pair.i, pair.source_i, pair.file_i),
                                        (row[1], pair.j, pair.source_j, pair.file_j)):
            ax.imshow(G[index], cmap="gray")
            ax.axis("off")
            ax.set_title(f"{source} {name[:24]}  {pair.score:.2f}", fontsize=6)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


duplicates = pairs[pairs.duplicate]
histogram(pairs.score, f"{OUT}/score_histogram.png")
sheet(duplicates.tail(12), f"{OUT}/sheet_just_above.png")
sheet(pairs[~pairs.duplicate].head(12), f"{OUT}/sheet_just_below.png")
sheet(duplicates.sample(min(12, len(duplicates)), random_state=SEED), f"{OUT}/sheet_random_duplicates.png")
nlm_tbdb = pairs[(pairs.source_i.isin(NLM) & (pairs.source_j == "TBDB"))
                 | (pairs.source_j.isin(NLM) & (pairs.source_i == "TBDB"))]
sheet(nlm_tbdb.head(12), f"{OUT}/sheet_nlm_tbdb_best.png")
