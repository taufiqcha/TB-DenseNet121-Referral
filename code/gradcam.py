import json
import os

import cv2
import keras
import numpy as np
import pandas as pd

from cam import SIZE, grad_cam, model_input, overlay, shrink
from common import CHOSEN, FOLDS, MODELS, RAW, RESULTS, TB, WORK, find, read_data_list

OUT = WORK / "gradcam_examples"
BATCH = 16
EXAMPLES = 3


def image_sizes():
    with open(find(RAW, "TBX11K_trainval.json")[0]) as handle:
        data = json.load(handle)
    return {os.path.basename(row["file_name"]): (row["width"], row["height"]) for row in data["images"]}


def box_masks(images, boxes, sizes):
    masks = np.zeros((len(images), SIZE, SIZE), bool)
    for k, row in enumerate(images.itertuples()):
        width, height = sizes[row.filename]
        span_x, span_y = row.trim_right - row.trim_left, row.trim_bottom - row.trim_top
        for box in boxes[boxes.filename == row.filename].itertuples():
            x0 = (box.x / width - row.trim_left) / span_x * SIZE
            y0 = (box.y / height - row.trim_top) / span_y * SIZE
            x1 = ((box.x + box.w) / width - row.trim_left) / span_x * SIZE
            y1 = ((box.y + box.h) / height - row.trim_top) / span_y * SIZE
            x0, y0 = int(np.clip(np.floor(x0), 0, SIZE)), int(np.clip(np.floor(y0), 0, SIZE))
            x1, y1 = int(np.clip(np.ceil(x1), 0, SIZE)), int(np.clip(np.ceil(y1), 0, SIZE))
            masks[k, y0:y1, x0:x1] = True
    return masks


def scores(maps, masks):
    total = maps.reshape(len(maps), -1).sum(axis=1)
    inside = (maps * masks).reshape(len(maps), -1).sum(axis=1)
    peak = maps.reshape(len(maps), -1).argmax(axis=1)
    hit = masks.reshape(len(masks), -1)[np.arange(len(masks)), peak].astype(float)
    empty = total <= 0
    hit[empty] = np.nan
    share = np.where(empty, np.nan, inside / np.maximum(total, 1e-12))
    return hit, share


def outlined(cached, cam, mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(overlay(shrink(cached), cam), contours, -1, (255, 255, 255), 1)


OUT.mkdir(parents=True, exist_ok=True)
data = read_data_list()
cache = np.load(WORK / "images_512.npy", mmap_mode="r")
boxes = pd.read_csv(WORK / "tbx_boxes.csv")
images = data[(data.role == "external") & (data.label == "TB")].copy()
images = images[images.filename.isin(boxes.filename)]
masks = box_masks(images, boxes, image_sizes())
images["box_share"] = masks.reshape(len(masks), -1).mean(axis=1)
print("TB images", len(images), "with boxes", int((images.box_share > 0).sum()), flush=True)


rows = images.index.to_numpy()
results = []
examples = []
for fold in range(FOLDS):
    model = keras.models.load_model(MODELS / f"model_{CHOSEN}_{fold}.keras", compile=False)
    for start in range(0, len(rows), BATCH):
        part = slice(start, start + BATCH)
        grays = np.stack([shrink(cache[r]) for r in rows[part]])
        maps, logits = grad_cam(model, model_input(grays))
        hit, share = scores(maps, masks[part])
        results.append(pd.DataFrame({"filename": images.filename.to_numpy()[part], "fold": fold,
                                     "tb_type": images.tb_type.to_numpy()[part], "detected": logits.argmax(1) == TB,
                                     "hit": hit, "share_in_boxes": share, "box_share": images.box_share.to_numpy()[part],
                                     "share_over_box": share / images.box_share.to_numpy()[part]}))
        if fold == 0:
            examples += [(rows[start + k], maps[k], masks[start + k], bool(logits[k].argmax() == TB))
                         for k in range(len(maps))]
    print("fold", fold, "done", flush=True)
results = pd.concat(results, ignore_index=True)
results.to_csv(RESULTS / "gradcam_images.csv", index=False)


def summary(table):
    return {"maps": len(table), "empty maps": int(table.hit.isna().sum()), "hit rate": float(table.hit.mean()),
            "share in boxes": float(table.share_in_boxes.mean()), "box share of image": float(table.box_share.mean()),
            "share over box share": float(table.share_over_box.mean())}


groups = {"all": results, "detected": results[results.detected], "missed": results[~results.detected]}
groups.update({f"type {t}": results[results.tb_type == t] for t in sorted(results.tb_type.dropna().unique())})
report = {name: summary(table) for name, table in groups.items()}
print(pd.DataFrame(report).T.to_string(float_format="%.3f"), flush=True)
with open(RESULTS / "gradcam_summary.json", "w") as handle:
    json.dump({"chosen": CHOSEN, "size": SIZE, "groups": report}, handle, indent=1)


picked = [e for e in examples if e[3]][:EXAMPLES] + [e for e in examples if not e[3]][:EXAMPLES]
for k, (row, cam, mask, detected) in enumerate(picked):
    name = f"{OUT}/example_{k}_{'detected' if detected else 'missed'}_{data.filename[row]}"
    cv2.imwrite(name, outlined(cache[row], cam, mask))
print("examples", len(picked), flush=True)
