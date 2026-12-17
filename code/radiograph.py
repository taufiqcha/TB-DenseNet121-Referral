import math

import cv2
import numpy as np

CACHE_SIZE = 512
TRIM_SIZE = 256
PERCENTILES = (0.5, 99.5)
SPREAD_LIMIT = 0.02
MAX_TRIM = 0.4


def read_scan(path):
    if not str(path).lower().endswith(".dcm"):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
        if img is None:
            raise ValueError(f"cannot decode {path}")
        return img.astype(np.float32), None
    import pydicom
    scan = pydicom.dcmread(path)
    img = scan.pixel_array.astype(np.float32)
    img = img.mean(axis=2) if img.ndim == 3 else img
    return (img.max() - img if scan.get("PhotometricInterpretation", "") == "MONOCHROME1" else img), scan


def stretch(img):
    lo, hi = np.percentile(img, PERCENTILES)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def content_range(spread):
    active = np.flatnonzero(spread > SPREAD_LIMIT)
    if not len(active):
        return 0.0, 1.0
    return min(active[0] / len(spread), MAX_TRIM), max((active[-1] + 1) / len(spread), 1 - MAX_TRIM)


def trim(img, unit):
    h, w = img.shape
    (top, bottom), (left, right) = content_range(unit.std(axis=1)), content_range(unit.std(axis=0))
    inner = img[int(top * h):math.ceil(bottom * h), int(left * w):math.ceil(right * w)]
    return inner, (left, top, right, bottom)


def prepare(img):
    inner, box = trim(img, stretch(cv2.resize(img, (TRIM_SIZE, TRIM_SIZE), interpolation=cv2.INTER_AREA)))
    shrink = min(inner.shape) >= CACHE_SIZE
    out = cv2.resize(inner, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return np.round(stretch(out) * 255).astype(np.uint8), box
