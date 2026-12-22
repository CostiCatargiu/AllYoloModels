"""
Sliced inference (SAHI: Slicing Aided Hyper Inference), written for AllYolo's own engines.

A large picture is cut into overlapping tiles, the model runs on every tile (and optionally on the whole picture),
the boxes are moved back to the picture's coordinates and the duplicates along the tile borders are merged. Small
objects get more pixels this way, because each tile is shown to the model at its full resolution instead of the
whole picture being shrunk to the network size.

It works on top of any engine in engines.py (it only calls engine.predict), so every model family can use it.
This file imports nothing from allyolo: it is executed by the backend environment's interpreter.
"""
import time

MERGES = ("greedy_nmm", "nmm", "nms")
METRICS = ("ios", "iou")
MAX_TILES = 400

DEFAULTS = {"on": False, "size": 640, "overlap": 0.2, "full": False, "merge": "greedy_nmm", "metric": "ios", "thr": 0.5}


def config(raw):
    """The settings from a job or a live parameter, checked and completed; None when slicing is off."""
    if not raw or not isinstance(raw, dict) or not raw.get("on", True):
        return None
    c = dict(DEFAULTS)
    c.update({k: v for k, v in raw.items() if k in DEFAULTS and v is not None})
    c["on"] = True
    c["size"] = max(64, int(c["size"]))
    c["overlap"] = min(0.9, max(0.0, float(c["overlap"])))
    c["thr"] = min(1.0, max(0.01, float(c["thr"])))
    c["full"] = bool(c["full"])
    if c["merge"] not in MERGES:
        c["merge"] = DEFAULTS["merge"]
    if c["metric"] not in METRICS:
        c["metric"] = DEFAULTS["metric"]
    return c


def _starts(length, size, step):
    """Where tiles begin along one side. The last tile is moved back so it ends exactly at the border."""
    if length <= size:
        return [0]
    out = list(range(0, length - size, step))
    out.append(length - size)
    return out


def tiles(w, h, size, overlap):
    """[(x1, y1, x2, y2)] in pixels. Tiles are size x size (smaller only when the picture itself is smaller)."""
    step = max(1, int(round(size * (1.0 - overlap))))
    return [(x, y, min(x + size, w), min(y + size, h)) for y in _starts(h, size, step) for x in _starts(w, size, step)]


# ------------------------------------------------------------------------------------------------- merging
def _match(a, b, metric):
    """IoU, or intersection over the smaller box (IoS), of two boxes. IoS is 1 when one box lies inside the other."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    den = min(aa, ab) if metric == "ios" else aa + ab - inter
    return inter / den if den > 0 else 0.0


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def merge(dets, how="greedy_nmm", metric="ios", thr=0.5):
    """
    dets: (cls, conf, x1, y1, x2, y2[, extra]). Boxes of different classes never touch each other.
      nms         keeps the most confident box of every group and drops the others.
      nmm         takes the most confident box, joins every box that matches it into one box that covers them all.
      greedy_nmm  goes from the most to the least confident box; each is joined to the kept box it matches best,
                  or starts a new one (SAHI's default).
    A merged box keeps the highest confidence of its group and loses any mask or keypoints (they no longer fit it).
    """
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    kept = []                                   # [det as list, merged?]
    if how == "greedy_nmm":
        for i in order:
            d = dets[i]
            best, bm = None, thr
            for k in kept:
                if k[0][0] != d[0]:
                    continue
                m = _match(k[0][2:6], d[2:6], metric)
                if m > bm:
                    best, bm = k, m
            if best is None:
                kept.append([list(d), False])
            else:
                best[0][2:6] = _union(best[0][2:6], d[2:6])
                best[1] = True
    else:
        left = list(order)
        while left:
            top = dets[left.pop(0)]
            cur, joined, rest = list(top), False, []
            for j in left:
                d = dets[j]
                if d[0] == top[0] and _match(top[2:6], d[2:6], metric) > thr:
                    if how == "nmm":
                        cur[2:6] = _union(cur[2:6], d[2:6])
                        joined = True
                else:
                    rest.append(j)
            kept.append([cur, joined])
            left = rest
    out = []
    for d, joined in kept:
        t = tuple(d[:6])
        if len(d) > 6 and not joined:
            t += (d[6],)
        out.append(t)
    return out


# ------------------------------------------------------------------------------------------------- inference
def _shift(d, dx, dy):
    """A detection found in a tile -> the same detection in the picture."""
    out = (d[0], d[1], d[2] + dx, d[3] + dy, d[4] + dx, d[5] + dy)
    if len(d) > 6 and isinstance(d[6], dict):
        e = {}
        if d[6].get("s"):
            e["s"] = [round(v + (dx if i % 2 == 0 else dy), 1) for i, v in enumerate(d[6]["s"])]
        if d[6].get("k"):
            e["k"] = [round(v + (dx if i % 3 == 0 else dy), 1) if i % 3 < 2 else v for i, v in enumerate(d[6]["k"])]
        if e:
            out += (e,)
    return out


def grid(img_shape, cfg):
    """The tiles as fractions of the picture, for drawing them on the preview."""
    h, w = img_shape[:2]
    return [[round(a / w, 4), round(b / h, 4), round(c / w, 4), round(d / h, 4)] for a, b, c, d in tiles(w, h, cfg["size"], cfg["overlap"])]


def predict(engine, img, conf, iou, classes, imgsz, cfg):
    """Same answer shape as engine.predict: (detections in picture pixels, {"pre", "inf", "post"} in ms)."""
    h, w = img.shape[:2]
    boxes = tiles(w, h, cfg["size"], cfg["overlap"])
    if len(boxes) > MAX_TILES:
        raise ValueError(f"{len(boxes)} tiles is too many ({MAX_TILES} at most): use a bigger tile size or less overlap")
    import numpy as np
    pre = inf = post = 0.0
    found = []
    for x1, y1, x2, y2 in boxes:
        d, t = engine.predict(np.ascontiguousarray(img[y1:y2, x1:x2]), conf, iou, classes, imgsz)
        pre, inf, post = pre + t.get("pre", 0.0), inf + t.get("inf", 0.0), post + t.get("post", 0.0)
        found += [_shift(x, x1, y1) for x in d]
    if cfg["full"] and len(boxes) > 1:                 # the whole picture as well, so big objects are not cut by the tiles
        d, t = engine.predict(img, conf, iou, classes, imgsz)
        pre, inf, post = pre + t.get("pre", 0.0), inf + t.get("inf", 0.0), post + t.get("post", 0.0)
        found += list(d)
    t0 = time.perf_counter()
    out = merge(found, cfg["merge"], cfg["metric"], cfg["thr"]) if len(boxes) > 1 or cfg["full"] else found
    out = [(d[0], d[1], max(0.0, d[2]), max(0.0, d[3]), min(float(w), d[4]), min(float(h), d[5])) + tuple(d[6:]) for d in out]
    post += (time.perf_counter() - t0) * 1000.0
    return out, {"pre": pre, "inf": inf, "post": post}


class Sliced:
    """Wraps an engine: predict() slices when `cfg` is set, otherwise it passes straight through."""

    def __init__(self, engine, cfg=None):
        self.engine, self.cfg = engine, cfg

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def predict(self, img, conf, iou, classes, imgsz):
        if self.cfg and getattr(self.engine, "task", "detect") != "classify":
            return predict(self.engine, img, conf, iou, classes, imgsz, self.cfg)
        return self.engine.predict(img, conf, iou, classes, imgsz)
