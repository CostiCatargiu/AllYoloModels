"""Auto-label: numbers about a result, its accuracy against the labels the pictures already have, and a comparison of models.

Boxes are [class, confidence, cx, cy, w, h] in 0..1 (runners/zeroshot_runner.py). The pictures' own labels count as the truth when
they are there: a picture with a label file (an empty one too: nothing to find) is evaluated, a picture without one is not.
A class is evaluated when the labels have a class of the same name (case is ignored). Matching: IoU >= 0.5, the surest box first,
one box per labelled object, as in the PASCAL VOC / COCO AP50.
"""
import json
import threading
import time
import uuid
from pathlib import Path

from allyolo import autolabel as AL
from allyolo import labeling as LB

IOU = 0.5
NEAR = 0.1                    # a box at most this much above its threshold is "to review"
_gt_cache, _lock = {}, threading.Lock()


def _xyxy(b):
    return (b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


# ------------------------------------------------------------------------------------------ the truth
def truth(meta, keys):
    """-> None, or {"boxes": {key: [(class, x1, y1, x2, y2)]}, "classes": [run class numbers that the labels have], "names": label class names}.
    Only for the pictures in `keys` that have a label file."""
    if meta.get("scope") == "unlabeled":
        return None
    ck = (meta["source"], meta["id"] if not meta.get("group") else meta["group"], len(keys), tuple(c["name"].lower() for c in meta["classes"]))
    with _lock:
        if ck in _gt_cache:
            return _gt_cache[ck]
    try:
        proj = LB.Project(meta["source"])
    except LB.LabelError:
        return None
    names = [str(n).lower() for n in proj.names or []]
    want = {c["name"].lower(): i for i, c in enumerate(meta["classes"])}
    cmap = {g: want[n] for g, n in enumerate(names) if n in want}
    res = None
    if cmap:
        boxes = {}
        for k in keys:
            sid, _, name = k.partition("/")
            try:
                sp = proj.split(sid)
            except (LB.LabelError, KeyError):
                continue
            if sp is None or not sp.label(name).is_file():
                continue
            bx, polys, _, _ = LB.read_label(sp.label(name))
            out = [(cmap[c], *_xyxy((x, y, w, h))) for c, x, y, w, h in bx if c in cmap]
            for p in polys:
                if p["c"] in cmap and len(p["pts"]) >= 6:
                    xs, ys = p["pts"][0::2], p["pts"][1::2]
                    out.append((cmap[p["c"]], min(xs), min(ys), max(xs), max(ys)))
            boxes[k] = out
        if boxes:
            res = {"boxes": boxes, "classes": sorted(set(cmap.values())), "names": proj.names, "key": ck}
    with _lock:
        if len(_gt_cache) > 8:
            _gt_cache.clear()
        _gt_cache[ck] = res
    return res


def match(preds, gts):
    """preds [(class, conf, xyxy)] sorted surest first; gts [(class, x1, y1, x2, y2)]. -> [True | False per pred], matched gt count per class."""
    used, flags = set(), []
    for c, _, b in preds:
        best, bi = IOU, -1
        for j, g in enumerate(gts):
            if g[0] != c or j in used:
                continue
            v = iou(b, g[1:])
            if v >= best:
                best, bi = v, j
        if bi >= 0:
            used.add(bi)
        flags.append(bi >= 0)
    return flags


def ap(scores, nt):
    """All the boxes of one class over the pictures: [(conf, true?)], and the number of labelled objects. -> AP (101-point, as COCO)."""
    if not nt:
        return None
    scores = sorted(scores, key=lambda x: -x[0])
    tp = fp = 0
    prec, rec = [], []
    for _, t in scores:
        tp, fp = tp + t, fp + (not t)
        prec.append(tp / (tp + fp))
        rec.append(tp / nt)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    total, j = 0.0, 0
    for r in (i / 100 for i in range(101)):
        while j < len(rec) and rec[j] < r:
            j += 1
        total += prec[j] if j < len(rec) else 0.0
    return total / 101


_ev_cache = {}


def _flags(recs, gt):
    """The part of the evaluation that does not depend on the sliders: per picture its boxes, surest first, each right or wrong."""
    ev = set(gt["classes"])
    pics, scores, n_gt = [], {c: [] for c in gt["classes"]}, {c: 0 for c in gt["classes"]}
    for r in recs:
        g = gt["boxes"].get(r["i"])
        if g is None:
            continue
        for x in g:
            n_gt[x[0]] += 1
        pr = sorted(((x[0], x[1], _xyxy(x[2:6])) for x in r["d"] if x[0] in ev), key=lambda p: -p[1])
        fl = match(pr, g)
        pics.append((r["i"], len(g), [(c, conf, t) for (c, conf, _), t in zip(pr, fl)]))
        for (c, conf, _), t in zip(pr, fl):
            scores[c].append((conf, t))
    return {"pics": pics, "scores": scores, "gt": n_gt, "ap": {c: ap(scores[c], n_gt[c]) for c in gt["classes"]}}


def evaluate(recs, thr, gt, nc, key=None):
    """-> per class {gt, tp, fp, fn, p, r, f1, ap50} for the evaluated classes, the totals, and per picture its mistakes.
    `key` names this (result, truth) pair: the matching is kept, so moving a slider only counts again."""
    if not gt:
        return None
    ck = None if key is None else (key, gt.get("key"))
    with _lock:
        fl = _ev_cache.get(ck) if ck else None
    if fl is None:
        fl = _flags(recs, gt)
        if ck:
            with _lock:
                if len(_ev_cache) > 24:
                    _ev_cache.clear()
                _ev_cache[ck] = fl
    scores = fl["scores"]
    cnt = {c: {"gt": fl["gt"][c], "tp": 0, "fp": 0} for c in gt["classes"]}
    errors = {}
    for k, n_g, boxes in fl["pics"]:
        tp_on = bad = 0
        for c, conf, t in boxes:
            if conf >= thr[c]:
                cnt[c]["tp" if t else "fp"] += 1
                tp_on += t
                bad += not t
        errors[k] = bad + n_g - tp_on
    n_pic = len(fl["pics"])
    rows, aps = {}, []
    T = {"gt": 0, "tp": 0, "fp": 0}
    for c in gt["classes"]:
        k = cnt[c]
        fn = k["gt"] - k["tp"]
        p = k["tp"] / (k["tp"] + k["fp"]) if k["tp"] + k["fp"] else None
        rr = k["tp"] / k["gt"] if k["gt"] else None
        a = fl["ap"][c]
        if thr[c] <= 1.0:
            for x in T:
                T[x] += k[x]
            if a is not None:
                aps.append(a)
        rows[c] = {"gt": k["gt"], "tp": k["tp"], "fp": k["fp"], "fn": fn, "p": p, "r": rr, "f1": (2 * p * rr / (p + rr)) if p and rr else (0.0 if k["gt"] else None), "ap50": a}
    p = T["tp"] / (T["tp"] + T["fp"]) if T["tp"] + T["fp"] else None
    rr = T["tp"] / T["gt"] if T["gt"] else None
    return {"pictures": n_pic, "classes": rows, "errors": errors, "names": gt["names"], "_scores": scores,
            "total": {"gt": T["gt"], "tp": T["tp"], "fp": T["fp"], "fn": T["gt"] - T["tp"], "p": p, "r": rr,
                      "f1": (2 * p * rr / (p + rr)) if p and rr else (0.0 if T["gt"] else None), "map50": sum(aps) / len(aps) if aps else None}}


# ------------------------------------------------------------------------------------------ one result
def _median(v):
    if not v:
        return None
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def stats(cfg, rid, raw=None):
    """The numbers of one result at the given thresholds."""
    _, meta, recs, _ = AL._load(cfg, rid)
    thr = AL.thresholds(meta, raw)
    nc = len(meta["classes"])
    per = [{"objects": 0, "pictures": 0, "conf": 0.0, "sides": [], "small": 0, "medium": 0, "large": 0, "review": 0, "max": 0} for _ in range(nc)]
    dist = [0] * 7                     # pictures with 0, 1, ... 5, 6+ objects
    with_any = total = 0
    for r in recs:
        n_here = [0] * nc
        for x in r["d"]:
            c, conf = x[0], x[1]
            if conf < thr[c]:
                continue
            k = per[c]
            n_here[c] += 1
            k["objects"] += 1
            k["conf"] += conf
            side = (x[4] * r["w"] * x[5] * r["h"]) ** 0.5
            k["sides"].append(side)
            k["small" if side < 32 else "medium" if side < 96 else "large"] += 1
            if conf < thr[c] + NEAR:
                k["review"] += 1
        n = sum(n_here)
        total += n
        with_any += n > 0
        dist[min(6, n)] += 1
        for c in range(nc):
            if n_here[c]:
                per[c]["pictures"] += 1
                per[c]["max"] = max(per[c]["max"], n_here[c])
    gt = truth(meta, [r["i"] for r in recs])
    ev = evaluate(recs, thr, gt, nc, key=(rid, meta.get("status"), len(recs), meta.get("boxes")))
    if ev:                                   # per class: the confidence with the best F1, as a suggestion for its slider
        for c, row in ev["classes"].items():
            row["best"] = curve(ev["_scores"][c], row["gt"], meta["floor"])[1]
    rows = []
    for c, k in enumerate(per):
        o = k["objects"]
        rows.append({"objects": o, "pictures": k["pictures"], "mean_conf": k["conf"] / o if o else None, "median_side": _median(k["sides"]),
                     "small": k["small"], "medium": k["medium"], "large": k["large"], "review": k["review"], "max": k["max"],
                     "eval": ev["classes"].get(c) if ev else None})
    t = meta.get("timing") or {}
    n_img = len(recs)
    return {"pictures": n_img, "objects": total, "with_objects": with_any, "per_picture": total / n_img if n_img else 0, "distribution": dist,
            "review": sum(k["review"] for k in per), "classes": rows, "timing": t, "per_image_s": t["run_s"] / max(1, t.get("images") or n_img) if t.get("run_s") else None,
            "eval": None if not ev else {"pictures": ev["pictures"], "total": ev["total"], "evaluated": sorted(ev["classes"]), "label_names": ev["names"]}}


# ------------------------------------------------------------------------------------------ several models
def _members(cfg, ids):
    out = []
    for rid in ids:
        _, meta, recs, paths = AL._load(cfg, rid)
        out.append((meta, recs, paths))
    if len(out) < 2:
        raise AL.AutoError("Choose at least two results to compare.")
    if len({m["source"] for m, _, _ in out}) > 1:
        raise AL.AutoError("These results are of different pictures (different folders or datasets): only results on the same pictures can be compared.")
    if not set.intersection(*[{r["i"] for r in recs} for _, recs, _ in out]):
        raise AL.AutoError("These results have no picture in common (each was a trial on other pictures). Run the models on all the pictures, or compare them together from step 3.")
    return out


def curve(scores, n_gt, floor):
    """Boxes of the evaluated classes over all pictures [(conf, true?)] -> precision, recall and F1 at a range of confidences, and the best F1."""
    if not n_gt:
        return None, None
    sc = sorted(scores, key=lambda x: -x[0])
    pts, best = [], None
    steps = sorted({round(floor + i * 0.025, 3) for i in range(int((0.95 - floor) / 0.025) + 1)} | {round(floor, 3)})
    tp = fp = j = 0
    for t in reversed(steps):                 # from the highest confidence down: one pass over the boxes
        while j < len(sc) and sc[j][0] >= t:
            tp, fp, j = tp + bool(sc[j][1]), fp + (not sc[j][1]), j + 1
        p = tp / (tp + fp) if tp + fp else None
        r = tp / n_gt
        f1 = 2 * p * r / (p + r) if p and r else 0.0
        pts.append([t, p, r, f1])
    pts.reverse()
    for t, p, r, f1 in pts:
        if best is None or f1 > best["f1"] + 1e-9:
            best = {"t": t, "p": p, "r": r, "f1": f1}
    return pts, best


def _settings(meta, recs):
    """What a result was run with, to tell results of the same model apart."""
    return {"created": meta.get("created"), "trial": bool(meta.get("trial")), "pictures": len(recs), "imgsz": meta.get("imgsz"),
            "slice": meta.get("slice") or None, "exclusive": meta.get("exclusive"), "group": meta.get("group"),
            "words": {c["name"]: ", ".join(c.get("prompts") or [c["name"]]) for c in meta["classes"]}}


def _thr(meta, v):
    """One confidence for every class of one model (null: its own start)."""
    t = meta["start"] if v is None else max(float(v), meta["floor"])
    return [t] * len(meta["classes"])


def _names(members):
    """Classes by name over all the models -> [names], and per model: its class number -> the shared number."""
    names, maps = [], []
    for meta, _, _ in members:
        mp = {}
        for i, c in enumerate(meta["classes"]):
            low = c["name"].lower()
            if low not in [n.lower() for n in names]:
                names.append(c["name"])
            mp[i] = [n.lower() for n in names].index(low)
        maps.append(mp)
    return names, maps


def _on(rec, thr, mp):
    return [(mp[x[0]], x[1], _xyxy(x[2:6])) for x in rec["d"] if x[1] >= thr[x[0]]] if rec else []


def _agree(a, b):
    """Matched pairs between two models' boxes of one picture (same class, IoU >= 0.5, the best overlaps first)."""
    pairs = sorted(((iou(x[2], y[2]), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[0] == y[0]), reverse=True)
    ua, ub, m = set(), set(), 0
    for v, i, j in pairs:
        if v < IOU:
            break
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        m += 1
    return m, ua


def compare(cfg, ids, raw=None, with_pictures=False):
    """-> models (with speed, counts, agreement and, when the pictures have labels, accuracy), per class counts, the pairwise agreement."""
    members = _members(cfg, ids)
    raw = raw or {}
    names, maps = _names(members)
    keys = sorted(set.intersection(*[{r["i"] for r in recs} for _, recs, _ in members]))
    by = [{r["i"]: r for r in recs} for _, recs, _ in members]
    thrs = [_thr(meta, raw.get(meta["id"])) for meta, _, _ in members]
    n = len(members)
    m_pairs = [[0] * n for _ in range(n)]
    counts = [[0] * len(names) for _ in range(n)]
    confirmed = [0] * n
    totals = [0] * n
    pic_any = [0] * n
    conf_sum = [0.0] * n
    disagree = {}
    for k in keys:
        on = [_on(by[i].get(k), thrs[i], maps[i]) for i in range(n)]
        bad = 0
        hit = [set() for _ in range(n)]
        for i in range(n):
            totals[i] += len(on[i])
            pic_any[i] += bool(on[i])
            for c, conf, _ in on[i]:
                counts[i][c] += 1
                conf_sum[i] += conf
            for j in range(i + 1, n):
                m, ua = _agree(on[i], on[j])
                m2, ub = _agree(on[j], on[i])
                m_pairs[i][j] += m
                m_pairs[j][i] += m
                hit[i] |= ua
                hit[j] |= ub
                bad += len(on[i]) + len(on[j]) - 2 * m
        for i in range(n):
            confirmed[i] += len(hit[i])
        disagree[k] = bad
    # accuracy against the pictures' own labels (by class name, the same for every model)
    m0 = members[0][0]
    union = {"id": "cmp-" + "-".join(sorted(m["id"] for m, _, _ in members)), "source": m0["source"], "classes": [{"name": n} for n in names],
             "scope": "unlabeled" if all(m.get("scope") == "unlabeled" for m, _, _ in members) else "all"}
    gt = truth(union, keys)                  # the truth, already in the shared class numbers
    titles = [m["title"] for m, _, _ in members]
    models = []
    for i, (meta, recs, _) in enumerate(members):
        t = meta.get("timing") or {}
        dup = titles.count(meta["title"]) > 1
        row = {"id": meta["id"], "model": meta["model"], "title": meta["title"] + (f" · {meta.get('created', '')[11:16] or meta['id'][-4:]}" if dup else ""),
               "settings": _settings(meta, recs), "status": meta.get("status"), "error": meta.get("error"), "threshold": thrs[i][0],
               "floor": meta["floor"], "start": meta["start"], "objects": totals[i], "with_objects": pic_any[i], "mean_conf": conf_sum[i] / totals[i] if totals[i] else None,
               "confirmed": confirmed[i] / totals[i] if totals[i] else None, "counts": counts[i], "device": t.get("device"), "load_s": t.get("load_s"),
               "per_image_s": t["run_s"] / max(1, t.get("images") or len(recs)) if t.get("run_s") else None, "eval": None}
        if gt:
            mrecs = [{"i": r["i"], "d": [[maps[i][x[0]]] + x[1:] for x in r["d"]]} for r in recs if r["i"] in gt["boxes"]]
            own = set(maps[i].values())                          # a class this model was not asked to find does not count against it
            tt = [thrs[i][0] if c in own else 2.0 for c in range(len(names))]
            ev = evaluate(mrecs, tt, gt, len(names), key=("cmp", meta["id"], meta.get("status"), len(recs), meta.get("boxes")))
            mine = [c for c in gt["classes"] if c in own]
            pts, bst = curve([x for c in mine for x in ev["_scores"][c]], sum(ev["classes"][c]["gt"] for c in mine), meta["floor"])
            row["eval"] = {"total": ev["total"], "classes": {str(c): {"ap50": v["ap50"], "f1": v["f1"], "p": v["p"], "r": v["r"], "tp": v["tp"], "fp": v["fp"], "fn": v["fn"], "gt": v["gt"]}
                                                            for c, v in ev["classes"].items() if c in own},
                           "own": mine, "curve": pts, "best": bst}
            row["_errors"] = ev["errors"]
        models.append(row)
    agree = [[None if i == j else (2 * m_pairs[i][j] / (totals[i] + totals[j]) if totals[i] + totals[j] else None) for j in range(n)] for i in range(n)]
    out = {"pictures": len(keys), "classes": names, "models": models, "agreement": agree, "source": members[0][0]["source"], "name": members[0][0]["name"],
           "evaluated": None if not gt else {"pictures": len(gt["boxes"]), "classes": gt["classes"], "objects": sum(1 for v in gt["boxes"].values() for b in v if b[0] in gt["classes"])}}
    if with_pictures:
        out["_keys"], out["_by"], out["_maps"], out["_thrs"], out["_disagree"], out["_gt"] = keys, by, maps, thrs, disagree, gt
    for mrow in models:
        mrow.pop("_errors", None) if not with_pictures else None
    return out


def compare_pictures(cfg, ids, raw=None, sort="disagree", offset=0, limit=12):
    """A page of pictures with every model's boxes (at its confidence) side by side, and the labels when there are any."""
    c = compare(cfg, ids, raw, with_pictures=True)
    keys = list(c["_keys"])
    if sort == "disagree":
        keys.sort(key=lambda k: -c["_disagree"][k])
    elif sort == "missed" and c["_gt"]:
        keys = [k for k in keys if k in c["_gt"]["boxes"]]
        keys.sort(key=lambda k: -sum(m.get("_errors", {}).get(k, 0) for m in c["models"]))
    items = []
    for k in keys[offset:offset + limit]:
        r0 = next(b[k] for b in c["_by"] if k in b)
        gt = c["_gt"]["boxes"].get(k) if c["_gt"] else None
        items.append({"i": k, "w": r0["w"], "h": r0["h"], "disagree": c["_disagree"][k],
                      "gt": None if gt is None else [[b[0], 1.0, (b[1] + b[3]) / 2, (b[2] + b[4]) / 2, b[3] - b[1], b[4] - b[2]] for b in gt if b[0] in c["_gt"]["classes"]],
                      "m": {m["id"]: [[c["_maps"][i][x[0]]] + x[1:] for x in (c["_by"][i].get(k) or {"d": []})["d"] if x[1] >= c["_thrs"][i][x[0]]]
                            for i, m in enumerate(c["models"])}})
    return {"total": len(keys), "items": items}


def picture_path(cfg, ids, key):
    for rid in ids:
        try:
            return AL.picture_path(cfg, rid, key)
        except AL.AutoError:
            continue
    raise AL.AutoError("No such picture.")


# ------------------------------------------------------------------------------------------ combining results
FUSE_IOU = 0.55


def _fuse(boxes, n, need):
    """One picture: boxes [(class, conf, xyxy, model)] of n results -> the boxes enough of them agree on.
    Same class, overlapping by FUSE_IOU, at most one box per result in a group (as weighted boxes fusion). The fused box is the
    confidence-weighted mean; its confidence the sum of the confidences / n, so more agreement means a surer box."""
    groups = []
    for c, conf, b, m in sorted(boxes, key=lambda x: -x[1]):
        best, gi = FUSE_IOU, -1
        for k, g in enumerate(groups):
            if g["c"] != c or m in g["m"]:
                continue
            v = iou(b, g["box"])
            if v >= best:
                best, gi = v, k
        if gi < 0:
            groups.append({"c": c, "m": {m}, "items": [(conf, b)], "box": b})
            continue
        g = groups[gi]
        g["m"].add(m)
        g["items"].append((conf, b))
        w = sum(x[0] for x in g["items"])
        g["box"] = tuple(sum(x[0] * x[1][i] for x in g["items"]) / w for i in range(4))
    out = []
    for g in groups:
        if len(g["m"]) >= need[g["c"]]:
            x1, y1, x2, y2 = g["box"]
            out.append([g["c"], round(min(1.0, sum(x[0] for x in g["items"]) / n), 4), round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6), round(x2 - x1, 6), round(y2 - y1, 6)])
    return out


def combine(cfg, ids, raw=None, votes=2):
    """A new result from several on the same pictures: the boxes found by at least `votes` of the results that looked for
    that class (each at its own confidence). -> the new result's id. It can be compared, checked and saved like any other."""
    members = _members(cfg, ids)
    raw = raw or {}
    names, maps = _names(members)
    n = len(members)
    votes = max(1, min(int(votes), n))
    asked = [sum(1 for mp in maps if c in mp.values()) for c in range(len(names))]
    need = [min(votes, a) for a in asked]
    keys = sorted(set.intersection(*[{r["i"] for r in recs} for _, recs, _ in members]))
    by = [{r["i"]: r for r in recs} for _, recs, _ in members]
    thrs = [_thr(meta, raw.get(meta["id"])) for meta, _, _ in members]
    m0 = members[0][0]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rid = f"{stamp}-{uuid.uuid4().hex[:4]}"
    d = AL.root(cfg) / rid
    d.mkdir(parents=True)
    lines, boxes = [], 0
    for k in keys:
        here = [(c, conf, b, i) for i in range(n) for c, conf, b in _on(by[i].get(k), thrs[i], maps[i])]
        r0 = next(b[k] for b in by if k in b)
        fused = _fuse(here, n, need)
        boxes += len(fused)
        lines.append(json.dumps({"i": k, "w": r0["w"], "h": r0["h"], "d": fused}))
    (d / "preds.jsonl").write_text("".join(x + "\n" for x in lines))
    paths = {}
    for _, _, p in reversed(members):
        paths.update(p)
    (d / "list.tsv").write_text("".join(f"{k}\t{paths[k]}\n" for k in keys if k in paths))
    words = {}
    for meta, _, _ in members:
        for c in meta["classes"]:
            words.setdefault(c["name"].lower(), c.get("prompts") or [c["name"]])
    low = min(t[0] for t in thrs)
    floor = round(max(0.01, votes * low / n), 2)
    titles = [meta["title"] for meta, _, _ in members]
    AL._write(d, {"id": rid, "status": "running", "created": time.strftime("%Y-%m-%d %H:%M"), "model": "combined",
                  "title": f"Combined: {votes} of {n}", "source": m0["source"], "name": m0["name"], "split": m0.get("split", ""), "splits": m0.get("splits", []),
                  "classes": [{"name": nm, "prompts": words[nm.lower()]} for nm in names], "images": len(keys), "total": m0.get("total", len(keys)),
                  "trial": False, "floor": floor, "start": floor, "masks": False, "slice": 0, "imgsz": None, "exclusive": False, "own": m0.get("own", []),
                  "scope": m0.get("scope", "all"), "request": None,
                  "combined": {"of": [meta["id"] for meta, _, _ in members], "titles": titles, "votes": votes, "thresholds": [t[0] for t in thrs], "iou": FUSE_IOU}})
    AL.finish(d, True)
    return rid


# ------------------------------------------------------------------------------------------ checking the dataset's labels
def label_check(cfg, rid, raw=None, sure=0.5, kind="", offset=0, limit=40):
    """Where the model is sure and the dataset's labels disagree: often a mistake in the labels.
    missing: a sure box of a checked class where nothing is labelled (no label of any class overlaps it by 0.3);
    class:   a sure box on a labelled object (overlap 0.5 or more) that has another class;
    box:     a sure box on a labelled object of the same class that overlaps it only 0.3 to 0.5 (a loose or shifted label box).
    Each at max(the class's slider, `sure`). -> None without labels, else counts and the pictures, surest first."""
    _, meta, recs, paths = AL._load(cfg, rid)
    thr = AL.thresholds(meta, raw)
    gt = truth(meta, [r["i"] for r in recs])
    if not gt:
        return None
    ev = set(gt["classes"])
    names = [c["name"] for c in meta["classes"]]
    proj = LB.Project(meta["source"])
    lnames = [str(n) for n in proj.names or []]
    sure = min(0.99, max(0.0, float(sure)))
    found = []
    for r in recs:
        g = gt["boxes"].get(r["i"])
        if g is None:
            continue
        pr = sorted(((x[0], x[1], _xyxy(x[2:6]), x) for x in r["d"] if x[0] in ev and x[1] >= thr[x[0]]), key=lambda p: -p[1])
        fl = match([p[:3] for p in pr], g)
        cand = [p for p, t in zip(pr, fl) if not t and p[1] >= max(thr[p[0]], sure)]
        if cand:
            found.append((r, cand))
    pics, counts = [], {"missing": 0, "class": 0, "box": 0}
    for r, cand in found:
        sid, _, name = r["i"].partition("/")
        try:
            bx, polys, _, _ = LB.read_label(proj.split(sid).label(name))
        except (LB.LabelError, KeyError, OSError, AttributeError):
            continue
        allb = [(c, _xyxy((x, y, w, h))) for c, x, y, w, h in bx]
        for p in polys:
            if len(p["pts"]) >= 6:
                xs, ys = p["pts"][0::2], p["pts"][1::2]
                allb.append((p["c"], (min(xs), min(ys), max(xs), max(ys))))
        items = []
        for c, conf, b, x in cand:
            ov = [(iou(b, lb), lc) for lc, lb in allb]
            best, lc = max(ov, default=(0.0, None))
            same = max((v for v, k in ov if k is not None and k < len(lnames) and lnames[k].lower() == names[c].lower()), default=0.0)
            if same >= IOU:
                continue                                  # a second box on an object already found: the model's mistake, not the label's
            if best < 0.3:
                k = "missing"
            elif best >= IOU and lc is not None and (lc >= len(lnames) or lnames[lc].lower() != names[c].lower()):
                k = "class"
            elif 0.3 <= same < IOU:
                k = "box"
            else:
                continue
            items.append({"kind": k, "box": [c, round(conf, 4)] + [round(v, 5) for v in x[2:6]], "label": None if k == "missing" else (lnames[lc] if lc is not None and lc < len(lnames) else str(lc)),
                          "overlap": round(best if k != "box" else same, 3)})
        if not items:
            continue
        for it in items:
            counts[it["kind"]] += 1
        pics.append({"i": r["i"], "w": r["w"], "h": r["h"], "items": items, "sure": max(it["box"][1] for it in items),
                     "labels": [[lc, 1.0, (a + c2) / 2, (b2 + d) / 2, c2 - a, d - b2] for lc, (a, b2, c2, d) in allb]})
    pics.sort(key=lambda p: -p["sure"])
    shown = [p for p in pics if not kind or any(it["kind"] == kind for it in p["items"])]
    if kind:
        for p in shown:
            p["items"] = [it for it in p["items"] if it["kind"] == kind]
    return {"counts": counts, "pictures": len(pics), "checked": len(gt["boxes"]), "total": len(shown), "items": shown[offset:offset + max(1, min(int(limit), 100))],
            "label_names": lnames, "classes": names, "sure": sure, "evaluated": [names[c] for c in sorted(ev)]}
