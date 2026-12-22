"""Datasets page > Details tab: the details the scan in dsinspect.py does not keep, worked out from its records.

Per class: how big its objects are (in the picture and at the training size), how many per picture, how they are spread over the
splits. For the whole dataset: files and formats, where the objects lie in the picture, which classes appear together, and a
short list of findings in plain words. Only reads: the pictures are not opened again, just their file sizes are looked up.
"""
import os
from concurrent.futures import ThreadPoolExecutor

GRID = 20                 # the position map is GRID x GRID cells
MAX_PAIRS = 16            # classes in the "appear together" table (the most frequent ones)
MAX_HEAT = 60             # classes that get a position map of their own
EDGE = 0.004              # a box this close to the border counts as touching it


def _q(v, f):
    """The f-quantile of a sorted list (linear between neighbours), or None."""
    if not v:
        return None
    k = (len(v) - 1) * f
    i = int(k)
    return v[i] if i + 1 >= len(v) else v[i] + (v[i + 1] - v[i]) * (k - i)


def _r(v, n=1):
    return None if v is None else round(v, n)


def file_stats(src, recs):
    """Formats and sizes on disk of the pictures in `recs`."""
    dirs = {sid: src.images_dir(sid) for sid in src.split_ids()}

    def one(r):
        try:
            return os.stat(dirs[r["s"]] / r["n"]).st_size
        except (OSError, KeyError):
            return None
    with ThreadPoolExecutor(max_workers=16) as ex:
        sizes = list(ex.map(one, recs, chunksize=64))
    formats, top, total, seen = {}, None, 0, []
    for r, b in zip(recs, sizes):
        if b is None:
            continue
        ext = os.path.splitext(r["n"])[1].lower().lstrip(".") or "?"
        ext = "jpg" if ext == "jpeg" else "tif" if ext == "tiff" else ext
        f = formats.setdefault(ext, {"ext": ext, "n": 0, "bytes": 0})
        f["n"] += 1
        f["bytes"] += b
        total += b
        seen.append(b)
        if top is None or b > top["bytes"]:
            top = {"s": r["s"], "n": r["n"], "bytes": b}
    seen.sort()
    return {"formats": sorted(formats.values(), key=lambda f: -f["n"]), "bytes": total, "median": _r(_q(seen, 0.5), 0), "largest": top}


def _resolution(recs):
    ws = sorted(r["w"] for r in recs if r["w"])
    hs = sorted(r["h"] for r in recs if r["w"])
    if not ws:
        return None
    by_area = [(r["w"] * r["h"], r["w"], r["h"]) for r in recs if r["w"]]
    lo, hi = min(by_area), max(by_area)
    o = {"landscape": 0, "portrait": 0, "square": 0}
    for _, w, h in by_area:
        o["square" if w == h else "landscape" if w > h else "portrait"] += 1
    return {"min": [lo[1], lo[2]], "max": [hi[1], hi[2]], "median": [round(_q(ws, 0.5)), round(_q(hs, 0.5))], "orientation": o}


def details(src, scan_out, imgsz=640, files=None):
    """-> everything the inspector shows beside the scan's summary. `files`: a file_stats() result to use again."""
    recs, summ = scan_out["records"], scan_out["summary"]
    cls_task = summ["task"] == "classify"
    sids = [sp["id"] for sp in summ["splits"]]
    objects = summ["images"] if cls_task else summ["boxes"]
    per = {}                                   # class key -> what its objects look like
    heat_all = [0] * (GRID * GRID)
    heat, together, counts = {}, {}, []
    most = None
    for r in recs:
        if cls_task:
            continue
        b = r.get("b") or []
        if b:
            counts.append(len(b))
        if most is None or len(b) > most["count"]:
            most = {"s": r["s"], "n": r["n"], "count": len(b)}
        w, h = r["w"], r["h"]
        fit = imgsz / max(w, h) if w and h else None      # Ultralytics scales the long side to the training size
        here = {}
        for c, x, y, bw, bh in b:
            c = int(c)
            here[c] = here.get(c, 0) + 1
            p = per.setdefault(c, {"side": [], "fit": [], "w": [], "h": [], "area": [], "edge": 0, "max": 0})
            if fit and bw > 0 and bh > 0:
                side = (bw * w * bh * h) ** 0.5
                p["side"].append(side)
                p["fit"].append(side * fit)
                p["w"].append(bw * w)
                p["h"].append(bh * h)
            p["area"].append(max(0.0, bw * bh))
            if x - bw / 2 <= EDGE or y - bh / 2 <= EDGE or x + bw / 2 >= 1 - EDGE or y + bh / 2 >= 1 - EDGE:
                p["edge"] += 1
            cell = min(GRID - 1, max(0, int(y * GRID))) * GRID + min(GRID - 1, max(0, int(x * GRID)))
            heat_all[cell] += 1
            heat.setdefault(c, [0] * (GRID * GRID))[cell] += 1
        for c, n in here.items():
            per[c]["max"] = max(per[c]["max"], n)
        ks = sorted(here)
        for i, a in enumerate(ks):
            for c in ks[i:]:
                together[(a, c)] = together.get((a, c), 0) + 1
    rows, fit_all = [], []
    for c in summ["classes"]:
        n_img = sum(c["images"].values())
        n = n_img if cls_task else sum(c["boxes"].values())
        row = {"id": c["id"], "name": c["name"], "known": c["known"], "objects": n, "images": n_img, "share": round(n / objects, 5) if objects else 0,
               "by_split": {s: (c["images"] if cls_task else c["boxes"]).get(s, 0) for s in sids}}
        p = None if cls_task else _find(per, c)
        if p:
            for k in ("side", "fit", "w", "h", "area"):
                p[k].sort()
            fit_all += p["fit"]
            side = p["side"]
            row.update(per_picture=round(n / n_img, 2) if n_img else 0, most=p["max"], edge=round(p["edge"] / n, 4) if n else 0,
                       side=[_r(_q(side, f)) for f in (0.1, 0.5, 0.9)], box=[_r(_q(p["w"], 0.5), 0), _r(_q(p["h"], 0.5), 0)],
                       area=_r(_q(p["area"], 0.5), 5),
                       coco=[sum(1 for v in side if v < 32), sum(1 for v in side if 32 <= v < 96), sum(1 for v in side if v >= 96)],
                       fit=_r(_q(p["fit"], 0.5)), fit_small=[sum(1 for v in p["fit"] if v < t) for t in (8, 16, 32)], fit_n=len(p["fit"]))
        rows.append(row)
    fit_all.sort()
    counts.sort()
    top = sorted(per, key=lambda c: -len(per[c]["area"]))
    pair_ids = sorted(top[:MAX_PAIRS])
    res = _resolution(recs)
    dup_extra = sum(1 for r in recs if "dup-image" in r["i"])
    out = {
        "ref": summ["ref"], "imgsz": imgsz, "task": summ["task"], "splits": sids, "objects": objects,
        "background": 0 if cls_task else sum(sp["empty"] + sp["nolabel"] for sp in summ["splits"]),
        "per_picture": None if cls_task or not counts else {"mean": round(sum(counts) / len(counts), 2), "median": _r(_q(counts, 0.5)), "most": most},
        "files": files if files is not None else file_stats(src, recs), "resolution": res, "duplicates": dup_extra, "classes": rows,
        "fit": None if not fit_all else {"n": len(fit_all), "median": _r(_q(fit_all, 0.5)), "under": {str(t): sum(1 for v in fit_all if v < t) for t in (8, 16, 32)}},
        "heat": None if cls_task or not objects else {"n": GRID, "all": heat_all, "classes": {str(c): heat[c] for c in top[:MAX_HEAT]}},
        "pairs": None if cls_task or len(pair_ids) < 2 else {"ids": pair_ids, "cut": len(per) > len(pair_ids),
                                                           "counts": [[together.get((min(a, b), max(a, b)), 0) for b in pair_ids] for a in pair_ids]},
    }
    out["findings"] = findings(summ, out)
    return out


def _find(per, c):
    if c["id"] >= 0 and c["id"] in per:
        return per[c["id"]]
    return None


def _pct(a, b):
    v = 100 * a / b if b else 0
    return "under 1%" if 0 < v < 1 else "over 99%" if 99 < v < 100 else f"{v:.0f}%"


def findings(summ, d):
    """What stands out, most serious first: [{level: error | warning | info | ok, text, issue?: code to look at}]."""
    out = []
    cls_task = summ["task"] == "classify"
    what = "pictures" if cls_task else "objects"
    issues = {i["code"]: i for i in summ["issues"]}

    def add(level, text, issue=None):
        out.append({"level": level, "text": text, **({"issue": issue} if issue else {})})
    for i in summ["issues"]:
        if i["severity"] == "error":
            add("error", f"{i['title']}: {i['count']:,}. {i['hint']}", i["code"])
    sp = {s["id"]: s["images"] for s in summ["splits"]}
    if not sp.get("train"):
        add("warning", "There is no training split with pictures.")
    if not sp.get("val"):
        add("warning", "There is no validation split with pictures, so a training cannot pick its best epoch.")
    if not sp.get("test"):
        add("info", "There is no test split: final scores would come from the same pictures that pick the best epoch.")
    if "leak" in issues:
        n = sum(v for k, v in issues["leak"].get("by_split", {}).items() if k != "train")
        add("warning", f"{n:,} validation / test pictures also appear, file for file, in another split. Scores on them come out too high.", "leak")
    known = [c for c in d["classes"] if c["known"]]
    used = [c for c in known if c["objects"]]
    if len(used) > 1:
        hi, lo = max(used, key=lambda c: c["objects"]), min(used, key=lambda c: c["objects"])
        ratio = hi["objects"] / lo["objects"]
        if ratio >= 10:
            add("warning", f"Classes are uneven: {hi['name']} has {ratio:.0f} times as many {what} as {lo['name']} ({hi['objects']:,} and {lo['objects']:,}).")
        elif ratio < 3:
            add("ok", f"Classes are fairly even: the largest has {ratio:.1f} times the {what} of the smallest.")
    none = [c["name"] for c in known if not c["objects"]]
    if none:
        add("warning", f"{len(none)} {'class is' if len(none) == 1 else 'classes are'} in the class list but never labelled: {', '.join(none[:8])}{' …' if len(none) > 8 else ''}.")
    if "no-class" in issues:
        add("warning", f"Some classes have no example in a split: {', '.join(issues['no-class']['examples'][:5])}{' …' if issues['no-class']['count'] > 5 else ''}.")
    # the same class weighing very differently in train and in val / test
    tot = {s: sum(c["by_split"].get(s, 0) for c in known) for s in d["splits"]}
    for s in d["splits"]:
        if s == "train" or not tot.get("train") or not tot[s]:
            continue
        off = []
        for c in used:
            a, b = c["by_split"].get("train", 0) / tot["train"], c["by_split"].get(s, 0) / tot[s]
            if max(a, b) >= 0.05 and min(a, b) > 0 and max(a, b) / min(a, b) >= 2 and c["objects"] >= 30:
                off.append((max(a, b) / min(a, b), c["name"], a, b))
        off.sort(reverse=True)
        if off:
            _, nm, a, b = off[0]
            add("warning", f"{s} has another class mix than train: {nm} is {100 * a:.0f}% of the {what} in train and {100 * b:.0f}% in {s}"
                           + (f" ({len(off) - 1} more like it)" if len(off) > 1 else "") + ".")
    f = d["fit"]
    if f:
        n16 = f["under"]["16"]
        if n16 / f["n"] >= 0.2:
            add("warning", f"{_pct(n16, f['n'])} of the objects are under 16 px once pictures are scaled to {d['imgsz']} px. A larger image size, or sliced inference, may help with them.")
        elif n16:
            add("info", f"{_pct(n16, f['n'])} of the objects are under 16 px once pictures are scaled to {d['imgsz']} px.")
        else:
            add("ok", f"No object is under 16 px once pictures are scaled to {d['imgsz']} px.")
    if not cls_task and summ["images"]:
        bg = d["background"]
        if not bg:
            add("info", "Every picture has an object. A few background pictures can reduce false alarms.")
        elif bg / summ["images"] >= 0.5:
            add("warning", f"{_pct(bg, summ['images'])} of the pictures have no object.", "no-label" if "no-label" in issues else "empty")
        else:
            add("info", f"{_pct(bg, summ['images'])} of the pictures are background (no object).")
    if d["duplicates"]:
        add("warning", f"{d['duplicates']:,} pictures repeat another one in the same split, file for file.", "dup-image")
    order = {"error": 0, "warning": 1, "info": 2, "ok": 3}
    return sorted(out, key=lambda x: order[x["level"]])
