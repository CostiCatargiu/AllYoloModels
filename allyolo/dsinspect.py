"""My datasets: statistics, a picture browser, a health check, and an exported copy with classes renamed, merged or dropped
and new splits.

Nothing here changes the dataset: the scan only reads it, and the export writes a new folder (pictures hard-linked when they
are on the same disk, else copied). A scan is kept in <root>/.allyolo/dscache/ and done again only when the label files or the
pictures change.
"""
import gzip
from collections import defaultdict
import hashlib
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from allyolo import data as D

SPLIT_ORDER = ("train", "val", "test")
SEV = {"error": 0, "warning": 1, "info": 2}
# code -> (severity, title, what it means / what to do)
ISSUES = {
    "unreadable": ("error", "Pictures that cannot be opened", "The file is damaged or is not a picture. Training skips or stops on it."),
    "bad-line": ("error", "Label lines that cannot be read", "A line that is not 'class cx cy w h' (or an outline / keypoints line). Ultralytics drops the whole label file."),
    "bad-class": ("error", "Class numbers outside the class list", "The class number is not in data.yaml's names. Ultralytics drops the whole label file."),
    "outside": ("warning", "Boxes outside the picture", "Part of the box lies outside 0..1. Ultralytics clips it; check the label was meant that way."),
    "tiny": ("warning", "Tiny boxes (under 2 pixels)", "Too small to learn from: often a slip of the mouse while labelling."),
    "dup-box": ("warning", "The same object labelled twice", "Two boxes of the same class that overlap almost completely (IoU above 0.9)."),
    "leak": ("warning", "The same picture in two splits", "A picture of the validation or test split also appears in another split, so the scores come out too high."),
    "dup-image": ("warning", "The same picture twice in one split", "Identical files under two names: they count double in training."),
    "no-label": ("info", "Pictures without a label file", "Treated as background (no object). Fine if that is intended."),
    "empty": ("info", "Empty label files", "Background pictures: no object in them."),
    "orphan": ("info", "Label files without a picture", "A .txt in labels/ with no picture of the same name. Ignored by training."),
    "no-class": ("warning", "Classes missing from a split", "A class that has no example in validation or test can't be scored there."),
    "rare": ("info", "Classes with very few examples", "Fewer than 10 boxes (or pictures) in training: hard to learn."),
    "unknown-class": ("warning", "Class folders that are not in training", "A folder in val/ or test/ whose class does not exist in train/."),
}
PER_PICTURE = {"unreadable", "bad-line", "bad-class", "outside", "tiny", "dup-box", "leak", "dup-image", "no-label", "empty"}
SIZE_EDGES = [0, 8, 16, 32, 64, 96, 128, 256, 512]      # sqrt(box area) in pixels
PER_IMAGE_EDGES = [0, 1, 2, 3, 4, 5, 6, 11, 21, 51]


def progress(frac, text):
    print(f"@@progress {max(0.0, min(1.0, frac)):.4f} {text}", flush=True)


# ------------------------------------------------------------------------------------------ opening a dataset
class Source:
    """A dataset as found on disk: its splits (id -> picture folder), class names and task."""

    def __init__(self, cfg, ref):
        self.ref = str(ref)
        self.kpt = None
        self.yaml = None
        try:
            p, name = cfg.dataset_path(self.ref)
        except SystemExit:
            p, name = Path(os.path.expanduser(self.ref)).resolve(), None
        if not p.exists():
            raise ValueError(f"{self.ref}: not found")
        self.name = name or (p.name if p.is_dir() else p.parent.name)
        if p.is_dir() and D.is_cls_root(p):
            self.task, self.path = "classify", p
            self.splits = {}
            if (p / "train").is_dir():
                self.splits["train"] = p / "train"
            v = next((p / c for c in ("val", "valid", "validation") if (p / c).is_dir()), None)
            if v is not None:
                self.splits["val"] = v
            if (p / "test").is_dir():
                self.splits["test"] = p / "test"
            names = set()
            for d in self.splits.values():
                names |= {x.name for x in d.iterdir() if x.is_dir()}
            train = sorted(x.name for x in self.splits["train"].iterdir() if x.is_dir())
            self.names = train + sorted(names - set(train))
            self.notes = []
            return
        from allyolo import labeling as LB
        proj = LB.Project(p)
        self.path = proj.yaml or proj.home
        self.yaml = proj.yaml
        self.names = list(proj.names)
        self.notes = list(proj.notes)
        self.splits = {sid: sp for sid, sp in proj.splits.items()}
        d = {}
        if proj.yaml:
            try:
                d = yaml.safe_load(proj.yaml.read_text()) or {}
            except (OSError, ValueError):
                d = {}
        self.kpt = d.get("kpt_shape")
        self.task = "pose" if self.kpt else "detect"
        seen = {}
        for sid in self.split_ids():
            k = str(self.images_dir(sid).resolve())
            if k in seen:
                self.notes.append(f"'{seen[k]}' and '{sid}' are the same folder ({k}): the scores on '{sid}' are measured on training pictures.")
            seen.setdefault(k, sid)

    @property
    def key(self):
        return hashlib.sha1(str(self.path).encode()).hexdigest()[:16]

    def split_ids(self):
        return sorted(self.splits, key=lambda s: (SPLIT_ORDER.index(s) if s in SPLIT_ORDER else 9, s))

    def images_dir(self, sid):
        sp = self.splits[sid]
        return sp if isinstance(sp, Path) else sp.images

    def files(self, sid):
        """Picture names relative to the split folder (for classification: <class>/<file>)."""
        sp = self.splits[sid]
        if isinstance(sp, Path):
            out = []
            for c in sorted(x for x in sp.iterdir() if x.is_dir()):
                for dp, dn, fn in os.walk(c):
                    dn[:] = [x for x in dn if not x.startswith(".")]
                    out += [(Path(dp) / f).relative_to(sp).as_posix() for f in fn if Path(f).suffix.lower() in D.IMG_EXT]
            return sorted(out)
        return sp.files()

    def image(self, sid, name):
        if sid not in self.splits:
            raise ValueError(f"no split {sid}")
        base = self.images_dir(sid).resolve()
        p = (base / name).resolve()
        if base not in p.parents or p.suffix.lower() not in D.IMG_EXT or not p.is_file():
            raise ValueError(f"no picture {name} in {base}")
        return p

    def label(self, sid, name):
        sp = self.splits[sid]
        return None if isinstance(sp, Path) else sp.label(name)

    def signature(self):
        """Changes when a picture or a label file is added, removed or edited."""
        h = hashlib.sha1(str(self.path).encode())
        for sid in self.split_ids():
            img = self.images_dir(sid)
            h.update(f"{sid}:{img}".encode())
            dirs = [img] + ([self.splits[sid].labels] if not isinstance(self.splits[sid], Path) else [])
            for d in dirs:
                n, mx = 0, 0
                if d.is_dir():
                    for dp, dn, fn in os.walk(d):
                        dn[:] = [x for x in dn if not x.startswith(".")]
                        try:
                            mx = max(mx, os.stat(dp).st_mtime_ns)
                        except OSError:
                            pass
                        for f in fn:
                            if f.endswith(".txt"):
                                try:
                                    mx = max(mx, os.stat(os.path.join(dp, f)).st_mtime_ns)
                                except OSError:
                                    pass
                            n += 1
                h.update(f"{d}:{n}:{mx}".encode())
        if self.yaml:
            try:
                h.update(str(self.yaml.stat().st_mtime_ns).encode())
            except OSError:
                pass
        return h.hexdigest()[:20]


# ------------------------------------------------------------------------------------------ reading one picture
def _image_head(p):
    """-> (w, h, quick hash) or (None, None, hash) when the picture cannot be opened. Only the header is read; the size
    is the one after the EXIF rotation, as Ultralytics uses it."""
    try:
        st = os.stat(p)
        with open(p, "rb") as fh:
            head = fh.read(65536)
        qh = hashlib.md5(head + str(st.st_size).encode()).hexdigest()[:16]
    except OSError:
        return None, None, None
    try:
        from PIL import Image
        with Image.open(p) as im:
            w, h = im.size
            try:
                o = im.getexif().get(274)
                if o in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:  # noqa
                pass
            if im.format == "JPEG" and st.st_size < 200:
                return None, None, qh
        return w, h, qh
    except Exception:  # noqa
        return None, None, qh


def parse_label(text, task, kpt=None):
    """-> (boxes [(c, cx, cy, w, h)], polys {box index: [x, y, ...]}, kpts {box index: [...]}, bad lines)."""
    boxes, polys, kpts, bad = [], {}, {}, 0
    nk = (int(kpt[0]) * int(kpt[1])) if kpt else 0
    for line in text.splitlines():
        s = line.split()
        if not s:
            continue
        try:
            nums = [float(x) for x in s]
        except ValueError:
            bad += 1
            continue
        if nums[0] != int(nums[0]):
            bad += 1
            continue
        c = int(nums[0])
        if kpt and len(s) == 5 + nk:
            boxes.append((c, *nums[1:5]))
            kpts[len(boxes) - 1] = nums[5:]
        elif len(s) == 5:
            boxes.append((c, *nums[1:5]))
        elif len(s) >= 7 and len(s) % 2 == 1:
            xs, ys = nums[1::2], nums[2::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            boxes.append((c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            polys[len(boxes) - 1] = nums[1:]
        else:
            bad += 1
    return boxes, polys, kpts, bad


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[3] * a[4] + b[3] * b[4] - inter + 1e-12)


def _check_boxes(boxes, nc, w, h):
    out = set()
    for i, (c, x, y, bw, bh) in enumerate(boxes):
        if c < 0 or (nc and c >= nc):
            out.add("bad-class")
        if x - bw / 2 < -0.01 or y - bh / 2 < -0.01 or x + bw / 2 > 1.01 or y + bh / 2 > 1.01 or bw <= 0 or bh <= 0:
            out.add("outside")
        if w and h and (bw * w < 2 or bh * h < 2):
            out.add("tiny")
    if 1 < len(boxes) <= 400:
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][0] == boxes[j][0] and _iou(boxes[i], boxes[j]) > 0.9:
                    out.add("dup-box")
                    return out
    return out


def _read_one(src, sid, name):
    p = src.images_dir(sid) / name
    w, h, qh = _image_head(p)
    rec = {"s": sid, "n": name, "w": w, "h": h, "q": qh, "i": []}
    if w is None:
        rec["i"].append("unreadable")
    if src.task == "classify":
        rec["c"] = name.split("/", 1)[0]
        return rec
    lf = src.label(sid, name)
    try:
        text = lf.read_text(errors="replace")
    except OSError:
        rec["l"] = "none"
        rec["b"] = []
        rec["i"].append("no-label")
        return rec
    boxes, polys, _, bad = parse_label(text, src.task, src.kpt)
    if polys and src.task == "detect":
        src.task = "segment"
    rec["b"] = [[b[0], round(b[1], 5), round(b[2], 5), round(b[3], 5), round(b[4], 5)] for b in boxes]
    rec["l"] = "ok" if boxes or bad else "empty"
    if bad:
        rec["i"].append("bad-line")
    if not boxes and not bad:
        rec["i"].append("empty")
    rec["i"] += sorted(_check_boxes(boxes, len(src.names), w, h))
    return rec


# ------------------------------------------------------------------------------------------ the scan
def cache_dir(cfg):
    return Path(cfg.root) / ".allyolo" / "dscache"


def cached_summary(cfg, src):
    """The last scan's summary (maybe out of date), without reading the pictures again."""
    try:
        return json.loads((cache_dir(cfg) / f"{src.key}.summary.json").read_text())
    except (OSError, ValueError):
        return None


def load_cached(cfg, src, sig=None):
    f = cache_dir(cfg) / f"{src.key}.json.gz"
    try:
        with gzip.open(f, "rt") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return None
    if sig is not None and d.get("signature") != sig:
        return None
    return d


def scan(cfg, ref, on_progress=None, force=False):
    """Read every picture header and label file. -> {'summary': ..., 'records': [...]}, cached until the dataset changes."""
    src = Source(cfg, ref)
    sig = src.signature()
    if not force:
        hit = load_cached(cfg, src, sig)
        if hit:
            sf = cache_dir(cfg) / f"{src.key}.summary.json"
            if not sf.exists():
                try:
                    sf.write_text(json.dumps(dict(hit["summary"], wh=[], signature=sig)))
                except OSError:
                    pass
            return hit
    t0 = time.time()
    jobs = [(sid, n) for sid in src.split_ids() for n in src.files(sid)]
    recs = [None] * len(jobs)
    on_progress = on_progress or (lambda f, t: None)
    on_progress(0.0, f"Reading {len(jobs):,} pictures")
    done = [0]

    def one(i):
        recs[i] = _read_one(src, *jobs[i])
        done[0] += 1
        if done[0] % 250 == 0:
            on_progress(done[0] / max(1, len(jobs)), f"Read {done[0]:,} of {len(jobs):,} pictures")
    with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as ex:
        list(ex.map(one, range(len(jobs))))
    orphans = []
    if src.task != "classify":
        for sid in src.split_ids():
            sp = src.splits[sid]
            have = {Path(n).with_suffix("").as_posix() for n in src.files(sid)}
            if sp.labels.is_dir() and sp.labels != sp.images:
                for f in sp.labels.rglob("*.txt"):
                    rel = f.relative_to(sp.labels).with_suffix("").as_posix()
                    if rel not in have and f.name not in ("classes.txt",):
                        orphans.append({"s": sid, "n": f.relative_to(sp.labels).as_posix()})
    _mark_duplicates(recs)
    out = {"signature": sig, "summary": summarize(src, recs, orphans, time.time() - t0), "records": recs, "orphans": orphans[:2000]}
    try:
        cache_dir(cfg).mkdir(parents=True, exist_ok=True)
        tmp = cache_dir(cfg) / f"{src.key}.tmp"
        with gzip.open(tmp, "wt") as fh:
            json.dump(out, fh)
        tmp.replace(cache_dir(cfg) / f"{src.key}.json.gz")
        (cache_dir(cfg) / f"{src.key}.summary.json").write_text(json.dumps(dict(out["summary"], wh=[], signature=sig)))
    except OSError:
        pass
    on_progress(1.0, "Done")
    return out


def _mark_duplicates(recs):
    by = {}
    for r in recs:
        if r["q"] and "unreadable" not in r["i"]:
            by.setdefault(r["q"], []).append(r)
    for group in by.values():
        if len(group) < 2:
            continue
        splits = {r["s"] for r in group}
        seen = set()
        for r in group:
            if len(splits) > 1:
                r["i"].append("leak")
            if r["s"] in seen:
                r["i"].append("dup-image")
            seen.add(r["s"])
            r["d"] = [f"{o['s']}/{o['n']}" for o in group if o is not r][:5]


def _bin(v, edges):
    for i in range(len(edges) - 1, -1, -1):
        if v >= edges[i]:
            return i
    return 0


def summarize(src, recs, orphans, seconds):
    sids = src.split_ids()
    names = src.names
    nc = len(names)
    cls_task = src.task == "classify"
    splits = {s: {"id": s, "path": str(src.images_dir(s)), "images": 0, "labeled": 0, "empty": 0, "nolabel": 0, "boxes": 0, "unreadable": 0}
              for s in sids}
    cls = {}

    def c_of(k):
        if k not in cls:
            nm = names[k] if isinstance(k, int) and 0 <= k < nc else (k if isinstance(k, str) else f"#{k} (not in the list)")
            cls[k] = {"id": k if isinstance(k, int) else (names.index(k) if k in names else -1), "name": nm,
                      "boxes": {s: 0 for s in sids}, "images": {s: 0 for s in sids}, "known": isinstance(k, int) and 0 <= k < nc or k in names}
        return cls[k]
    for i, nm in enumerate(names):
        c_of(nm if cls_task else i)
    sizes = {s: [0] * len(SIZE_EDGES) for s in sids}
    per_img = {s: [0] * len(PER_IMAGE_EDGES) for s in sids}
    coco = {s: [0, 0, 0] for s in sids}
    res = {}
    wh = []
    rng = random.Random(0)
    issues = {}
    for r in recs:
        s = r["s"]
        sp = splits[s]
        sp["images"] += 1
        if r["w"]:
            k = (r["w"], r["h"])
            res[k] = res.get(k, 0) + 1
        else:
            sp["unreadable"] += 1
        for code in r["i"]:
            issues.setdefault(code, []).append(r)
        if cls_task:
            c = c_of(r["c"])
            c["images"][s] += 1
            continue
        b = r.get("b") or []
        if r.get("l") == "none":
            sp["nolabel"] += 1
        elif not b:
            sp["empty"] += 1
        else:
            sp["labeled"] += 1
        sp["boxes"] += len(b)
        per_img[s][_bin(len(b), PER_IMAGE_EDGES)] += 1
        seen = set()
        for c, x, y, bw, bh in b:
            cc = c_of(c)
            cc["boxes"][s] += 1
            if c not in seen:
                cc["images"][s] += 1
                seen.add(c)
            if r["w"]:
                side = (bw * r["w"] * bh * r["h"]) ** 0.5 if bw > 0 and bh > 0 else 0
                sizes[s][_bin(side, SIZE_EDGES)] += 1
                coco[s][0 if side < 32 else 1 if side < 96 else 2] += 1
            if len(wh) < 4000 or rng.random() < 4000 / max(1, sp["boxes"]):
                if len(wh) >= 4000:
                    wh[rng.randrange(4000)] = [round(bw, 4), round(bh, 4), c]
                else:
                    wh.append([round(bw, 4), round(bh, 4), c])
    classes = [cls[k] for k in sorted(cls, key=lambda k: (cls[k]["id"] < 0, cls[k]["id"] if cls[k]["id"] >= 0 else 0, str(k)))]
    # dataset-level findings
    metric = "images" if cls_task else "boxes"
    missing = []
    for c in classes:
        if not c["known"]:
            continue
        for s in sids:
            if s != "train" and splits[s]["images"] and c[metric].get(s, 0) == 0 and sum(c[metric].values()) > 0:
                missing.append({"class": c["name"], "split": s})
    rare = [c["name"] for c in classes if c["known"] and "train" in sids and 0 < c[metric].get("train", 0) < 10]
    unknown = [c["name"] for c in classes if cls_task and "train" in sids and c["images"].get("train", 0) == 0 and sum(c["images"].values())]
    found = []
    for code, (sev, title, hint) in ISSUES.items():
        if code in issues:
            rs = issues[code]
            found.append({"code": code, "severity": sev, "title": title, "hint": hint, "count": len(rs),
                          "by_split": {s: sum(1 for r in rs if r["s"] == s) for s in sids}})
        elif code == "orphan" and orphans:
            found.append({"code": code, "severity": sev, "title": title, "hint": hint, "count": len(orphans),
                          "examples": [f"{o['s']}/{o['n']}" for o in orphans[:20]]})
        elif code == "no-class" and missing:
            found.append({"code": code, "severity": sev, "title": title, "hint": hint, "count": len(missing),
                          "examples": [f"{m['class']} (none in {m['split']})" for m in missing[:30]]})
        elif code == "rare" and rare:
            found.append({"code": code, "severity": sev, "title": title, "hint": hint, "count": len(rare), "examples": rare[:30]})
        elif code == "unknown-class" and unknown:
            found.append({"code": code, "severity": sev, "title": title, "hint": hint, "count": len(unknown), "examples": unknown[:30]})
    found.sort(key=lambda f: (SEV[f["severity"]], -f["count"]))
    total = sum(sp["images"] for sp in splits.values())
    return {"ref": src.ref, "name": src.name, "path": str(src.path), "task": src.task, "names": names, "nc": nc, "kpt": src.kpt,
            "notes": src.notes, "splits": [splits[s] for s in sids], "classes": classes, "images": total,
            "boxes": sum(sp["boxes"] for sp in splits.values()),
            "sizes": {"edges": SIZE_EDGES, "counts": sizes}, "coco": coco, "per_image": {"edges": PER_IMAGE_EDGES, "counts": per_img},
            "resolutions": [{"w": k[0], "h": k[1], "n": v} for k, v in sorted(res.items(), key=lambda kv: -kv[1])[:10]],
            "n_resolutions": len(res), "wh": wh, "issues": found, "seconds": round(seconds, 1),
            "scanned": time.strftime("%Y-%m-%d %H:%M")}


# ------------------------------------------------------------------------------------------ the picture browser
def pictures(scan_out, split="", cls=None, issue="", sort="name", offset=0, limit=60, q="", only=None):
    """One page of pictures. only: a set of "split/name" (e.g. the near-copies found by the leakage check)."""
    recs = scan_out["records"]
    summ = scan_out["summary"]
    cls_task = summ["task"] == "classify"
    out = []
    for r in recs:
        if split and r["s"] != split:
            continue
        if issue and issue not in r["i"]:
            continue
        if only is not None and f"{r['s']}/{r['n']}" not in only:
            continue
        if cls not in (None, ""):
            if cls_task:
                if r.get("c") != str(cls):
                    continue
            elif not any(str(b[0]) == str(cls) for b in r.get("b") or []):
                continue
        if q and q.lower() not in r["n"].lower():
            continue
        out.append(r)
    if sort == "boxes":
        out.sort(key=lambda r: -len(r.get("b") or []))
    elif sort == "few":
        out.sort(key=lambda r: len(r.get("b") or []))
    elif sort == "small":
        def small(r):
            b = r.get("b") or []
            return min(((x[3] * (r["w"] or 0) * x[4] * (r["h"] or 0)) ** 0.5 for x in b), default=1e9)
        out.sort(key=small)
    elif sort == "issues":
        out.sort(key=lambda r: (min((SEV[ISSUES[c][0]] for c in r["i"]), default=9), r["n"]))
    elif sort == "random":
        random.Random(0).shuffle(out)
    else:
        out.sort(key=lambda r: (SPLIT_ORDER.index(r["s"]) if r["s"] in SPLIT_ORDER else 9, r["n"].lower()))
    return {"total": len(out), "items": out[offset:offset + limit]}


def picture(cfg, ref, split, name):
    """One picture with everything in its label file (outlines, keypoints)."""
    src = source(cfg, ref)
    p = src.image(split, name)
    w, h, _ = _image_head(p)
    out = {"split": split, "name": name, "path": str(p), "w": w, "h": h, "bytes": p.stat().st_size, "task": src.task}
    if src.task == "classify":
        out["class"] = name.split("/", 1)[0]
        return out
    lf = src.label(split, name)
    out["label_file"] = str(lf)
    try:
        text = lf.read_text(errors="replace")
    except OSError:
        out.update(boxes=[], polys={}, kpts={}, lines=None)
        return out
    boxes, polys, kpts, bad = parse_label(text, src.task, src.kpt)
    out.update(boxes=[list(b) for b in boxes], polys={str(k): v for k, v in polys.items()}, kpts={str(k): v for k, v in kpts.items()},
               bad=bad, lines=text.splitlines()[:300], issues=sorted(_check_boxes(boxes, len(src.names), w, h)))
    return out


_sources = {}


def source(cfg, ref):
    """Source(cfg, ref), kept for half a minute: the picture browser asks for dozens of thumbnails at once."""
    k = (str(cfg.root), str(ref))
    hit = _sources.get(k)
    if hit and time.time() - hit[0] < 30:
        return hit[1]
    src = Source(cfg, ref)
    if len(_sources) > 32:
        _sources.clear()
    _sources[k] = (time.time(), src)
    return src


def thumb(cfg, ref, split, name, width=320):
    return thumb_file(source(cfg, ref).image(split, name), width)


def thumb_file(p, width=320):
    try:
        import cv2
    except ImportError:
        import io
        from PIL import Image, ImageOps
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if width and im.width > width:
                im = im.resize((width, max(1, round(im.height * width / im.width))))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=82)
            return b.getvalue()
    im = cv2.imread(str(p))
    if im is None:
        raise ValueError("cannot read the picture")
    if width and im.shape[1] > width:
        im = cv2.resize(im, (width, max(1, round(im.shape[0] * width / im.shape[1]))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes()


# ------------------------------------------------------------------------------------------ export
def exports_dir(cfg):
    return Path(cfg.root) / "datasets" / "exports"


def plan_classes(names, mapping):
    """mapping: {old index or name: new name | '' (drop)} -> (new names, {old index: new index | None})."""
    new, idx = [], {}
    for i, nm in enumerate(names):
        tgt = mapping.get(str(i), mapping.get(nm, nm))
        tgt = (tgt or "").strip() if isinstance(tgt, str) else tgt
        if not tgt:
            idx[i] = None
            continue
        if tgt not in new:
            new.append(tgt)
        idx[i] = new.index(tgt)
    return new, idx


def _put(src, dst, how):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if how == "symlink":
        dst.symlink_to(Path(src).resolve())
        return
    if how == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _classes_of(r, summ, idx, cls_task):
    """The new class numbers a picture shows (classification: its one class)."""
    if cls_task:
        k = summ["names"].index(r["c"]) if r.get("c") in summ["names"] else None
        return {idx[k]} if k is not None and idx.get(k) is not None else set()
    return {idx[int(b[0])] for b in r.get("b") or [] if idx.get(int(b[0])) is not None}


def subsample(chosen, sm, summ, idx, cls_task):
    """A random part of the pictures. sm: {n | percent, seed, balanced (every class shows up in at least `min_per_class` pictures)}.
    -> the picked records, in their original order."""
    total = len(chosen)
    n = sm.get("n")
    if not n and sm.get("percent"):
        n = round(total * float(sm["percent"]) / 100)
    n = max(1, min(total, int(n or total)))
    if n >= total:
        return list(chosen)
    rnd = random.Random(int(sm.get("seed") or 0))
    order = sorted(range(total), key=lambda i: (chosen[i]["s"], chosen[i]["n"]))
    rnd.shuffle(order)
    picked, taken = [], set()
    if sm.get("balanced", True):
        by_class = {}
        for i in order:
            for c in _classes_of(chosen[i], summ, idx, cls_task):
                by_class.setdefault(c, []).append(i)
        k = max(1, int(sm.get("min_per_class") or 10))
        k = max(1, min(k, n // (2 * max(1, len(by_class)))))          # never more than half of the sample goes to this guarantee
        have = {c: 0 for c in by_class}
        for c in sorted(by_class, key=lambda c: len(by_class[c])):    # the rarest classes first
            for i in by_class[c]:
                if have[c] >= k or len(picked) >= n:
                    break
                if i in taken:
                    continue
                taken.add(i)
                picked.append(i)
                for c2 in _classes_of(chosen[i], summ, idx, cls_task):
                    have[c2] = have.get(c2, 0) + 1
    for i in order:
        if len(picked) >= n:
            break
        if i not in taken:
            taken.add(i)
            picked.append(i)
    return [chosen[i] for i in sorted(picked)]


def export(cfg, spec):
    """Write a new dataset from `spec` (see the Edit and export tab):
      ref, out (folder name), classes {old: new name or '' to drop}, split {mode: keep | resplit, train, val, test, seed},
      skip [issue codes: pictures with these are left out], clip (clip boxes to the picture), dedupe (drop duplicate boxes),
      drop_bad (drop unreadable lines instead of leaving the picture out), backgrounds (keep pictures without objects),
      link: hardlink | copy | symlink,
      sample {n | percent, seed, balanced, min_per_class, per_split (the same share of every split, to keep the splits)},
      near {threshold (bits of the 64-bit dHash), group (new splits keep near-identical pictures together),
            skip_leak (kept splits: leave out the val / test pictures that have a near-copy in an earlier split)}.
    The dataset itself is not changed."""
    progress(0.0, "Reading the dataset")
    sc = scan(cfg, spec["ref"], on_progress=lambda f, t: progress(f * 0.2, t))
    src = Source(cfg, spec["ref"])
    summ = sc["summary"]
    out_name = "".join(ch for ch in str(spec.get("out") or "").strip() if ch.isalnum() or ch in "-_.") or f"{src.name}-copy"
    out = exports_dir(cfg) / out_name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists already: choose another name or delete it")
    if out.resolve() == Path(src.path).resolve() or Path(src.path).resolve() in out.resolve().parents:
        raise SystemExit("the export cannot go inside the dataset")
    new_names, idx = plan_classes(summ["names"], {str(k): v for k, v in (spec.get("classes") or {}).items()})
    if not new_names:
        raise SystemExit("every class is dropped: nothing left to export")
    skip = set(spec.get("skip") or [])
    if spec.get("drop_bad"):
        skip.discard("bad-line")
        skip.discard("bad-class")
    keep_bg = spec.get("backgrounds", True)
    cls_task = summ["task"] == "classify"
    near = spec.get("near") or {}
    sm = spec.get("split") or {"mode": "keep"}
    resplit = sm.get("mode") == "resplit"
    want_groups = bool(near.get("group") and resplit) or bool(near.get("skip_leak") and not resplit) or bool(near.get("audit"))
    gid_of = {}
    w0 = 0.2
    if want_groups:
        from allyolo import dsleak as DL
        thr = int(near.get("threshold", DL.DEFAULT_THRESHOLD))
        hs = DL.hashes(cfg, src, sc["records"], on_progress=lambda f, t: progress(0.2 + 0.2 * f, t))
        gl = DL.groups(hs, thr)
        gid_of = {id(r): g for r, g in zip(sc["records"], gl)}
        w0 = 0.4
    chosen, dropped = [], {}
    seen_q = {}
    for r in sc["records"]:
        why = next((c for c in r["i"] if c in skip and c not in ("dup-image", "leak")), None)
        if "unreadable" in r["i"]:
            why = "unreadable"
        if not why and "dup-image" in skip and r["q"]:
            if (r["s"], r["q"]) in seen_q:
                why = "dup-image"
            seen_q[(r["s"], r["q"])] = True
        if not why and "leak" in skip and "leak" in r["i"] and r["s"] != "train":
            why = "leak"                                     # the copies in val / test go; the training one stays
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        chosen.append(r)
    if near.get("skip_leak") and not resplit and gid_of:
        # a group of near-identical pictures stays in the first split it appears in (train, then val, then test)
        rank = lambda r: SPLIT_ORDER.index(_norm_split(r["s"])) if _norm_split(r["s"]) in SPLIT_ORDER else 9  # noqa: E731
        first = {}
        for r in chosen:
            g = gid_of.get(id(r))
            if g is not None:
                first[g] = min(first.get(g, 9), rank(r))
        kept = []
        for r in chosen:
            g = gid_of.get(id(r))
            if g is not None and rank(r) > first[g]:
                dropped["near-copy of a picture in an earlier split"] = dropped.get("near-copy of a picture in an earlier split", 0) + 1
                continue
            kept.append(r)
        chosen = kept
    if cls_task:
        chosen2 = []
        for r in chosen:
            k = summ["names"].index(r["c"]) if r["c"] in summ["names"] else None
            if k is None or idx.get(k) is None:
                dropped["class dropped"] = dropped.get("class dropped", 0) + 1
                continue
            chosen2.append(r)
        chosen = chosen2
    sample = spec.get("sample")
    if sample and (sample.get("n") or sample.get("percent")):
        before = len(chosen)
        if sample.get("per_split") and not resplit:
            # the same share of every split: the splits keep their sizes relative to each other
            share = float(sample["percent"]) / 100 if sample.get("percent") else min(1.0, int(sample["n"]) / max(1, before))
            by_split, order = {}, []
            for r in chosen:
                if r["s"] not in by_split:
                    order.append(r["s"])
                by_split.setdefault(r["s"], []).append(r)
            picked = set()
            for sid in order:
                part = by_split[sid]
                n_part = max(1, round(len(part) * share))
                for r in subsample(part, dict(sample, n=n_part, percent=None), summ, idx, cls_task):
                    picked.add(id(r))
            chosen = [r for r in chosen if id(r) in picked]
        else:
            chosen = subsample(chosen, sample, summ, idx, cls_task)
        if len(chosen) < before:
            dropped["not in the random sample"] = before - len(chosen)
    # splits
    target = {}
    if resplit and near.get("group") and gid_of:
        from allyolo import dsleak as DL
        fr = [max(0.0, float(sm.get(k) or 0)) for k in SPLIT_ORDER]
        tot = sum(fr) or 1.0
        fr = [f / tot for f in fr]
        units, at = [], {}
        for r in sorted(chosen, key=lambda r: (r["s"], r["n"])):
            g = gid_of.get(id(r))
            if g is None:
                units.append([r])
            elif g in at:
                units[at[g]].append(r)
            else:
                at[g] = len(units)
                units.append([r])
        cl = (lambda r: _classes_of(r, summ, idx, cls_task)) if sm.get("stratify", True) else (lambda r: ())
        target = DL.assign_groups(units, fr, cl, seed=int(sm.get("seed") or 0))
    elif resplit:
        fr = [max(0.0, float(sm.get(k) or 0)) for k in SPLIT_ORDER]
        tot = sum(fr) or 1.0
        fr = [f / tot for f in fr]
        rs = list(chosen)
        rs.sort(key=lambda r: (r["s"], r["n"]))
        rnd = random.Random(int(sm.get("seed") or 0))
        rnd.shuffle(rs)
        groups = [rs]
        if sm.get("stratify"):
            # pictures grouped by their rarest class, each group cut by the same fractions: every class reaches val and test in proportion
            freq = {}
            for r in rs:
                for c in _classes_of(r, summ, idx, cls_task):
                    freq[c] = freq.get(c, 0) + 1
            g = {}
            for r in rs:
                cs = _classes_of(r, summ, idx, cls_task)
                g.setdefault(min(cs, key=lambda c: (freq[c], c)) if cs else -1, []).append(r)
            groups = [g[k] for k in sorted(g)]
        if not sm.get("stratify"):
            n = len(rs)
            a, b = round(n * fr[0]), round(n * (fr[0] + fr[1]))
            for i, r in enumerate(rs):
                target[id(r)] = "train" if i < a else "val" if i < b else "test"
        else:
            # one picture after the other goes to the part that is furthest below its share: inside each group of
            # pictures the parts come out in proportion, and what a small group cannot give exactly carries over to the next
            got, t = [0, 0, 0], 0
            for grp in groups:
                for r in grp:
                    t += 1
                    j = max(range(3), key=lambda j: (fr[j] * t - got[j], -j))
                    got[j] += 1
                    target[id(r)] = SPLIT_ORDER[j]
    else:
        for r in chosen:
            target[id(r)] = {"valid": "val", "validation": "val"}.get(r["s"], r["s"])
    how = spec.get("link") or "hardlink"
    counts, written = {}, set()
    n = len(chosen)
    names_used = {}
    for i, r in enumerate(chosen):
        sp = target[id(r)]
        img = src.images_dir(r["s"]) / r["n"]
        rel = r["n"]
        key = (sp, rel.lower())
        if key in names_used:                       # two splits merged into one with the same file name
            rel = f"{Path(rel).parent.as_posix()}/{r['s']}_{Path(rel).name}".lstrip("./")
        names_used[(sp, rel.lower())] = True
        if cls_task:
            k = summ["names"].index(r["c"])
            rel = f"{new_names[idx[k]]}/{Path(rel).name}"
            _put(img, out / sp / rel, how)
        else:
            lines = _rewrite_label(src, r, idx, spec)
            if lines is None:
                dropped["bad-line"] = dropped.get("bad-line", 0) + 1
                continue
            if not lines and not keep_bg:
                dropped["no object left"] = dropped.get("no object left", 0) + 1
                continue
            _put(img, out / sp / "images" / rel, how)
            lab = out / sp / "labels" / Path(rel).with_suffix(".txt")
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("".join(x + "\n" for x in lines))
        counts[sp] = counts.get(sp, 0) + 1
        written.add(id(r))
        if i % 200 == 0:
            progress(w0 + (1 - w0) * i / max(1, n), f"Writing {i:,} of {n:,} pictures")
    if not cls_task:
        y = {"path": str(out), **{sp: f"{sp}/images" for sp in SPLIT_ORDER if sp in counts}, "nc": len(new_names), "names": new_names}
        if summ.get("kpt"):
            y["kpt_shape"] = summ["kpt"]
            try:
                fi = (yaml.safe_load(Path(src.yaml).read_text()) or {}).get("flip_idx")
                if fi:
                    y["flip_idx"] = fi
            except (OSError, ValueError, TypeError):
                pass
        (out / "data.yaml").write_text(yaml.safe_dump(y, sort_keys=False, allow_unicode=True))
    info = {"source": str(src.path), "source_name": src.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "spec": spec,
            "names": new_names, "pictures": counts, "left_out": dropped, "link": how}
    if sample and (sample.get("n") or sample.get("percent")):
        info["sample"] = sample
    if gid_of:
        # leakage audit of what was written: groups of near-identical pictures that span two splits (0 = leakage-free)
        span = defaultdict(set)
        for r in chosen:
            g = gid_of.get(id(r))
            if g is not None and id(r) in written:
                span[g].add(target[id(r)])
        info["leakage"] = {"threshold": thr, "groups": len(span), "crossing": sum(1 for v in span.values() if len(v) > 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "allyolo-export.json").write_text(json.dumps(info, indent=1))
    progress(1.0, "Ready", )
    print(f"Wrote {sum(counts.values()):,} pictures to {out}: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    if dropped:
        print("Left out: " + ", ".join(f"{k} {v:,}" for k, v in dropped.items()), flush=True)
    if info.get("leakage"):
        lk = info["leakage"]
        print(f"Leakage audit (dHash, {lk['threshold']} bits): {lk['crossing']:,} of {lk['groups']:,} groups of near-identical pictures span two splits"
              + (" - leakage-free." if not lk["crossing"] else "."), flush=True)
    return info


def _norm_split(s):
    return {"valid": "val", "validation": "val"}.get(s, s)


def _rewrite_label(src, r, idx, spec):
    lf = src.label(r["s"], r["n"])
    try:
        text = lf.read_text(errors="replace")
    except OSError:
        return []
    out, boxes = [], []
    nc = len(src.names)
    for line in text.splitlines():
        s = line.split()
        if not s:
            continue
        try:
            nums = [float(x) for x in s]
        except ValueError:
            if spec.get("drop_bad"):
                continue
            return None
        c = int(nums[0]) if nums[0] == int(nums[0]) else -1
        if c < 0 or c >= nc:
            if spec.get("drop_bad"):
                continue
            return None
        if idx.get(c) is None:
            continue
        rest = nums[1:]
        if len(s) == 5:
            x, y, w, h = rest
            if spec.get("clip"):
                x1, y1, x2, y2 = max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)
                if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
                    continue
                x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            b = (idx[c], x, y, w, h)
            if spec.get("dedupe") and any(o[0] == b[0] and _iou(o, b) > 0.9 for o in boxes):
                continue
            boxes.append(b)
            out.append(f"{idx[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        else:
            if spec.get("clip") and len(s) % 2 == 1 and not src.kpt:
                rest = [min(1.0, max(0.0, v)) for v in rest]
            out.append(" ".join([str(idx[c])] + [f"{v:.6g}" for v in rest]))
    return out


def list_exports(cfg):
    out = []
    d = exports_dir(cfg)
    if d.is_dir():
        for f in sorted(d.glob("*/allyolo-export.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                info = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            ref = f.parent / "data.yaml" if (f.parent / "data.yaml").exists() else f.parent
            out.append({"ref": str(ref), "title": f.parent.name, "source": info.get("source_name"), "created": info.get("created"),
                        "pictures": info.get("pictures"), "names": info.get("names")})
    return out


def delete_export(cfg, name):
    d = exports_dir(cfg) / Path(str(name)).name
    if not (d / "allyolo-export.json").exists():
        raise ValueError("not an export")
    shutil.rmtree(d)
