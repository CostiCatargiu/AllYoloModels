"""Open Images V7 (Google): only the classes you choose, saved as a YOLO dataset.

Open Images has 600 classes with boxes (1.9 M pictures) and about 20,000 classes of image-level labels (9 M pictures,
https://storage.googleapis.com/openimages/web/index.html, https://github.com/openimages/dataset). Like the OIDv4 ToolKit
(https://github.com/EscVM/OIDv4_ToolKit) this downloads the pictures of a few classes only, but writes YOLO labels and a
data.yaml directly (or class folders for classification), so the result trains as it is.

How: the annotation lists are read once per split and class straight from Google (the train box list is about 2 GB: it is
streamed, never saved whole) and the rows of the chosen classes are kept in datasets/openimages/_index/, so asking for the
same classes again, or a larger limit, reads nothing. The pictures come from the public open-images-dataset bucket
(the CVDF copy the official downloader.py uses). A stopped download resumes: pictures already on the disk are kept.

A folder the OIDv4 ToolKit downloaded (OID/Dataset/<split>/<class>/ with Label/*.txt, "name left top right bottom" in
pixels) is converted with import_oid(). Licence: the annotations are CC BY 4.0 (Google); the pictures are listed as
CC BY 2.0, check each one's own licence before you publish it.
"""
import csv
import io
import json
import os
import random
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from allyolo import benchmarks as B

BASE = "https://storage.googleapis.com/openimages"
CLASS_LISTS = {"boxes": f"{BASE}/v7/oidv7-class-descriptions-boxable.csv", "labels": f"{BASE}/v7/oidv7-class-descriptions.csv"}
LISTS = {
    "boxes": {"train": f"{BASE}/v6/oidv6-train-annotations-bbox.csv",
              "validation": f"{BASE}/v5/validation-annotations-bbox.csv",
              "test": f"{BASE}/v5/test-annotations-bbox.csv"},
    "labels": {"train": f"{BASE}/v7/oidv7-train-annotations-human-imagelabels.csv",
               "validation": f"{BASE}/v7/oidv7-val-annotations-human-imagelabels.csv",
               "test": f"{BASE}/v7/oidv7-test-annotations-human-imagelabels.csv"},
}
# the size of each list, for the page (it is read once per class and split)
LIST_MB = {"boxes": {"train": 2300, "validation": 25, "test": 77}, "labels": {"train": 1100, "validation": 25, "test": 75}}
PICTURE = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
SPLITS = ("train", "validation", "test")
YOLO_SPLIT = {"train": "train", "validation": "val", "test": "test"}
MARKER = ".allyolo-openimages.json"
BOX_COLS = ("ImageID", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside")
LABEL_COLS = ("ImageID", "Confidence")
WORKERS = 16


class OpenImagesError(Exception):
    pass


def root(cfg):
    return Path(cfg.root) / "datasets" / "openimages"


def _index(cfg):
    return root(cfg) / "_index"


def _get(url, timeout=60):
    import urllib.request
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "AllYolo"}), timeout=timeout)


# --------------------------------------------------------------------------------------------- the classes
def classes(cfg, kind="boxes"):
    """[{id: '/m/01yrx', name: 'Cat'}] of the 600 box classes (kind='boxes') or of every image-level class ('labels')."""
    if kind not in CLASS_LISTS:
        raise OpenImagesError("kind is boxes or labels")
    f = _index(cfg) / f"classes-{kind}.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            with _get(CLASS_LISTS[kind]) as r:
                data = r.read()
        except Exception as e:  # noqa
            raise OpenImagesError(f"Could not read the Open Images class list ({e}). Is this computer online?") from None
        tmp = f.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(f)
    out = []
    for row in csv.reader(io.StringIO(f.read_text(encoding="utf-8"))):
        if len(row) >= 2 and row[0] != "LabelName" and row[0].startswith("/"):
            out.append({"id": row[0], "name": row[1]})
    return out


def find(cfg, wanted, kind="boxes"):
    """Class names (any case) or ids ('/m/01yrx') -> [{id, name}] in the order given; unknown ones raise with suggestions."""
    known = classes(cfg, kind)
    by_name = {c["name"].lower(): c for c in known}
    by_id = {c["id"]: c for c in known}
    out, missing = [], []
    for w in wanted:
        w = str(w).strip()
        if not w:
            continue
        c = by_id.get(w) or by_name.get(w.lower()) or by_name.get(w.lower().replace("_", " "))
        if c is None:
            missing.append(w)
        elif c not in out:
            out.append(c)
    if missing:
        hints = []
        for m in missing:
            near = [c["name"] for c in known if m.lower() in c["name"].lower()][:5]
            hints.append(f"{m}" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        raise OpenImagesError(f"Not an Open Images {'box ' if kind == 'boxes' else ''}class: " + "; ".join(hints))
    if not out:
        raise OpenImagesError("Choose at least one class.")
    return out


# --------------------------------------------------------------------------------------------- the annotation lists
def _cache_file(cfg, kind, split, mid):
    return _index(cfg) / kind / split / (mid.strip("/").replace("/", "_") + ".csv")


def _scanned(cfg, kind, split):
    f = _index(cfg) / kind / split / "scanned.json"
    try:
        return set(json.loads(f.read_text()).get("classes", []))
    except (OSError, ValueError):
        return set()


def _scan(cfg, kind, split, mids, step=(0.0, 1.0)):
    """Read Google's list of one split once and keep the rows of `mids` (one small csv per class)."""
    lo, hi = step
    url = LISTS[kind][split]
    want = {m.encode(): m for m in mids}
    rows = {m: [] for m in mids}
    cols = BOX_COLS if kind == "boxes" else LABEL_COLS
    t0 = time.time()
    try:
        with _get(url, timeout=120) as r:
            total = int(r.headers.get("Content-Length") or 0) or LIST_MB[kind][split] * 1 << 20
            header = r.readline()
            done = len(header)
            names = header.decode("utf-8").strip().split(",")
            try:
                idx = [names.index(c) for c in cols]
                li = names.index("LabelName")
            except ValueError:
                raise OpenImagesError(f"Unexpected columns in {url}: {names[:6]} …") from None
            for raw in r:
                done += len(raw)
                parts = raw.split(b",", li + 1)
                m = want.get(parts[li]) if len(parts) > li else None
                if m is not None:
                    f = raw.decode("utf-8").rstrip("\r\n").split(",")
                    rows[m].append([f[i] for i in idx])
                if (done & 0xFFFFF) < len(raw):          # about once per MB
                    rate = done / max(1e-3, time.time() - t0)
                    B.progress(lo + (hi - lo) * min(1.0, done / total),
                               f"Reading the {split} {'box' if kind == 'boxes' else 'label'} list: {B._mb(done)} of {B._mb(total)}, {B._mb(rate)}/s")
    except OpenImagesError:
        raise
    except Exception as e:  # noqa
        raise OpenImagesError(f"Reading {url} stopped: {e}") from None
    for m, rs in rows.items():
        f = _cache_file(cfg, kind, split, m)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".part")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(rs)
        tmp.replace(f)
    sf = _index(cfg) / kind / split / "scanned.json"
    sf.write_text(json.dumps({"url": url, "classes": sorted(_scanned(cfg, kind, split) | set(mids)), "date": time.strftime("%Y-%m-%d %H:%M")}))


def rows(cfg, kind, split, mids, step=(0.0, 1.0)):
    """{mid: [row dict]} for one split, reading Google's list only for the classes not kept yet."""
    todo = [m for m in mids if m not in _scanned(cfg, kind, split) or not _cache_file(cfg, kind, split, m).exists()]
    if todo:
        _scan(cfg, kind, split, todo, step)
    out = {}
    for m in mids:
        with open(_cache_file(cfg, kind, split, m), newline="") as fh:
            out[m] = list(csv.DictReader(fh))
    return out


# --------------------------------------------------------------------------------------------- choosing the pictures
def choose(per_class, limit, seed=0):
    """per_class: {mid: set of picture ids}. At most `limit` pictures per class (None: all), rarest class first, a picture
    counting for every chosen class it shows. -> sorted list of picture ids."""
    rnd = random.Random(seed)
    chosen = set()
    for m in sorted(per_class, key=lambda k: len(per_class[k])):
        ids = sorted(per_class[m])
        if limit is None or len(ids) <= limit:
            chosen.update(ids)
            continue
        have = len(chosen & per_class[m])
        rnd.shuffle(ids)
        for i in ids:
            if have >= limit:
                break
            if i not in chosen:
                chosen.add(i)
                have += 1
    return sorted(chosen)


def _one(split, pid, dst):
    if dst.exists() and dst.stat().st_size > 0:
        return True
    tmp = dst.with_suffix(".part")
    for attempt in range(3):
        try:
            with _get(PICTURE.format(split=split, id=pid), timeout=40) as r:
                data = r.read()
            if data[:2] != b"\xff\xd8":
                return False
            tmp.write_bytes(data)
            tmp.replace(dst)
            return True
        except Exception as e:  # noqa
            if getattr(e, "code", None) in (403, 404):
                return False
            time.sleep(1 + attempt)
    return False


def fetch_pictures(split, ids, folder, step=(0.0, 1.0), workers=WORKERS):
    """Download the pictures (kept ones are skipped). -> set of ids that are on the disk."""
    lo, hi = step
    folder.mkdir(parents=True, exist_ok=True)
    ok, n = set(), len(ids)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_one, split, i, folder / f"{i}.jpg"): i for i in ids}
        for k, f in enumerate(as_completed(futs), 1):
            if f.result():
                ok.add(futs[f])
            B.progress(lo + (hi - lo) * k / max(1, n), f"Downloading the {split} pictures: {k:,} of {n:,}" + (f" ({k - len(ok)} missing)" if k > len(ok) else ""))
    return ok


# --------------------------------------------------------------------------------------------- the dataset
def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text).strip()).strip("-.")[:60] or "openimages"


def get(cfg, wanted, kind="boxes", splits=("train", "validation"), limit=500, name=None, group_of=True, depiction=True, seed=0):
    """Download the pictures of `wanted` classes. kind='boxes': a YOLO detection dataset (images/, labels/, data.yaml);
    kind='labels': classification folders (train/<class>/, val/<class>/), human-verified labels only, and pictures that show
    more than one of the chosen classes left out. group_of / depiction False: pictures with a group-of box (one box over many
    objects) or a depiction (a drawing, a toy) of a chosen class are left out."""
    if kind not in LISTS:
        raise OpenImagesError("kind is boxes (detection) or labels (classification)")
    splits = [s for s in SPLITS if s in set(splits)]
    if not splits:
        raise OpenImagesError("Choose at least one split: train, validation or test.")
    if kind == "labels" and "train" not in splits:
        raise OpenImagesError("A classification dataset needs the train split.")
    limit = None if limit in (None, 0, "", "all") else max(1, int(limit))
    B.progress(0.0, "Reading the Open Images class list", force=True)
    cls = find(cfg, wanted, kind)
    mids = [c["id"] for c in cls]
    names = [c["name"] for c in cls]
    name = safe_name(name or "-".join(n.lower() for n in names[:4]) + ("-boxes" if kind == "boxes" else "-labels"))
    dest = root(cfg) / name
    old = _meta(dest)
    if old and (old.get("kind") != kind or old.get("classes") != names):
        raise OpenImagesError(f"{dest.name} already holds other classes ({', '.join(old.get('classes', []))}). Choose another name.")
    dest.mkdir(parents=True, exist_ok=True)
    counts, missing, left_out = {}, {}, {}
    share = 1.0 / len(splits)
    for si, sp in enumerate(splits):
        base = si * share
        rs = rows(cfg, kind, sp, mids, (base, base + share * 0.45))
        ys = YOLO_SPLIT[sp]
        if kind == "boxes":
            boxes, per_class, bad = {}, {m: set() for m in mids}, set()
            for k, m in enumerate(mids):
                for r in rs[m]:
                    if (not group_of and r["IsGroupOf"] == "1") or (not depiction and r["IsDepiction"] == "1"):
                        bad.add(r["ImageID"])
                    boxes.setdefault(r["ImageID"], []).append((k, r))
                    per_class[m].add(r["ImageID"])
            for m in mids:
                per_class[m] -= bad
            ids = choose(per_class, limit, seed)
            left_out[sp] = len(bad)
            got = fetch_pictures(sp, ids, dest / "images" / ys, (base + share * 0.45, base + share))
            ld = dest / "labels" / ys
            ld.mkdir(parents=True, exist_ok=True)
            for i in got:
                lines = []
                for k, r in boxes[i]:
                    x1, x2 = max(0.0, float(r["XMin"])), min(1.0, float(r["XMax"]))
                    y1, y2 = max(0.0, float(r["YMin"])), min(1.0, float(r["YMax"]))
                    if x2 > x1 and y2 > y1:
                        lines.append(f"{k} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
                (ld / f"{i}.txt").write_text("\n".join(lines) + "\n")
        else:
            per_class = {m: {r["ImageID"] for r in rs[m] if r["Confidence"] in ("1", "1.0")} for m in mids}
            seen = {}
            for m in mids:
                for i in per_class[m]:
                    seen[i] = seen.get(i, 0) + 1
            both = {i for i, n in seen.items() if n > 1}
            for m in mids:
                per_class[m] -= both
            left_out[sp] = len(both)
            got, ids = set(), []
            for k, m in enumerate(mids):
                pick = choose({m: per_class[m]}, limit, seed)
                ids += pick
                sub = (base + share * (0.45 + 0.55 * k / len(mids)), base + share * (0.45 + 0.55 * (k + 1) / len(mids)))
                got |= fetch_pictures(sp, pick, dest / ys / safe_name(names[k]), sub)
        # a run with a smaller limit or other filters than before: the pictures it did not choose go
        keep = {f"{i}" for i in got}
        for f in ((dest / "images" / ys).glob("*") if kind == "boxes" else (dest / ys).glob("*/*")):
            if f.is_file() and f.stem not in keep:
                f.unlink()
                if kind == "boxes":
                    (dest / "labels" / ys / f"{f.stem}.txt").unlink(missing_ok=True)
        counts[ys] = len(got)
        missing[ys] = len(ids) - len(got)
    if kind == "boxes":
        import yaml
        y = {"path": str(dest), "train": "images/train" if "train" in splits else f"images/{YOLO_SPLIT[splits[0]]}",
             "val": "images/val" if "validation" in splits else ("images/train" if "train" in splits else f"images/{YOLO_SPLIT[splits[0]]}")}
        if "test" in splits:
            y["test"] = "images/test"
        y["names"] = dict(enumerate(names))
        (dest / "data.yaml").write_text("# Open Images V7, " + ", ".join(names) + " (made by AllYolo)\n" + yaml.safe_dump(y, sort_keys=False))
    meta = {"title": ", ".join(names), "kind": kind, "task": "detect" if kind == "boxes" else "classify", "classes": names, "ids": mids,
            "splits": counts, "missing": missing, "left_out": left_out, "limit": limit, "group_of": group_of, "depiction": depiction,
            "images": sum(counts.values()), "downloaded": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "Open Images V7",
            "url": "https://storage.googleapis.com/openimages/web/index.html"}
    (dest / MARKER).write_text(json.dumps(meta, indent=1))
    B.progress(1.0, f"Ready: {meta['images']:,} pictures in {dest.name}", force=True)
    return dest, meta


def _meta(d):
    try:
        return json.loads((Path(d) / MARKER).read_text())
    except (OSError, ValueError):
        return None


def list_downloads(cfg):
    out = []
    r = root(cfg)
    if not r.is_dir():
        return out
    for d in sorted(r.iterdir()):
        m = _meta(d) if d.is_dir() and not d.name.startswith("_") else None
        if m:
            ref = d if m.get("task") == "classify" else d / "data.yaml"
            out.append(dict(m, name=d.name, folder=str(d), ref=str(ref)))
    return out


def delete(cfg, name):
    d = root(cfg) / name
    if name.startswith("_") or not (d / MARKER).exists() or d.resolve().parent != root(cfg).resolve():
        raise OpenImagesError("Not an Open Images download.")
    shutil.rmtree(d)


def index_info(cfg):
    """What is kept of Google's lists: {kind: {split: [class ids]}} and the space it takes."""
    out, size = {}, 0
    for kind in LISTS:
        for sp in SPLITS:
            s = _scanned(cfg, kind, sp)
            if s:
                out.setdefault(kind, {})[sp] = sorted(s)
    if _index(cfg).is_dir():
        size = sum(f.stat().st_size for f in _index(cfg).rglob("*") if f.is_file())
    return {"lists": out, "bytes": size}


# --------------------------------------------------------------------------------------------- an OIDv4 ToolKit folder
def _oid_line(line):
    """'Human face 12.5 30 200.25 310' -> ('Human face', 12.5, 30.0, 200.25, 310.0) or None."""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in parts[-4:])
    except ValueError:
        return None
    return " ".join(parts[:-4]).replace("_", " "), x1, y1, x2, y2


def import_oid(cfg, folder, name=None):
    """A folder written by the OIDv4 ToolKit (OID/, OID/Dataset/ or one split of it) -> a YOLO dataset beside the Open
    Images downloads. Pictures are hard-linked (copied when that is not possible); a picture found under several class
    folders gets the boxes of all of them once."""
    from PIL import Image
    src = Path(os.path.expanduser(str(folder))).resolve()
    if (src / "Dataset").is_dir():
        src = src / "Dataset"
    if src.name.lower() in SPLITS and not any((src / s).is_dir() for s in SPLITS):
        split_dirs = {src.name.lower(): src}
    else:
        split_dirs = {s: src / s for s in SPLITS if (src / s).is_dir()}
    if not split_dirs:
        raise OpenImagesError(f"No train/, validation/ or test/ folder in {src} (the OIDv4 ToolKit writes OID/Dataset/<split>/<class>/).")
    pics = {}            # (split, stem) -> {"img": path, "boxes": set}
    names = []
    for sp, sd in split_dirs.items():
        for cd in sorted(p for p in sd.iterdir() if p.is_dir()):
            lab = cd / "Label"
            for im in sorted(cd.iterdir()):
                if im.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                e = pics.setdefault((sp, im.stem), {"img": im, "boxes": set()})
                lf = lab / f"{im.stem}.txt"
                if lf.exists():
                    for line in lf.read_text(errors="replace").splitlines():
                        b = _oid_line(line)
                        if b:
                            if b[0] not in names:
                                names.append(b[0])
                            e["boxes"].add(b)
    if not pics:
        raise OpenImagesError(f"No pictures under {src}.")
    names.sort(key=str.lower)
    dest = root(cfg) / safe_name(name or f"oid-{src.parent.name if src.name == 'Dataset' else src.name}")
    if dest.exists():
        raise OpenImagesError(f"{dest} already exists. Choose another name.")
    counts = {}
    try:
        for k, ((sp, stem), e) in enumerate(sorted(pics.items())):
            ys = YOLO_SPLIT[sp]
            idir, ldir = dest / "images" / ys, dest / "labels" / ys
            idir.mkdir(parents=True, exist_ok=True)
            ldir.mkdir(parents=True, exist_ok=True)
            dst = idir / e["img"].name
            try:
                os.link(e["img"], dst)
            except OSError:
                shutil.copy2(e["img"], dst)
            with Image.open(e["img"]) as im:
                w, h = im.size
            lines = []
            for n, x1, y1, x2, y2 in sorted(e["boxes"]):
                x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
                y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
                if x2 > x1 and y2 > y1:
                    lines.append(f"{names.index(n)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (ldir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[ys] = counts.get(ys, 0) + 1
            if k % 200 == 0:
                B.progress(k / len(pics), f"Converting: {k:,} of {len(pics):,} pictures")
        import yaml
        have = [s for s in ("train", "val", "test") if s in counts]
        y = {"path": str(dest), "train": f"images/{'train' if 'train' in counts else have[0]}",
             "val": f"images/{'val' if 'val' in counts else ('test' if 'test' in counts else have[0])}"}
        if "test" in counts:
            y["test"] = "images/test"
        y["names"] = dict(enumerate(names))
        (dest / "data.yaml").write_text(f"# converted from the OIDv4 ToolKit folder {src} (made by AllYolo)\n" + yaml.safe_dump(y, sort_keys=False))
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    meta = {"title": ", ".join(names), "kind": "boxes", "task": "detect", "classes": names, "splits": counts, "images": sum(counts.values()),
            "downloaded": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "OIDv4 ToolKit folder", "from": str(src),
            "url": "https://github.com/EscVM/OIDv4_ToolKit"}
    (dest / MARKER).write_text(json.dumps(meta, indent=1))
    B.progress(1.0, f"Ready: {meta['images']:,} pictures in {dest.name}", force=True)
    return dest, meta
