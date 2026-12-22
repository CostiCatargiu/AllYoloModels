"""A review queue: which pictures to look at, in which order, and why. It comes from a CSV with an `image` column, for example the list a
model-vs-labels comparison writes. Without a queue the page simply lists every picture.

Recognised columns (all but `image` are optional; one picture may appear in several rows):
  image | img          picture name, as in the dataset
  priority | review_score | conf     a number, the highest per picture wins ("how much does this picture need a look")
  reasons              reasons separated by |
  type                 add, remove, relabel, ...: becomes a reason, and the row is described as "add knife conf 0.93 <note>"
  cls_old, cls_new, conf, note       used for that description
  detail               free text shown under "Why this image"
A queue lives in <home>/.allyolo/queues/<id>/ as meta.json + queue.json.
"""
import csv
import json
import re
import threading
import time
import uuid
from pathlib import Path

from allyolo import labeling as LB
from allyolo.labeling import LabelError

_lock = threading.RLock()
_cache = {}


def queues_dir(proj):
    return proj.state_dir / "queues"


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-")[:40] or "queue"


def read_meta(proj, qid):
    try:
        return json.loads((queues_dir(proj) / qid / "meta.json").read_text())
    except (OSError, ValueError):
        return None


def list_queues(proj):
    out = []
    d = queues_dir(proj)
    if d.is_dir():
        for x in sorted(d.iterdir(), reverse=True):
            m = read_meta(proj, x.name) if x.is_dir() else None
            if m:
                out.append(m)
    return out


def delete_queue(proj, qid):
    d = (queues_dir(proj) / qid).resolve()
    if d.parent != queues_dir(proj).resolve():
        raise LabelError("Not a queue.")
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    _cache.pop(str(d), None)


class Queue:
    def __init__(self, meta, order, info):
        self.meta, self.order, self.info = meta, order, info          # info: name -> [priority, [reasons], [details]]


def load(proj, qid):
    d = queues_dir(proj) / qid
    f = d / "queue.json"
    if not f.is_file():
        raise LabelError("This queue is gone.")
    mt = f.stat().st_mtime_ns
    with _lock:
        hit = _cache.get(str(f))
        if hit and hit[0] == mt:
            return hit[1]
        data = json.loads(f.read_text())
        q = Queue(read_meta(proj, qid) or {"id": qid}, data["order"], data["info"])
        _cache.clear()
        _cache[str(f)] = (mt, q)
        return q


def _describe(r):
    t = (r.get("type") or "").strip()
    if t == "relabel":
        what = f"{r.get('cls_old', '')}->{r.get('cls_new', '')}"
    else:
        what = r.get("cls_new") or r.get("cls_old") or ""
    conf = f"conf {r['conf']}" if r.get("conf") else ""
    return " ".join(x for x in (t, what, conf, (r.get("note") or "").strip()) if x)


def import_csv(proj, split_id, path):
    """-> meta. Pictures are matched by their name in the split (or by file name when that is unique)."""
    f = Path(path).expanduser().resolve()
    if not f.is_file():
        raise LabelError(f"{f} is not a file.")
    sp = proj.split(split_id)
    names = sp.files()
    exact = set(names)
    base = {}
    for n in names:
        base.setdefault(Path(n).name, []).append(n)
    info, order, missing, rows = {}, [], 0, 0
    try:
        fh = open(f, newline="", encoding="utf-8-sig")
    except OSError as e:
        raise LabelError(f"Cannot read {f.name}: {e}")
    with fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames or not ({"image", "img"} & set(rd.fieldnames)):
            raise LabelError(f"{f.name} needs a column called 'image' with the picture names.")
        for r in rd:
            img = (r.get("image") or r.get("img") or "").strip()
            if not img:
                continue
            rows += 1
            same = base.get(Path(img).name, [])
            name = img if img in exact else (same[0] if len(same) == 1 else None)
            if name is None:
                missing += 1
                continue
            if name not in info:
                info[name] = [0.0, [], []]
                order.append(name)
            e = info[name]
            for k in ("priority", "review_score", "conf"):
                if r.get(k):
                    try:
                        e[0] = max(e[0], float(r[k]))
                    except ValueError:
                        pass
                    break
            for rs in (r.get("reasons") or "").split("|"):
                rs = rs.strip()
                if rs and rs not in e[1]:
                    e[1].append(rs)
            t = (r.get("type") or "").strip()
            if t:
                if t not in e[1]:
                    e[1].append(t)
                d = _describe(r)
                if d:
                    e[2].append(d)
            elif (r.get("detail") or "").strip():
                e[2].append(r["detail"].strip())
    if not order:
        raise LabelError(f"None of the {rows} rows in {f.name} names a picture of '{sp.id}'." if rows else f"{f.name} has no rows.")
    reasons = {}
    for v in info.values():
        for rs in v[1]:
            reasons[rs] = reasons.get(rs, 0) + 1
    qid = f"{_slug(f.stem)}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    d = queues_dir(proj) / qid
    d.mkdir(parents=True)
    meta = {"id": qid, "title": f.stem, "source": str(f), "split": sp.id, "images": len(order), "rows": rows, "missing": missing,
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])), "has_priority": any(v[0] for v in info.values()),
            "created": time.strftime("%Y-%m-%d %H:%M")}
    (d / "queue.json").write_text(json.dumps({"order": order, "info": info}))
    (d / "meta.json").write_text(json.dumps(meta))
    return meta


# ------------------------------------------------------------------------------------------ find review files
_SKIP_DIRS = {"venv", "env", "node_modules", "site-packages", "__pycache__", "images", "labels", "runs", "dist", "build", "snap", "trash", "lib", "lib64", "bin"}


def discover(proj, split_id, roots, seconds=12.0, max_depth=8):
    """Look through the browsable folders for review queues (CSV with an image column) and prediction files (.jsonl with "preds") that
    name pictures of this split. -> [{kind: 'queue'|'preds', path, name, folder, rows, matches, mtime}], best match first."""
    import os
    sp = proj.split(split_id)
    names = sp.files()
    exact = set(names)
    base = set(Path(n).name for n in names)
    if not names:
        return {"found": [], "searched": [str(r) for r in roots], "complete": True, "total": 0}
    t_end = time.time() + seconds
    found, complete = [], True

    def hit(img):
        return img in exact or Path(img).name in base

    def look_csv(f):
        with open(f, newline="", encoding="utf-8-sig") as fh:
            rd = csv.DictReader(fh)
            cols = set(rd.fieldnames or [])
            col = "image" if "image" in cols else ("img" if "img" in cols else None)
            if not col:
                return None
            rows, seen = 0, set()
            for r in rd:
                img = (r.get(col) or "").strip()
                if img:
                    rows += 1
                    if hit(img):
                        seen.add(Path(img).name)
                if rows >= 400000:
                    break
            return rows, len(seen)

    def look_jsonl(f):
        rows, seen = 0, set()
        with open(f, encoding="utf-8-sig") as fh:
            for i, line in enumerate(fh):
                if i == 0:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        return None
                    if not isinstance(r, dict) or not (("img" in r or "image" in r or "name" in r) and ("preds" in r or "d" in r)):
                        return None
                if i >= 100000:
                    break
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                img = str(r.get("img") or r.get("image") or r.get("name") or "")
                rows += 1
                if img and hit(img):
                    seen.add(Path(img).name)
        return (rows, len(seen)) if rows else None

    stack = [(Path(r), 0) for r in roots]
    done = set()
    while stack:
        if time.time() > t_end:
            complete = False
            break
        d, depth = stack.pop()
        try:
            rd_ = d.resolve()
            if rd_ in done:
                continue
            done.add(rd_)
            with os.scandir(d) as it:
                entries = list(it)
        except OSError:
            continue
        if len(entries) > 4000:                    # a folder of pictures, not of results
            continue
        for e in entries:
            try:
                if e.name.startswith("."):
                    continue
                if e.is_dir(follow_symlinks=False):
                    if depth < max_depth and e.name.lower() not in _SKIP_DIRS and not e.name.lower().endswith((".egg-info", ".dist-info")):
                        stack.append((Path(e.path), depth + 1))
                    continue
                low = e.name.lower()
                if not low.endswith((".csv", ".jsonl")):
                    continue
                st = e.stat()
                if st.st_size < 20 or st.st_size > 400_000_000:
                    continue
                res = look_csv(e.path) if low.endswith(".csv") else look_jsonl(e.path)
                if res and res[1] > 0:
                    p = Path(e.path)
                    found.append({"kind": "queue" if low.endswith(".csv") else "preds", "path": str(p), "name": p.name,
                                  "folder": "/".join(x for x in p.parent.parts[-3:] if x != "/"), "rows": res[0], "matches": res[1], "mtime": int(st.st_mtime)})
            except (OSError, UnicodeDecodeError, csv.Error):
                continue
    found.sort(key=lambda x: (-x["matches"], -x["mtime"]))
    return {"found": found[:30], "searched": [str(r) for r in roots], "complete": complete, "total": len(names)}
