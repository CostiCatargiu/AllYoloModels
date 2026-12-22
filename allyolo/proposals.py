"""Suggested boxes for the labeling page. They are optional, never applied by themselves, and only ever shown next to the labels.

A suggestion set lives in <home>/.allyolo/proposals/<id>/ as meta.json + preds.jsonl, one line per image:
    {"i": "<split>/<image name>", "d": [[class, confidence, cx, cy, w, h], ...]}      (coordinates 0..1)
Sets come from a model (propose_job + runners/propose_runner.py) or from a folder of YOLO .txt files (import_folder).
"""
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from allyolo import labeling as LB
from allyolo.labeling import LabelError

PKG = Path(__file__).resolve().parent
RUNNER = PKG / "runners" / "propose_runner.py"
IOU = 0.5

_lock = threading.RLock()
_cache = {}


def sets_dir(proj):
    return proj.state_dir / "proposals"


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-")[:40] or "set"


def new_id(label):
    return f"{_slug(label)}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def read_meta(proj, sid):
    try:
        return json.loads((sets_dir(proj) / sid / "meta.json").read_text())
    except (OSError, ValueError):
        return None


def list_sets(proj):
    out = []
    d = sets_dir(proj)
    if d.is_dir():
        for x in sorted(d.iterdir(), reverse=True):
            m = read_meta(proj, x.name) if x.is_dir() else None
            if m and m.get("status") == "done":
                out.append(dict(m, dir=str(x)))
    return out


def delete_set(proj, sid):
    d = (sets_dir(proj) / sid).resolve()
    if d.parent != sets_dir(proj).resolve():
        raise LabelError("Not a suggestion set.")
    shutil.rmtree(d, ignore_errors=True)
    _cache.pop(str(d), None)
    st = LB.load_state(proj)
    if st["dismissed"].pop(sid, None) is not None:
        LB.save_state(proj, st)


def _load(proj, sid):
    f = sets_dir(proj) / sid / "preds.jsonl"
    if not f.is_file():
        raise LabelError("This set of suggestions is gone.")
    mt = f.stat().st_mtime_ns
    with _lock:
        hit = _cache.get(str(f))
        if hit and hit[0] == mt:
            return hit[1]
        data = {}
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                data[r["i"]] = [tuple(x) for x in r["d"]]
        _cache.clear()                                   # one set at a time is plenty
        _cache[str(f)] = (mt, data)
        return data


# ------------------------------------------------------------------------------------------ comparing with the labels
def iou(a, b):
    """Boxes as (cx, cy, w, h)."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def tag(boxes, props):
    """For each suggestion: 'match' (a label of the same class is there), 'swap' (a label is there but with another class)
    or 'new' (nothing is there). -> [(kind, index of the label it refers to | None)]"""
    out = []
    for p in props:
        best, bi = IOU - 1e-9, None
        for i, b in enumerate(boxes):
            if b[0] == p[0]:
                v = iou(b[1:], p[2:])
                if v > best:
                    best, bi = v, i
        if bi is not None:
            out.append(("match", bi))
            continue
        best, bi = IOU - 1e-9, None
        for i, b in enumerate(boxes):
            v = iou(b[1:], p[2:])
            if v > best:
                best, bi = v, i
        out.append(("swap", bi) if bi is not None else ("new", None))
    return out


class Suggestions:
    def __init__(self, proj, sid, conf=0.25):
        self.proj, self.sid, self.conf = proj, sid, float(conf)
        self.meta = read_meta(proj, sid)
        if not self.meta:
            raise LabelError("This set of suggestions is gone.")
        self.data = _load(proj, sid)
        self.dismissed = LB.load_state(proj)["dismissed"].get(sid, {})

    def props(self, split, name):
        return self.data.get(LB.key(split, name), [])

    def for_image(self, split, name, boxes):
        """Every suggestion with its kind. The page filters by confidence and by `dismissed` itself."""
        ps = self.props(split, name)
        gone = set(self.dismissed.get(LB.key(split, name), []))
        return [{"i": i, "c": p[0], "conf": round(p[1], 4), "x": p[2], "y": p[3], "w": p[4], "h": p[5], "kind": k, "ref": r, "gone": i in gone}
                for i, (p, (k, r)) in enumerate(zip(ps, tag(boxes, ps)))]

    def disagreements(self, split, name, boxes):
        """-> (how many suggestions above the confidence are new or change a class, the strongest of them in percent)."""
        ps = self.props(split, name)
        if not ps:
            return 0, 0
        gone = set(self.dismissed.get(LB.key(split, name), []))
        n, top = 0, 0.0
        for i, (p, (k, _)) in enumerate(zip(ps, tag(boxes, ps))):
            if k != "match" and p[1] >= self.conf and i not in gone:
                n += 1
                top = max(top, p[1])
        return n, int(round(top * 100))


# ------------------------------------------------------------------------------------------ from a folder of .txt files
def _txt_boxes(f):
    out = []
    for line in f.read_text().splitlines():
        s = line.split()
        if len(s) not in (5, 6):
            continue
        try:
            n = [float(x) for x in s]
        except ValueError:
            continue
        if n[0] < 0 or n[0] != int(n[0]) or n[3] <= 0 or n[4] <= 0:
            continue
        out.append([int(n[0]), round(n[5], 4) if len(s) == 6 else 1.0, n[1], n[2], n[3], n[4]])
    return out


def import_folder(proj, folder, split_ids=None):
    """Reads YOLO .txt files (class cx cy w h [confidence]) next to nothing in particular: they are matched to the pictures by name."""
    f = Path(folder).expanduser().resolve()
    if not f.is_dir():
        raise LabelError(f"{f} is not a folder.")
    sid = new_id(f"folder-{f.name}")
    d = sets_dir(proj) / sid
    d.mkdir(parents=True)
    images = boxes = 0
    try:
        with open(d / "preds.jsonl", "w") as out:
            for sp in proj.splits.values():
                if split_ids and sp.id not in split_ids:
                    continue
                for name in sp.files():
                    stem = Path(name).with_suffix(".txt")
                    for c in (f / sp.id / stem, f / sp.id / "labels" / stem, f / "labels" / sp.id / stem, f / "labels" / stem, f / stem):
                        if c.is_file():
                            b = _txt_boxes(c)
                            images += 1
                            boxes += len(b)
                            out.write(json.dumps({"i": LB.key(sp, name), "d": b}) + "\n")
                            break
        if not images:
            raise LabelError(f"No .txt file in {f} has the name of one of the pictures.")
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    meta = {"id": sid, "kind": "folder", "title": f"Folder {f.name}", "source": str(f), "created": time.strftime("%Y-%m-%d %H:%M"),
            "images": images, "boxes": boxes, "status": "done"}
    (d / "meta.json").write_text(json.dumps(meta))
    return meta


# ------------------------------------------------------------------------------------------ from a model
def class_map(model_names, project_names, adopt):
    """-> (map model class -> project class, note). Classes are matched by name; the numbers of two models mean nothing to each other."""
    low = {n.lower().strip(): i for i, n in enumerate(project_names)}
    m = {int(k): low[str(v).lower().strip()] for k, v in model_names.items() if str(v).lower().strip() in low}
    if m:
        skipped = [v for k, v in model_names.items() if int(k) not in m]
        return m, (f"{len(skipped)} of the model's classes are not among yours and are left out." if skipped else "")
    if len(model_names) == len(project_names):
        return {int(k): int(k) for k in model_names}, "No class name matches, so the class numbers are used as they are."
    return {}, "None of the model's class names match your classes."


def propose_job(cfg, cat, proj, req):
    """-> dict(spec, env, repo, job, sid, out, count). `req`: split, model, weights, scope (all | unlabeled | unreviewed), conf, iou, imgsz, device."""
    from allyolo import exporting as EXP
    spec = cat.get(str(req.get("model") or ""))
    if spec is None:
        raise LabelError(f"Unknown model '{req.get('model')}'.")
    if spec.get("status") == "planned":
        raise LabelError(f"{spec['title']} is not available yet.")
    sp = proj.split(str(req.get("split") or next(iter(proj.splits))))
    scope = req.get("scope") or "unlabeled"
    state = LB.load_state(proj)
    items = []
    for name in sp.files():
        boxes, _, _, mt = LB.read_current(proj, sp, name)
        if scope == "unlabeled" and boxes:
            continue
        if scope == "unreviewed" and LB.key(sp, name) in state["reviewed"]:
            continue
        items.append((LB.key(sp, name), sp.image(name)))
    if not items:
        raise LabelError("No picture matches: " + {"unlabeled": "every picture already has boxes.", "unreviewed": "every picture is reviewed."}.get(scope, "this split is empty."))
    imgsz = int(req.get("imgsz") or cfg.defaults.get("imgsz", 640))
    w = req.get("weights")
    if w and Path(str(w)).suffix in (".onnx", ".engine"):
        m = EXP.sidecar(Path(w))
        if not m:
            raise LabelError(f"{w} is not a file converted by AllYolo.")
        weights, imgsz = str(w), int(m["imgsz"])
    else:
        try:
            weights = EXP.pt_weights(cfg, spec, w)
        except EXP.ExportError as e:
            raise LabelError(str(e))
    env = cfg.env(spec["env"])
    repo = None
    if spec["backend"] == "repo":
        from allyolo.backends.repo_backend import RepoBackend
        repo = RepoBackend(cfg).repo_dir(spec, env)
    sid = new_id(f"{spec['name']}")
    out = sets_dir(proj) / sid
    out.mkdir(parents=True)
    (out / "list.tsv").write_text("".join(f"{k}\t{p}\n" for k, p in items))
    (out / "meta.json").write_text(json.dumps({"id": sid, "status": "running"}))
    job = {"backend": spec["backend"], "family": spec["family"], "arch": spec.get("arch"), "weights": weights, "imgsz": imgsz,
           "conf": float(req.get("conf", 0.1)), "iou": float(req.get("iou", 0.7)),
           "device": str(req.get("device") if req.get("device") not in (None, "") else cfg.defaults.get("device", "0")),
           "repo": str(repo) if repo else None, "pythonpath": env.get("pythonpath") or [], "model": spec["name"],
           "list": str(out / "list.tsv"), "out": str(out)}
    if spec["backend"] == "torchvision":
        from allyolo.backends.torchvision_backend import proposals_cache, torch_home
        job.update(torch_home=str(torch_home(cfg)), cache_dir=str(proposals_cache(cfg)))
    if spec["backend"] == "transformers":
        from allyolo.backends.hf import hf_home
        job.update(hf_home=str(hf_home(cfg)), hf=spec.get("hf"))
    return {"spec": spec, "env": env, "repo": repo, "job": job, "sid": sid, "out": out, "count": len(items), "split": sp.id,
            "title": f"{spec['name']}" + (f" · {Path(str(w)).parent.parent.name}" if w and Path(str(w)).suffix == ".pt" else "")}


def finish(proj, sid, adopt=False, title="", split="", job=None):
    """Turns the runner's raw output into a suggestion set: classes renamed to the project's, the project's class list
    filled from the model when it had none and `adopt` is on. -> meta"""
    d = sets_dir(proj) / sid
    raw = d / "raw.jsonl"
    names = json.loads((d / "names.json").read_text()) if (d / "names.json").is_file() else {}
    if not raw.is_file():
        raise LabelError("The model wrote no result.")
    used = {}
    with open(raw) as fh:
        for line in fh:
            for x in json.loads(line)["d"]:
                used[int(x[0])] = used.get(int(x[0]), 0) + 1
    note = ""
    if adopt and not proj.names:
        ids = sorted(used)
        LB.write_classes(proj, [str(names.get(str(i), i)) for i in ids])
        cmap = {i: k for k, i in enumerate(ids)}
        note = f"Classes taken from the model: {', '.join(proj.names)}."
    else:
        cmap, note = class_map(names, proj.names, adopt)
    images = boxes = skipped = 0
    with open(raw) as fh, open(d / "preds.jsonl", "w") as out:
        for line in fh:
            r = json.loads(line)
            ds = []
            for x in r["d"]:
                c = cmap.get(int(x[0]))
                if c is None:
                    skipped += 1
                    continue
                ds.append([c] + x[1:])
            images += 1
            boxes += len(ds)
            out.write(json.dumps({"i": r["i"], "d": ds}) + "\n")
    raw.unlink(missing_ok=True)
    (d / "list.tsv").unlink(missing_ok=True)
    if not cmap:
        shutil.rmtree(d, ignore_errors=True)
        raise LabelError(note)
    meta = {"id": sid, "kind": "model", "title": title or sid, "model": (job or {}).get("model"), "weights": (job or {}).get("weights"),
            "conf": (job or {}).get("conf"), "split": split, "created": time.strftime("%Y-%m-%d %H:%M"), "images": images, "boxes": boxes,
            "skipped": skipped, "note": note, "status": "done"}
    (d / "meta.json").write_text(json.dumps(meta))
    return meta


# ------------------------------------------------------------------------------------------ from a predictions file (.jsonl)
def import_jsonl(proj, split_id, path):
    """One JSON object per line: {"img": "<picture name>", "w": width, "h": height, "preds": [[class, confidence, x1, y1, x2, y2], ...]}
    with pixel corners (the file the compare_infer_vs_labels script writes). Class numbers are taken as they are."""
    f = Path(path).expanduser().resolve()
    if not f.is_file():
        raise LabelError(f"{f} is not a file.")
    sp = proj.split(split_id)
    names = sp.files()
    exact = set(names)
    base = {}
    for n in names:
        base.setdefault(Path(n).name, []).append(n)
    sid = new_id(f"file-{f.stem}")
    d = sets_dir(proj) / sid
    d.mkdir(parents=True)
    images = boxes = unmatched = 0
    seen = set()
    try:
        with open(f, encoding="utf-8-sig") as fh, open(d / "preds.jsonl", "w") as out:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    img = str(r.get("img") or r.get("image") or r.get("name") or "")
                    w, h = float(r["w"]), float(r["h"])
                    preds = r.get("preds", r.get("d", []))
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                same = base.get(Path(img).name, [])
                name = img if img in exact else (same[0] if len(same) == 1 else None)
                if name is None:
                    unmatched += 1
                    continue
                ds = []
                for x in preds:
                    try:
                        c, cf, x1, y1, x2, y2 = int(x[0]), float(x[1]), float(x[2]) / w, float(x[3]) / h, float(x[4]) / w, float(x[5]) / h
                    except (ValueError, IndexError, TypeError, ZeroDivisionError):
                        continue
                    x1, x2, y1, y2 = max(0.0, min(x1, x2)), min(1.0, max(x1, x2)), max(0.0, min(y1, y2)), min(1.0, max(y1, y2))
                    if x2 - x1 <= 1e-5 or y2 - y1 <= 1e-5:
                        continue
                    ds.append([c, round(cf, 4), round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6), round(x2 - x1, 6), round(y2 - y1, 6)])
                if name in seen:
                    continue
                seen.add(name)
                images += 1
                boxes += len(ds)
                out.write(json.dumps({"i": LB.key(sp, name), "d": ds}) + "\n")
        if not images:
            raise LabelError(f"No picture named in {f.name} is in '{sp.id}'." if unmatched else f"{f.name} has no predictions in the expected format.")
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    meta = {"id": sid, "kind": "file", "title": f.stem, "source": str(f), "split": sp.id, "created": time.strftime("%Y-%m-%d %H:%M"),
            "images": images, "boxes": boxes, "skipped": unmatched, "status": "done",
            "note": f"{unmatched} entries name pictures that are not in '{sp.id}'." if unmatched else ""}
    (d / "meta.json").write_text(json.dumps(meta))
    return meta
