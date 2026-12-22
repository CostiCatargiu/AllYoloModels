"""Auto-label: zero-shot (open-vocabulary) detectors that find classes named in words, and the labels made from what they find.

A run lives in <runs>/autolabel/<id>/: meta.json, list.tsv (key, picture) and preds.jsonl (see runners/zeroshot_runner.py). It keeps
weak boxes too, so the confidence of every class can be changed afterwards without running the model again. Nothing is written
next to the pictures: the labels go into a new dataset (datasets/exports/<name>/), or to the Label page as suggestions.

The models run in an environment of their own, envs/zeroshot, so the other environments are never changed.
"""
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

from allyolo import dsinspect as DI
from allyolo import envs as ENVS
from allyolo import labeling as LB

ENV = "zeroshot"
RUNNER = Path(__file__).resolve().parent / "runners" / "zeroshot_runner.py"
PACKAGES = ["ultralytics>=8.4.0", "transformers>=5.0", "accelerate", "scipy", "pillow", "ftfy", "regex",
            "git+https://github.com/ultralytics/CLIP.git"]
CHECK = ("import torch, transformers, ultralytics, clip, cv2, scipy, sys, pathlib\n"
         "from transformers import AutoModelForZeroShotObjectDetection, Owlv2ForObjectDetection, Sam3Model\n"
         "from ultralytics import YOLOE, YOLOWorld\n"
         "g = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU found: the models would run on the CPU, slowly'\n"
         "print('@@progress 1.0 PyTorch', torch.__version__ + ',', g)\n"
         "pathlib.Path(sys.prefix, '.zeroshot-ok').write_text(torch.__version__)\n")

_GH = "https://github.com/ultralytics/assets/releases/download/"
FAMILIES = [
    {"id": "llmdet", "speed": "slow", "best": "Most accurate", "title": "LLMDet", "engine": "gdino", "by": "Grounding DINO design, trained further with a language model (2025)",
     "note": "The best first choice for labelling: careful with words and good with rare objects. Slower than the YOLO ones.",
     "floor": 0.1, "start": 0.3, "licence": "Apache 2.0",
     "models": [("tiny", "iSEE-Laboratory/llmdet_tiny"), ("base", "iSEE-Laboratory/llmdet_base"), ("large", "iSEE-Laboratory/llmdet_large")], "default": "base"},
    {"id": "gdino", "speed": "slow", "best": "Names and descriptions", "title": "Grounding DINO", "engine": "gdino", "by": "IDEA Research (2023)",
     "note": "The classic for auto-labelling; takes short descriptions as well as names.",
     "floor": 0.1, "start": 0.3, "licence": "Apache 2.0",
     "models": [("tiny", "IDEA-Research/grounding-dino-tiny"), ("base", "IDEA-Research/grounding-dino-base")], "default": "base"},
    {"id": "yoloe", "speed": "fast", "best": "Fast, with outlines", "title": "YOLOE-26", "engine": "yoloe", "by": "Ultralytics (2026)", "masks": True, "sizes": True,
     "note": "Real-time, with outlines. Good for a quick look and for very many pictures.",
     "floor": 0.05, "start": 0.25, "licence": "AGPL-3.0",
     "models": [(s, f"yoloe-26{s}-seg.pt") for s in "smlx"], "default": "l", "url": _GH + "v8.4.0/", "also": ["mobileclip2_b.ts"]},
    {"id": "world", "speed": "fast", "best": "Fast, common names", "title": "YOLO-World v2", "engine": "world", "by": "Tencent AI Lab (2024), through Ultralytics", "sizes": True,
     "note": "Real-time, boxes only. Best with plain, common names.",
     "floor": 0.05, "start": 0.2, "licence": "AGPL-3.0 here (GPL-3.0 original)",
     "models": [(s, f"yolov8{s}-worldv2.pt") for s in "smlx"], "default": "x", "url": _GH + "v8.3.0/"},
    {"id": "owl", "speed": "medium", "best": "A second opinion", "title": "OWLv2", "engine": "owl", "by": "Google (2023)",
     "note": "Another opinion, with its own strengths. Finds much, so it needs a well-chosen confidence.",
     "floor": 0.05, "start": 0.2, "licence": "Apache 2.0",
     "models": [("base", "google/owlv2-base-patch16-ensemble"), ("large", "google/owlv2-large-patch14-ensemble")], "default": "large"},
    {"id": "sam3", "speed": "slow", "best": "Precise outlines", "title": "SAM 3", "engine": "sam3", "by": "Meta (2025)", "masks": True, "gated": "facebook/sam3",
     "note": "Precise outlines of every object a short phrase names. One pass per phrase, so many classes take longer.",
     "floor": 0.2, "start": 0.5, "licence": "SAM License",
     "models": [("", "facebook/sam3")], "default": ""},
]
MODELS = {}
for _f in FAMILIES:
    for _s, _w in _f["models"]:
        MODELS[f"{_f['id']}-{_s}" if _s else _f["id"]] = {"family": _f, "size": _s, "weights": _w, "title": f"{_f['title']} {_s}".strip()}

_lock = threading.RLock()
_cache = {}


class AutoError(ValueError):
    pass


# ------------------------------------------------------------------------------------------ the environment and the weights
def weights_dir(cfg):
    return Path(cfg.weights_dir) / "zeroshot"


def env_of(cfg):
    e = cfg.env(ENV)
    own = not e["source"].startswith("current python")
    py = Path(e["python"])
    ok = own and py.exists() and (e["source"] == "allyolo.yaml" or (py.parent.parent / ".zeroshot-ok").is_file())
    return dict(e, ready=ok)


def has_weights(cfg, m):
    d, f = weights_dir(cfg), m["family"]
    if f.get("url"):
        return all((d / x).is_file() for x in [m["weights"]] + f.get("also", []))
    return (d / "hf" / (m["weights"].replace("/", "--") + ".ok")).is_file()


def plan_install(cfg):
    """-> the steps that build envs/zeroshot."""
    e = env_of(cfg)
    if e["ready"]:
        raise AutoError("The zero-shot environment is already installed.")
    if e["source"] == "allyolo.yaml":
        raise AutoError(f"allyolo.yaml points {ENV} to {e['python']}, which does not exist.")
    if sys.version_info < (3, 10):
        raise AutoError("These models need Python 3.10 or newer, and AllYolo runs on an older one here.")
    if not shutil.which("git"):
        raise AutoError("git is not installed on this computer, and one of the packages is fetched with it (sudo apt install git).")
    venv = Path(cfg.envs_dir) / ENV
    from allyolo.config import venv_bin
    py = str(venv_bin(venv))
    idx = ENVS.torch_index_for_driver()
    torch = [py, "-m", "pip", "install", "torch", "torchvision"] + (["--index-url", idx] if idx else [])
    steps = [
        {"key": "env", "title": "Create the environment", "detail": f"In {venv}. Your other environments are not changed.",
         "cmds": [([sys.executable, "-m", "venv", str(venv)], None), ([py, "-m", "pip", "install", "-U", "pip", "wheel"], None)]},
        {"key": "torch", "title": "Install PyTorch", "detail": "The long one: a few GB.", "cmds": [(torch, None)]},
        {"key": "deps", "title": "Install Ultralytics and Transformers", "detail": "The code of the models", "cmds": [([py, "-m", "pip", "install", *PACKAGES], None)]},
        {"key": "check", "title": "Check that it works", "detail": "Imports everything and looks for the GPU", "cmds": [([py, "-c", CHECK], "/")]},
    ]
    return [dict(s, kind="cmd", skip=False) for s in steps]


def state(cfg):
    fams = []
    for f in FAMILIES:
        fams.append({k: f.get(k) for k in ("id", "title", "by", "note", "licence", "floor", "start", "gated", "speed", "best")} |
                    {"masks": bool(f.get("masks")), "sizes": bool(f.get("sizes")), "default": f"{f['id']}-{f['default']}" if f["default"] else f["id"],
                     "models": [{"id": k, "size": m["size"], "title": m["title"], "here": has_weights(cfg, m)} for k, m in MODELS.items() if m["family"] is f]})
    e = env_of(cfg)
    return {"env": {"ready": e["ready"], "path": str(Path(cfg.envs_dir) / ENV)}, "families": fams, "runs": runs(cfg), "groups": groups(cfg)}


# ------------------------------------------------------------------------------------------ the pictures
def project(cfg, ref):
    """The pictures at `ref`: a dataset name from allyolo.yaml, a folder of pictures, a dataset folder or a data.yaml."""
    from allyolo.web import system
    ref = str(ref or "").strip()
    if not ref:
        raise AutoError("Choose the pictures: a folder, or a dataset.")
    p = Path(os.path.expanduser(str(cfg.datasets()[ref]["path"]))) if ref in cfg.datasets() else Path(os.path.expanduser(ref))
    p = p.resolve()
    from allyolo import dsinspect as DI
    if not system.inside(p, system.roots(cfg) + [DI.exports_dir(cfg).resolve()]) and ref not in cfg.datasets():
        raise AutoError("That folder is outside the folders AllYolo may use (web.roots in allyolo.yaml).")
    try:
        return LB.Project(p)
    except LB.LabelError as e:
        raise AutoError(str(e))


def look(cfg, ref):
    """What is at `ref`, for the form: splits with their number of pictures, and the class names if there are any."""
    proj = project(cfg, ref)
    return {"name": proj.name, "path": str(proj.ref), "classes": proj.names, "notes": proj.notes,
            "splits": [{"id": s.id, "images": len(s.files()), "path": str(s.images)} for s in proj.splits.values()]}


def parse_classes(raw):
    """[{name, prompts: text with commas or a list}] -> cleaned; the name itself is the prompt when none is given."""
    out, seen = [], set()
    for c in raw or []:
        name = str(c.get("name") or "").strip()
        ps = c.get("prompts")
        ps = ps.split(",") if isinstance(ps, str) else (ps or [])
        ps = list(dict.fromkeys(re.sub(r"\s+", " ", str(p)).strip() for p in ps if str(p).strip()))
        if not name and not ps:
            continue
        name = name or ps[0]
        if name.lower() in seen:
            raise AutoError(f"Two classes are called {name}. Put their words together in one class.")
        seen.add(name.lower())
        out.append({"name": name, "prompts": ps or [name.replace("_", " ").replace("-", " ")]})
    if not out:
        raise AutoError("Name at least one class to look for.")
    if sum(len(c["prompts"]) for c in out) > 300:
        raise AutoError("That is more than 300 words to look for. Split it into several runs.")
    return out


# ------------------------------------------------------------------------------------------ a run
def root(cfg):
    return Path(cfg.runs_dir) / "autolabel"


def _dir(cfg, rid):
    d = (root(cfg) / str(rid or "")).resolve()
    if d.parent != root(cfg).resolve() or not (d / "meta.json").is_file():
        raise AutoError("No such run.")
    return d


def _meta(d):
    return json.loads((d / "meta.json").read_text())


def _write(d, meta):
    tmp = d / "meta.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(d / "meta.json")


def _items(proj, req):
    want = str(req.get("split") or "")
    if want and want not in proj.splits:
        raise AutoError(f"There is no split '{want}' there.")
    items = []
    for sp in proj.splits.values():
        if want and sp.id != want:
            continue
        for n in sp.files():
            if "\t" in n or "\n" in n:
                continue
            if req.get("scope") == "unlabeled":
                lf = sp.label(n)
                if lf.is_file() and lf.read_text(errors="replace").strip():
                    continue
            items.append((LB.key(sp, n), sp.images / n))
    if not items:
        raise AutoError("Every picture there already has labels." if req.get("scope") == "unlabeled" else "There are no pictures there.")
    total = len(items)
    k = max(0, int(req.get("sample") or 0))
    if k and k < total:
        items = sorted(random.Random(int(req.get("seed") or 0)).sample(items, k))
    return want, items, total, bool(k and k < total)


def plan_run(cfg, req):
    """-> (steps, title, result). `req`: source, split, scope (all | unlabeled), sample (0 = all), classes, model (or models: several, for a
    comparison on the same pictures), imgsz, device, slice, masks, exclusive."""
    ids = [str(x) for x in (req.get("models") or [])] or [str(req.get("model") or "")]
    ids = list(dict.fromkeys(ids))
    if not ids or any(x not in MODELS for x in ids):
        raise AutoError("Choose a model.")
    if len(ids) > 8:
        raise AutoError("Compare at most 8 models at once.")
    e = env_of(cfg)
    if not e["ready"]:
        raise AutoError("Install the zero-shot environment first.")
    classes = parse_classes(req.get("classes"))
    proj = project(cfg, req.get("source"))
    want, items, total, trial = _items(proj, req)
    sl = req.get("slice")
    size = min(2048, max(256, int(sl.get("size") or 640))) if isinstance(sl, dict) and sl.get("on") else 0
    wd = weights_dir(cfg)
    (wd / "hf").mkdir(parents=True, exist_ok=True)
    lists = root(cfg) / ".lists"
    lists.mkdir(parents=True, exist_ok=True)
    for old in lists.iterdir():                                   # left behind by a cancelled comparison
        if time.time() - old.stat().st_mtime > 86400:
            old.unlink(missing_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    group = f"{stamp}-{uuid.uuid4().hex[:4]}" if len(ids) > 1 else None
    lf = lists / f"{uuid.uuid4().hex}.tsv"
    lf.write_text("".join(f"{a}\t{b}\n" for a, b in items))
    device = str(req.get("device") if req.get("device") not in (None, "") else cfg.defaults.get("device", "0"))
    todo, steps = [], []
    for n, mid in enumerate(ids):
        m = MODELS[mid]
        f = m["family"]
        if f.get("url"):
            for x in [m["weights"]] + f.get("also", []):
                if not (wd / x).is_file() and x not in [t["name"] for t in todo]:
                    todo.append({"url": (_GH + "v8.4.0/" if x.startswith("mobileclip") else f["url"]) + x, "dst": str(wd / x), "name": x})
        masks = bool(req.get("masks")) and bool(f.get("masks"))
        rid = f"{stamp}-{uuid.uuid4().hex[:4]}"
        meta = {"id": rid, "status": "running", "created": time.strftime("%Y-%m-%d %H:%M"), "model": mid, "title": m["title"], "source": str(proj.ref),
                "name": proj.name, "split": want, "splits": list(proj.splits), "classes": classes, "images": len(items), "total": total, "trial": trial,
                "floor": f["floor"], "start": f["start"], "masks": masks, "slice": size, "imgsz": int(req.get("imgsz") or 640) if f.get("sizes") else None,
                "exclusive": bool(req.get("exclusive", True)), "own": proj.names, "scope": req.get("scope") or "all",
                "request": {k: req.get(k) for k in ("source", "split", "scope", "classes", "imgsz", "device", "slice", "masks", "exclusive")} | {"model": mid}}
        if group:
            meta.update(group=group, group_models=ids, group_index=n)
        job = {"engine": f["engine"], "weights": str(wd / m["weights"]) if f.get("url") else {"repo": m["weights"], "cache": str(wd / "hf")}, "classes": classes,
               "conf": f["floor"], "imgsz": meta["imgsz"] or 640, "device": device,
               "slice": {"on": True, "size": size, "overlap": 0.2, "full": True} if size else None, "exclusive": meta["exclusive"], "masks": masks, "cwd": str(wd)}
        steps.append({"key": f"run-{n}" if group else "run", "kind": "autolabel", "skip": False, "job": job, "env": e, "meta": meta, "list": str(lf),
                      "group": group, "last": n == len(ids) - 1, "model": m["title"],
                      "title": (f"{m['title']}: " if group else "") + f"look for {len(classes)} class{'es' if len(classes) != 1 else ''} in {len(items):,} picture{'s' if len(items) != 1 else ''}",
                      "detail": "Waiting" if group and n else m["title"]})
    if todo:
        steps.insert(0, {"key": "weights", "title": "Download the model" + ("s" if len(todo) > 1 else ""), "detail": ", ".join(t["name"] for t in todo), "kind": "weights", "skip": False, "files": todo})
    if group:
        return steps, f"Comparing {len(ids)} models on {proj.name}", {"group": group, "runs": [s["meta"]["id"] for s in steps if s["kind"] == "autolabel"]}
    return steps, f"{MODELS[ids[0]]['title']} on {proj.name}", {"run": steps[-1]["meta"]["id"]}


def begin(cfg, st):
    """Just before a run starts: its folder, list of pictures and meta.json. -> the folder."""
    meta = st["meta"]
    d = root(cfg) / meta["id"]
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(st["list"], d / "list.tsv")
    _write(d, meta)
    st["job"].update(list=str(d / "list.tsv"), out=str(d))
    return str(d)


def forget_list(st):
    Path(st["list"]).unlink(missing_ok=True)


def finish(d, ok, error=None, keep=False):
    """After the runner stopped: what it wrote, even when it was cancelled half-way. `keep`: a member of a comparison, kept even
    when it found nothing (to show that it failed)."""
    d = Path(d)
    meta = _meta(d)
    done = boxes = 0
    f = d / "preds.jsonl"
    if f.is_file():
        good = []
        for x in f.read_text().splitlines():
            try:
                boxes += len(json.loads(x)["d"])
                good.append(x)
            except (ValueError, KeyError):
                continue                             # the line that was being written when it stopped
        done = len(good)
        if not ok:
            f.write_text("".join(x + "\n" for x in good))
    if not done and not ok and not keep:
        shutil.rmtree(d, ignore_errors=True)
        return None
    meta.update(status="done" if ok else ("partial" if done else "failed"), done=done, boxes=boxes)
    try:
        meta["timing"] = json.loads((d / "stats.json").read_text())
    except (OSError, ValueError):
        pass
    if error:
        meta["error"] = error
    _write(d, meta)
    return meta


_ROW = ("id", "status", "created", "model", "title", "name", "source", "images", "total", "done", "boxes", "trial", "saved", "group", "error")


def _speed(m):
    """Seconds per picture of a finished run, and where it ran: for the time estimates of the next run."""
    t = m.get("timing") or {}
    n = t.get("images") or m.get("done") or 0
    return {"s_per_image": round(t["run_s"] / n, 4) if t.get("run_s") and n else None, "device": t.get("device"), "load_s": t.get("load_s")}


def runs(cfg, limit=60):
    """Single results; the members of a comparison are listed under groups()."""
    out = []
    for m in _metas(cfg, limit):
        if m.get("done") and not m.get("group"):
            out.append(({k: m.get(k) for k in _ROW} | _speed(m)) | {"classes": [c["name"] for c in m["classes"]]})
    return out


def groups(cfg, limit=60):
    out = {}
    for m in _metas(cfg, limit * 4):
        g = m.get("group")
        if not g or m.get("status") == "running":
            continue
        e = out.setdefault(g, {"id": g, "created": m["created"], "name": m["name"], "source": m["source"], "images": m["images"], "total": m["total"],
                               "trial": m["trial"], "classes": [c["name"] for c in m["classes"]], "runs": []})
        e["runs"].append(({k: m.get(k) for k in _ROW} | _speed(m)) | {"index": m.get("group_index", 0), "classes": [c["name"] for c in m["classes"]]})
    for e in out.values():
        e["runs"].sort(key=lambda r: r["index"])
    return sorted(out.values(), key=lambda e: e["id"], reverse=True)[:limit]


def _metas(cfg, limit):
    if not root(cfg).is_dir():
        return []
    res = []
    for d in sorted((x for x in root(cfg).iterdir() if (x / "meta.json").is_file()), key=lambda x: x.name, reverse=True)[:limit]:
        try:
            res.append(_meta(d))
        except (OSError, ValueError):
            continue
    return res


def delete(cfg, rid):
    d = _dir(cfg, rid)
    shutil.rmtree(d)
    with _lock:
        _cache.pop(d.name, None)


def delete_group(cfg, gid):
    n = 0
    for m in _metas(cfg, 100000):
        if m.get("group") == gid and gid:
            delete(cfg, m["id"])
            n += 1
    if not n:
        raise AutoError("No such comparison.")


def _load(cfg, rid):
    d = _dir(cfg, rid)
    f = d / "preds.jsonl"
    if not f.is_file():
        f.write_text("")
    mt = f.stat().st_mtime_ns
    with _lock:
        hit = _cache.get(d.name)
        if hit and hit[0] == mt:
            return d, hit[1], hit[2], hit[3]
        recs = [json.loads(x) for x in f.read_text().splitlines() if x]
        paths = dict(x.split("\t", 1) for x in (d / "list.tsv").read_text().splitlines() if "\t" in x)
        while len(_cache) >= 10:                       # a comparison holds up to 8 results at once
            _cache.pop(next(iter(_cache)))
        _cache[d.name] = (mt, _meta(d), recs, paths)
        return d, _cache[d.name][1], recs, paths


def result(cfg, rid):
    """The run, with a histogram of the confidences of every class (one bin per percent)."""
    d, meta, recs, _ = _load(cfg, rid)
    hist = [[0] * 101 for _ in meta["classes"]]
    for r in recs:
        for x in r["d"]:
            hist[x[0]][int(x[1] * 100 + 1e-6)] += 1
    return dict(_meta(d), hist=hist)


def thresholds(meta, raw):
    """{class number: confidence} -> a list; a class set to null is left out."""
    raw = raw or {}
    out = []
    for i in range(len(meta["classes"])):
        v = raw.get(str(i), raw.get(i, meta["start"]))
        out.append(2.0 if v is None else float(v))
    return out


def pictures(cfg, rid, thr=None, cls=None, sort="name", offset=0, limit=40):
    """A page of pictures with every box kept in the run; the page hides those under the thresholds itself. Filter and order use the thresholds."""
    _, meta, recs, _ = _load(cfg, rid)
    t = thresholds(meta, thr)

    def on(r):
        return [x for x in r["d"] if x[1] >= t[x[0]]]
    rows = []
    for r in recs:
        ds = on(r)
        if cls == "none":
            if ds:
                continue
        elif cls not in (None, ""):
            ds = [x for x in ds if x[0] == int(cls)]
            if not ds:
                continue
        rows.append((r, ds))
    if sort == "many":
        rows.sort(key=lambda x: -len(x[1]))
    elif sort == "unsure":           # the boxes nearest to the threshold first: the ones worth a look
        rows.sort(key=lambda x: min((b[1] - t[b[0]] for b in x[1]), default=9))
    return {"total": len(rows), "items": [r for r, _ in rows[offset:offset + limit]]}


def picture_path(cfg, rid, key):
    _, _, _, paths = _load(cfg, rid)
    if key not in paths:
        raise AutoError("No such picture in this run.")
    return Path(paths[key])


# ------------------------------------------------------------------------------------------ the labels
def save(cfg, rid, req):
    """Writes a new dataset from the run. `req`: name, thresholds, outlines, empty (keep pictures where nothing was found), val (percent, when the
    pictures have no splits of their own), link. -> {ref, pictures, boxes, names}"""
    d, meta, recs, paths = _load(cfg, rid)
    t = thresholds(meta, req.get("thresholds"))
    used = [i for i in range(len(t)) if t[i] <= 1.0]
    if not used:
        raise AutoError("Every class is switched off.")
    names = [meta["classes"][i]["name"] for i in used]
    num = {c: k for k, c in enumerate(used)}
    name = re.sub(r"[^\w.-]+", "-", str(req.get("name") or "")).strip("-.")
    if not name:
        raise AutoError("Give the new dataset a name.")
    out = DI.exports_dir(cfg) / name
    if out.exists() and any(out.iterdir()):
        raise AutoError(f"There is a dataset called {name} already. Choose another name.")
    keep_empty = bool(req.get("empty", True))
    outl = bool(req.get("outlines")) and meta.get("masks")
    rows, boxes = [], 0
    for r in recs:
        lines = []
        for i, x in enumerate(r["d"]):
            if x[1] < t[x[0]] or x[0] not in num:
                continue
            s = (r.get("s") or {}).get(str(i)) if outl else None
            if outl and not s:                       # no outline for this one: its box as an outline, so the file stays of one kind
                a, b, c, e = x[2] - x[4] / 2, x[3] - x[5] / 2, x[2] + x[4] / 2, x[3] + x[5] / 2
                s = [a, b, c, b, c, e, a, e]
            lines.append(f"{num[x[0]]} " + " ".join(f"{min(1.0, max(0.0, v)):.6f}" for v in (s or x[2:6])))
        if not lines and not keep_empty:
            continue
        boxes += len(lines)
        rows.append((r["i"], lines))
    if not boxes:
        raise AutoError("No box is above the confidence you set, so there is nothing to save.")
    sids = {k.split("/", 1)[0] for k, _ in rows}
    target = {}
    if sids == {"all"} or len(sids) == 1:                # no splits of their own: a fixed random part becomes val
        share = min(90.0, max(0.0, float(req.get("val") if req.get("val") is not None else 20))) / 100
        order = [k for k, _ in rows]
        random.Random(0).shuffle(order)
        n_val = min(len(order) - 1, max(1, round(len(order) * share))) if share and len(order) > 1 else 0
        target = {k: "val" if i < n_val else "train" for i, k in enumerate(order)}
    how = req.get("link") or "hardlink"
    counts, taken, missing = {}, set(), 0
    try:
        for key, lines in rows:
            sid, rel = key.split("/", 1)
            sp = target.get(key) or sid
            if (sp, Path(rel).with_suffix("").as_posix().lower()) in taken:        # a.jpg beside a.png would share one label file
                rel = f"{Path(rel).with_suffix('').as_posix()}_{Path(rel).suffix[1:]}{Path(rel).suffix}"
            taken.add((sp, Path(rel).with_suffix("").as_posix().lower()))
            src = Path(paths[key])
            if not src.is_file():
                missing += 1
                continue
            DI._put(src, out / sp / "images" / rel, how)
            lab = out / sp / "labels" / Path(rel).with_suffix(".txt")
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("".join(x + "\n" for x in lines))
            counts[sp] = counts.get(sp, 0) + 1
        if not counts:
            raise AutoError("The pictures of this run are no longer where they were.")
        y = {"path": str(out), **{s: f"{s}/images" for s in DI.SPLIT_ORDER if s in counts}}
        for s in counts:
            y.setdefault(s, f"{s}/images")
        y.update(nc=len(names), names=names)
        (out / "data.yaml").write_text(DI.yaml.safe_dump(y, sort_keys=False, allow_unicode=True))
        info = {"source": meta["source"], "source_name": f"{meta['name']}, labelled by {meta['title']}", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "spec": {"auto_label": {"run": rid, "model": meta["model"], "classes": [meta["classes"][i] for i in used], "confidence": {n: t[i] for n, i in zip(names, used)}}},
                "names": names, "pictures": counts, "left_out": {"picture gone": missing} if missing else {}, "link": how}
        (out / "allyolo-export.json").write_text(json.dumps(info, indent=1))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    m = _meta(d)
    m["saved"] = name
    _write(d, m)
    return {"ref": str(out / "data.yaml"), "name": name, "pictures": counts, "boxes": boxes, "names": names, "missing": missing}


def suggest(cfg, rid, req):
    """Hands the boxes to the Label page as suggestions next to the pictures' own labels. -> {ref, set, boxes, note}"""
    from allyolo import proposals as PR
    d, meta, recs, _ = _load(cfg, rid)
    t = thresholds(meta, req.get("thresholds"))
    proj = project(cfg, meta["source"])
    names = [c["name"] for c in meta["classes"]]
    if not proj.names:
        try:
            LB.write_classes(proj, [n for i, n in enumerate(names) if t[i] <= 1.0])
        except LB.LabelError as e:
            raise AutoError(str(e))
    low = {n.lower(): i for i, n in enumerate(proj.names)}
    cmap = {i: low[n.lower()] for i, n in enumerate(names) if n.lower() in low and t[i] <= 1.0}
    lost = [n for i, n in enumerate(names) if i not in cmap and t[i] <= 1.0]
    if not cmap:
        raise AutoError(f"None of these classes is in the dataset's own class list ({', '.join(proj.names[:12])}). Name them the same, or save a new dataset instead.")
    sid = PR.new_id(meta["model"])
    o = PR.sets_dir(proj) / sid
    o.mkdir(parents=True)
    n_img = n_box = 0
    with open(o / "preds.jsonl", "w") as fh:
        for r in recs:
            ds = [[cmap[x[0]]] + x[1:] for x in r["d"] if x[0] in cmap and x[1] >= t[x[0]]]
            n_img, n_box = n_img + 1, n_box + len(ds)
            fh.write(json.dumps({"i": r["i"], "d": ds}) + "\n")
    note = f"Left out, because the dataset has no such class: {', '.join(lost)}." if lost else ""
    one = {r["i"].split("/", 1)[0] for r in recs}
    (o / "meta.json").write_text(json.dumps({"id": sid, "kind": "model", "title": meta["title"], "model": meta["model"], "conf": min(v for v in t if v <= 1.0), "split": one.pop() if len(one) == 1 else "",
                                             "created": time.strftime("%Y-%m-%d %H:%M"), "images": n_img, "boxes": n_box, "skipped": 0, "note": note, "status": "done"}))
    return {"ref": str(proj.ref), "set": sid, "boxes": n_box, "images": n_img, "note": note}
