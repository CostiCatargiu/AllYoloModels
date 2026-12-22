"""The Train page: which datasets can be trained on, the train runs with their progress per epoch, and the job that starts
`allyolo train` in the background (it runs as a server job, so closing the tab does not stop it)."""
import csv
import json
import os
import re
import sys
import uuid
from pathlib import Path

import yaml

from allyolo import data as D
from allyolo.runs import Run

# Tiny datasets Ultralytics downloads by itself (a few MB): the quickest way to check that training works for each task
EXAMPLES = [
    {"ref": "coco8.yaml", "title": "COCO8 (boxes)", "task": "detect", "note": "8 pictures, 80 classes; downloaded by Ultralytics"},
    {"ref": "coco8-seg.yaml", "title": "COCO8 segmentation", "task": "segment", "note": "8 pictures with outlines; downloaded by Ultralytics"},
    {"ref": "coco8-pose.yaml", "title": "COCO8 pose", "task": "pose", "note": "8 pictures, 17 body keypoints; downloaded by Ultralytics"},
    {"ref": "mnist160", "title": "MNIST160 (classes)", "task": "classify", "note": "160 handwritten digits, 10 classes; downloaded by Ultralytics"},
    {"ref": "imagenette160", "title": "Imagenette 160", "task": "classify", "note": "13,000 small photos of 10 ImageNet classes, about 100 MB; downloaded by Ultralytics"},
]
TASK_WORD = {"detect": "boxes", "segment": "masks", "pose": "keypoints", "classify": "classes"}


def guess_task(cfg, yaml_path):
    """detect | segment | pose | classify, from the data.yaml (kpt_shape) and a few label lines (outlines have more than 5
    numbers); a folder with train/<class>/ sub-folders is a classification dataset."""
    if Path(yaml_path).is_dir():
        return "classify"
    try:
        d = yaml.safe_load(Path(yaml_path).read_text()) or {}
    except (OSError, ValueError):
        return "detect"
    if d.get("kpt_shape"):
        return "pose"
    try:
        _, _, info = D.resolve(cfg, str(yaml_path))
        tr = (info["splits"].get("train") or {}).get("path")
    except SystemExit:
        tr = None
    if not tr:
        return "detect"
    t = Path(tr if isinstance(tr, str) else tr[0])
    lab = Path(str(t).replace("/images", "/labels")) if "/images" in str(t) else t.parent / "labels"
    n = 0
    if lab.is_dir():
        for f in lab.iterdir():
            if f.suffix != ".txt":
                continue
            n += 1
            try:
                for line in f.read_text().splitlines()[:5]:
                    k = len(line.split())
                    if k > 6 and (k - 1) % 2 == 0:
                        return "segment"
            except OSError:
                pass
            if n >= 30:
                break
    return "detect"


def datasets(cfg):
    out = []
    for name in cfg.datasets():
        try:
            src, _ = cfg.dataset_path(name)
            _, _, info = D.resolve(cfg, name)
            out.append({"ref": name, "title": name, "source": str(src), "task": guess_task(cfg, src), "nc": info["nc"],
                        "names": (info["names"] or [])[:12],
                        "splits": {k: v["images"] for k, v in info["splits"].items()}, "example": False})
        except (SystemExit, Exception) as e:  # noqa
            out.append({"ref": name, "title": name, "error": str(e)[:200], "example": False, "task": "detect", "splits": {}})
    return out + _minis(cfg) + _exports(cfg) + _benchmarks(cfg) + _roboflow(cfg) + _openimages(cfg) + [dict(x, example=True, splits={}) for x in EXAMPLES]


def _exports(cfg):
    """Datasets written by the Edit and export tab of the Datasets page."""
    from allyolo import dsinspect as DI
    out = []
    for e in DI.list_exports(cfg):
        try:
            _, _, info = D.resolve(cfg, e["ref"])
            out.append({"ref": e["ref"], "title": f"{e['title']} (pictures from the web)" if str(e.get('source') or '').startswith('Pictures from the web') else f"{e['title']} (copy of {e.get('source')})", "source": e["ref"], "task": guess_task(cfg, e["ref"]),
                        "nc": info["nc"], "names": (info["names"] or [])[:12], "splits": {k: v["images"] for k, v in info["splits"].items()},
                        "example": False, "export": True})
        except (SystemExit, Exception):  # noqa
            continue
    return out


def _roboflow(cfg):
    """Datasets downloaded from Roboflow on the Datasets page."""
    from allyolo import roboflow as RF
    out = []
    for m in RF.list_downloads(cfg):
        title = f"{m['title']} v{m['version']} (Roboflow)"
        try:
            _, _, di = D.resolve(cfg, m["ref"])
            out.append({"ref": m["ref"], "title": title, "source": m["ref"], "task": m["task"], "nc": di["nc"], "names": (di["names"] or [])[:12],
                        "splits": {k: v["images"] for k, v in di["splits"].items()}, "example": False, "roboflow": True})
        except (SystemExit, Exception) as e:  # noqa
            out.append({"ref": m["ref"], "title": title, "error": str(e)[:200], "example": False, "task": m["task"], "splits": {}, "roboflow": True})
    return out


def _openimages(cfg):
    """Classes of Open Images downloaded on the Datasets page, and OIDv4 ToolKit folders converted there."""
    from allyolo import openimages as OI
    out = []
    for m in OI.list_downloads(cfg):
        title = f"{m['title']} ({'OIDv4 ToolKit' if m.get('source', '').startswith('OIDv4') else 'Open Images'})"
        try:
            _, _, di = D.resolve(cfg, m["ref"])
            out.append({"ref": m["ref"], "title": title, "source": m["ref"], "task": m["task"], "nc": di["nc"], "names": (di["names"] or [])[:12],
                        "splits": {k: v["images"] for k, v in di["splits"].items()}, "example": False, "openimages": True})
        except (SystemExit, Exception) as e:  # noqa
            out.append({"ref": m["ref"], "title": title, "error": str(e)[:200], "example": False, "task": m["task"], "splits": {}, "openimages": True})
    return out


def _benchmarks(cfg):
    """Benchmark datasets downloaded on the Datasets page (COCO val2017, VOC, CIFAR ...)."""
    from allyolo import benchmarks as B
    out = []
    for d in B.DATASETS:
        info = B.marker(cfg, d)
        if not info or d["id"] in ("imagenet-val",) and B.marker(cfg, B.BY_ID["imagenet"]):
            continue
        ref = str(B.ref_of(cfg, d))
        try:
            _, _, di = D.resolve(cfg, ref)
            out.append({"ref": ref, "title": d["title"], "source": ref, "task": d["task"], "nc": di["nc"], "names": (di["names"] or [])[:12],
                        "splits": {k: v["images"] for k, v in di["splits"].items()}, "example": False, "benchmark": True})
        except (SystemExit, Exception) as e:  # noqa
            out.append({"ref": ref, "title": d["title"], "error": str(e)[:200], "example": False, "task": d["task"], "splits": {}, "benchmark": True})
    return out


# ------------------------------------------------------------------------------------------ runs
def _num(v):
    try:
        f = float(str(v).strip())
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def epochs_of(run_dir):
    """Rows of results.csv (Ultralytics, YOLOv5, YOLOv9) or results.txt (YOLOv7) as {epoch, metric: value}."""
    b = Path(run_dir) / "backend"
    f = b / "results.csv"
    rows = []
    if f.is_file():
        try:
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    rows.append({str(k).strip(): _num(v) for k, v in r.items() if k})
        except (OSError, csv.Error):
            pass
        return rows
    f = b / "results.txt"
    if f.is_file():
        for line in f.read_text(errors="replace").splitlines():
            t = line.split()
            if len(t) >= 12:
                try:
                    rows.append({"epoch": float(t[0].split("/")[0]), "train/box_loss": _num(t[2]), "train/obj_loss": _num(t[3]),
                                 "train/cls_loss": _num(t[4]), "metrics/precision": _num(t[8]), "metrics/recall": _num(t[9]),
                                 "metrics/mAP_0.5": _num(t[10]), "metrics/mAP_0.5:0.95": _num(t[11])})
                except ValueError:
                    continue
    return rows


def _pick(row, *pats):
    for p in pats:
        for k, v in row.items():
            if re.search(p, k) and v is not None:
                return v
    return None


def headline(row):
    """The few numbers worth showing for an epoch, whatever the model family."""
    if not row:
        return {}
    return {"mAP50": _pick(row, r"mAP50\(B\)$", r"mAP_0\.5$"), "mAP50_95": _pick(row, r"mAP50-95\(B\)$", r"mAP_0\.5:0\.95$"),
            "mask_mAP50_95": _pick(row, r"mAP50-95\(M\)$"), "pose_mAP50_95": _pick(row, r"mAP50-95\(P\)$"),
            "top1": _pick(row, r"accuracy_top1$"), "top5": _pick(row, r"accuracy_top5$"), "loss": _pick(row, r"^train/loss$"),
            "box_loss": _pick(row, r"^train/box_loss$", r"^train/box_om$"), "cls_loss": _pick(row, r"^train/cls_loss$")}


def summary(run, active_tags=()):
    m = run.read()
    rows = epochs_of(run.path)
    p = m.get("params") or {}
    status = m.get("status") or "created"
    if status in ("running", "created") and m.get("name") not in active_tags:
        status = "stopped"                         # the process is gone (cancelled, or the server restarted)
    best = (m.get("result") or {}).get("best")
    if not best:
        w = run.path / "weights" / "best.pt"
        best = str(w) if w.exists() else None
    met = {}
    mf = run.path / "metrics.json"
    if mf.is_file():
        try:
            met = json.loads(mf.read_text())
        except ValueError:
            met = {}
    imp = m.get("imported") or {}
    return {"id": run.path.name, "model": m.get("model"), "family": m.get("family"), "dataset": m.get("dataset"),
            "title": m.get("title"), "imported": imp.get("from"),
            "tag": m.get("name"), "status": status, "error": m.get("error"), "created": m.get("created"), "finished": m.get("finished"),
            "seconds": m.get("seconds"), "epochs": p.get("epochs"), "done": len(rows) or imp.get("done") or 0, "imgsz": p.get("imgsz"), "batch": p.get("batch"),
            "last": headline(rows[-1]) if rows else {}, "best": best,
            "metrics": {k: met.get(k) for k in ("precision", "recall", "mAP50", "mAP50_95", "top1", "top5") if met.get(k) is not None} if met else None}


def list_runs(cfg, active_tags=()):
    d = cfg.runs_dir / "train"
    out = []
    if d.is_dir():
        for p in sorted(d.iterdir(), reverse=True):
            if (p / "manifest.json").exists():
                try:
                    out.append(summary(Run(p), active_tags))
                except Exception:  # noqa
                    continue
    return out[:60]


def detail(cfg, rid, active_tags=()):
    p = cfg.runs_dir / "train" / Path(rid).name
    if not (p / "manifest.json").exists():
        return None
    r = Run(p)
    s = summary(r, active_tags)
    s["rows"] = epochs_of(p)
    log = p / "logs" / "backend.log"
    tail = []
    if log.is_file():
        try:
            txt = log.read_bytes()[-60000:].decode("utf-8", "replace")
            tail = [ln for ln in re.split(r"[\r\n]", re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", txt)) if ln.strip()][-80:]
        except OSError:
            pass
    s["log"] = tail
    s["path"] = str(p)
    return s


# ------------------------------------------------------------------------------------------ starting one
def plan(cfg, cat, req):
    """-> (steps, warnings, family, tag) for the background job that runs `allyolo train`."""
    from allyolo.web.installer import PlanError
    spec = cat.get(str(req.get("model") or ""))
    if spec is None:
        raise PlanError(f"Unknown model '{req.get('model')}'.")
    if spec.get("status") == "planned":
        raise PlanError(f"{spec['title']} is not available yet.")
    if spec["backend"] == "darknet":
        raise PlanError(f"{spec['title']} runs the original Darknet files, which AllYolo cannot train. Use YOLOv3u or a newer family.")
    if spec["backend"] == "transformers":
        raise PlanError(f"{spec['title']} is a Hugging Face model: it runs on the Inference, Compare and Small objects pages and suggests "
                        "labels, but AllYolo does not train it.")
    if spec.get("train") is False:
        raise PlanError(f"{spec['title']} runs on the Inference page and validates; Ultralytics cannot train it.")
    if spec["backend"] == "repo" and not (spec.get("commands") or {}).get("train"):
        raise PlanError(f"{spec['title']} runs on the Inference page; training it through AllYolo is not set up yet.")
    env = cfg.env(spec["env"])
    if not Path(env["python"]).exists():
        raise PlanError(f"{spec['title']} is not installed. Install it on the Models page first.")
    if env.get("overlay") and not env.get("overlay_ok"):
        raise PlanError(f"{spec['title']} needs one more install step. Click Install for it on the Models page first.")
    data = str(req.get("data") or "").strip()
    if not data:
        raise PlanError("Choose a dataset.")
    hold = float(req.get("holdout") or 0)
    if not D.is_builtin(cfg, data):
        try:
            info = D.resolve(cfg, data)[2]
        except SystemExit as e:
            raise PlanError(str(e))
        if not (info["splits"].get("train") or {}).get("exists"):
            raise PlanError(f"The dataset has no training pictures ({(info['splits'].get('train') or {}).get('path', 'no train entry in its data.yaml')}).")
        if D.has_val(info):
            hold = 0
        elif info.get("task") == "classify":
            raise PlanError("The dataset has no val/ (or valid/, test/) folder. Classification datasets need one, with a folder per class.")
        elif not hold:
            raise PlanError("The dataset has no validation pictures. Set some training pictures aside for validation, or pick another dataset.")
    elif spec["backend"] not in ("ultralytics", "torchvision"):
        raise PlanError("The COCO8 examples are downloaded by Ultralytics, so they work with the Ultralytics and torchvision families only.")
    epochs = max(1, int(req.get("epochs") or 1))
    tag = "web-" + uuid.uuid4().hex[:6]
    cmd = [sys.executable, "-m", "allyolo.cli", "train", spec["name"], "--data", data, "--epochs", str(epochs), "--name", tag]
    for k, flag in (("imgsz", "--imgsz"), ("batch", "--batch"), ("device", "--device"), ("workers", "--workers"), ("patience", "--patience")):
        if req.get(k) not in (None, ""):
            cmd += [flag, str(req[k])]
    if hold:
        cmd += ["--holdout", str(hold)]
    w = str(req.get("weights") or "")
    if w == "scratch":
        cmd.append("--scratch")
    elif w:
        cmd += ["--weights", w]
    title = f"Train {spec['name']} on {Path(data).stem if D.is_builtin(cfg, data) else data}, {epochs} epoch{'s' if epochs != 1 else ''}"
    steps = [{"key": "train", "title": title, "kind": "cmd", "skip": False, "epochs": epochs,
              "detail": "Starting. The first epoch also prepares the dataset cache.",
              "env_extra": {"ALLYOLO_HOME": str(cfg.root)}, "cmds": [(cmd, str(cfg.root))]}]
    return steps, [], spec["family"], tag


# ------------------------------------------------------------------------------------------ small versions of a dataset
def minis_dir(cfg):
    return cfg.root / "datasets"


def make_mini(cfg, ref, n=200, val_share=0.2, seed=0):
    """A small version of a dataset for quick checks: `n` pictures (a fixed random pick), as picture lists that point to the
    original files (nothing is copied), in <project>/datasets/<name>-mini<n>/. Validation pictures come from the dataset's
    own validation split when it has one."""
    import random
    from allyolo.web.installer import PlanError
    try:
        _, name, info = D.resolve(cfg, ref)
    except SystemExit as e:
        raise PlanError(str(e))
    if info.get("task") == "classify":
        raise PlanError("Small versions are made for detection datasets (data.yaml) only.")
    n = max(10, min(int(n), 100000))
    tr = info["splits"].get("train") or {}
    if not tr.get("exists"):
        raise PlanError(f"'{name}' has no training pictures to pick from.")
    train = [str(f) for x in (tr["path"] if isinstance(tr["path"], list) else [tr["path"]]) for f in D.list_images(x)]
    rnd = random.Random(seed)
    k_val = max(1, round(n * float(val_share)))
    if D.has_val(info):
        v = info["splits"]["val"]
        val = [str(f) for x in (v["path"] if isinstance(v["path"], list) else [v["path"]]) for f in D.list_images(x)]
        val = rnd.sample(val, min(k_val, len(val)))
    else:
        rnd.shuffle(train)
        val, train = train[:k_val], train[k_val:]
    train = rnd.sample(train, min(n - len(val), len(train)))
    if len(train) < 2:
        raise PlanError(f"'{name}' has too few pictures for a small version.")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(name).stem).strip("-") or "dataset"
    out = minis_dir(cfg) / f"{slug}-mini{n}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(sorted(train)) + "\n")
    (out / "val.txt").write_text("\n".join(sorted(val)) + "\n")
    d = {"path": str(out), "train": "train.txt", "val": "val.txt", "nc": info["nc"], "names": info["names"]}
    (out / "data.yaml").write_text(
        f"# {len(train) + len(val)} pictures picked from {info['source']} (seed {seed}); the lists point to the original files\n"
        + yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    return {"ref": str(out / "data.yaml"), "title": out.name, "train": len(train), "val": len(val)}


def _minis(cfg):
    out = []
    d = minis_dir(cfg)
    if d.is_dir():
        for y in sorted(d.glob("*/data.yaml")):
            try:
                _, _, info = D.resolve(cfg, str(y))
                out.append({"ref": str(y), "title": y.parent.name, "source": str(y), "task": guess_task(cfg, y), "nc": info["nc"],
                            "names": (info["names"] or [])[:12], "splits": {k: v["images"] for k, v in info["splits"].items()},
                            "example": False, "mini": True})
            except (SystemExit, Exception):  # noqa
                continue
    return out


# ------------------------------------------------------------------------------------------ the files of a training
KINDS = {".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".svg": "image", ".csv": "csv", ".yaml": "text", ".yml": "text",
         ".txt": "text", ".json": "text", ".log": "text", ".pt": "weights", ".onnx": "weights", ".engine": "weights", ".mp4": "video"}


def run_files(cfg, rid):
    p = cfg.runs_dir / "train" / Path(rid).name
    if not (p / "manifest.json").exists():
        return None
    out = []
    for f in sorted(p.rglob("*")):
        if len(out) >= 500:
            break
        if not f.is_file() or any(part.startswith(".") for part in f.relative_to(p).parts):
            continue
        rel = f.relative_to(p).as_posix()
        if rel in ("train.txt", "val.txt") or rel.endswith(".cache"):
            continue
        try:
            size = f.stat().st_size
        except OSError:
            continue
        out.append({"path": rel, "name": f.name, "size": size, "kind": KINDS.get(f.suffix.lower(), "other")})
    return out


def run_file(cfg, rid, rel):
    p = (cfg.runs_dir / "train" / Path(rid).name).resolve()
    f = (p / rel).resolve()
    if p not in f.parents or not f.is_file():
        # an imported training's weights/ holds links to the original files: those may be opened too
        g = Path(os.path.normpath(p / rel))
        if g.parent == p / "weights" and g.is_symlink() and g.is_file():
            return g.resolve()
        return None
    return f


def delete_runs(cfg, ids, active_tags=()):
    """Remove training folders for good. A training that is still running is left alone."""
    import shutil
    root = (cfg.runs_dir / "train").resolve()
    done, skipped = [], []
    for rid in ids:
        p = (root / Path(str(rid)).name).resolve()
        if p.parent != root or not (p / "manifest.json").exists():
            skipped.append({"id": rid, "reason": "not found"})
            continue
        s = summary(Run(p), active_tags)
        if s["status"] == "running":
            skipped.append({"id": rid, "reason": "still running: stop it first"})
            continue
        try:
            shutil.rmtree(p)
            done.append(rid)
        except OSError as e:
            skipped.append({"id": rid, "reason": str(e)})
    return {"deleted": done, "skipped": skipped}


# ------------------------------------------------------------------------------------------ importing trainings made elsewhere
# A training made outside AllYolo (a .pt file, or the folder Ultralytics wrote: weights/, results.csv, args.yaml, the charts)
# becomes one more row of the Trainings list: its numbers, charts and files can be looked at, and the model used on the
# Inference page or fine-tuned. The weights are not copied: weights/ holds links to them, so deleting the imported training
# removes only AllYolo's folder and never the original files.
_ARCH = re.compile(r"yolo[-_]?v?(\d{1,2})[-_]?([nsmlxbtce])(?:\d)?(?:[-_](seg|pose|obb|cls))?", re.I)
PLOTS = (".png", ".jpg", ".jpeg", ".svg", ".webp")


def _candidates(path):
    """A .pt, a training folder or a folder of .pt files / of training folders -> [(weights, training folder or None)]."""
    p = Path(os.path.expanduser(str(path))).resolve()
    if p.is_file():
        if p.suffix.lower() != ".pt":
            raise ValueError("Choose a .pt file or a folder.")
        run = p.parent.parent if p.parent.name == "weights" and ((p.parent.parent / "results.csv").is_file() or (p.parent.parent / "args.yaml").is_file()) else None
        return [(p, run)]
    if not p.is_dir():
        raise ValueError(f"{p} does not exist.")

    def one(d):
        for n in ("best.pt", "last.pt"):
            if (d / "weights" / n).is_file():
                return d / "weights" / n
        return None
    if one(p):
        return [(one(p), p)]
    if p.name == "weights" and one(p.parent):
        return [(one(p.parent), p.parent)]
    out = [(f, None) for f in sorted(p.glob("*.pt")) if f.is_file()]
    out += [(one(d), d) for d in sorted(p.iterdir()) if d.is_dir() and one(d)]
    if not out:
        raise ValueError(f"No .pt file in {p} (nor a weights/ folder in it or one level down).")
    return out[:40]


def _guess_model(cat, info, weights):
    """The architecture in AllYolo's catalog this was trained from: from the training settings, then the file name."""
    ta = info.get("train_args") or {}
    task = info.get("task") or ta.get("task")
    tries = [str(ta.get("model") or ""), str((info.get("arch") or {}).get("yaml_file") or ""), weights.stem, weights.parent.parent.name]
    for t in tries:
        if t and cat.get(Path(t).name) and "/" not in t.strip("./"):
            return cat.get(Path(t).name)["name"]
        for m in _ARCH.finditer(Path(t).name if t else ""):
            v, size, kind = m.group(1), m.group(2).lower(), (m.group(3) or "").lower()
            if not kind and task in ("segment", "pose", "obb", "classify"):
                kind = {"segment": "seg", "classify": "cls"}.get(task, task)
            for name in (f"yolo{v}{size}" + (f"-{kind}" if kind else ""), f"yolov{v}{size}" + (f"-{kind}" if kind else ""), f"yolo{v}{size}"):
                s = cat.get(name)
                if s:
                    return s["name"]
    return None


def _metrics(tm):
    """train_metrics ({'metrics/mAP50(B)': ..}) -> what metrics.json holds for a training made here."""
    if not isinstance(tm, dict):
        return {}

    def g(*keys):
        for k in keys:
            if tm.get(k) is not None:
                return tm[k]
        return None
    out = {"precision": g("metrics/precision(B)", "metrics/precision"), "recall": g("metrics/recall(B)", "metrics/recall"),
           "mAP50": g("metrics/mAP50(B)", "metrics/mAP_0.5"), "mAP50_95": g("metrics/mAP50-95(B)", "metrics/mAP_0.5:0.95"),
           "top1": g("metrics/accuracy_top1"), "top5": g("metrics/accuracy_top5")}
    return {k: v for k, v in out.items() if isinstance(v, (int, float))}


def import_look(cfg, cat, path):
    """What would be imported from path: one entry per model found, with what is known about it."""
    from allyolo import ptinfo as PT
    items = []
    for w, run in _candidates(path):
        e = {"weights": str(w), "folder": str(run) if run else None, "size": w.stat().st_size, "name": w.stem if w.stem not in ("best", "last") else (run or w.parent.parent).name}
        try:
            info = PT.read(w)
        except ValueError as ex:
            info, e["note"] = {}, str(ex)
        ta = info.get("train_args") or {}
        rows = epochs_of_folder(run) if run else []
        e.update(model=_guess_model(cat, info, w), task=info.get("task") or ta.get("task"), names=(info.get("names") or [])[:200],
                 dataset=_dataset_name(ta),
                 epochs=ta.get("epochs"), done=len(rows) or len(PT.results_rows(info)) or None, imgsz=ta.get("imgsz"), batch=ta.get("batch"),
                 date=str(info.get("date") or "")[:19].replace("T", " ") or None, version=info.get("version"),
                 table="results.csv" if rows else "inside the .pt" if PT.results_rows(info) else None,
                 metrics=_metrics(info.get("train_metrics")),
                 plots=len([f for f in run.iterdir() if f.suffix.lower() in PLOTS]) if run else 0,
                 arch=str(ta.get("model") or "") or None)
        e["already"] = _already(cfg, w)
        items.append(e)
    return {"path": str(Path(os.path.expanduser(str(path))).resolve()), "items": items}


def _dataset_name(ta):
    """The dataset a training used, as a short name: the data.yaml's folder (or its own name when it is not data.yaml)."""
    d = ta.get("data")
    if not isinstance(d, str) or not d.strip():
        return None
    p = Path(d.strip())
    if p.suffix in (".yaml", ".yml"):
        return (p.parent.name if p.stem == "data" and p.parent.name else p.stem)[:60]
    return p.name[:60] or None


def epochs_of_folder(d):
    """results.csv of an Ultralytics training folder (not one of AllYolo's, where it sits in backend/)."""
    f = Path(d) / "results.csv"
    rows = []
    if f.is_file():
        try:
            with open(f, newline="") as fh:
                rows = [{str(k).strip(): _num(v) for k, v in r.items() if k} for r in csv.DictReader(fh)]
        except (OSError, csv.Error):
            pass
    return rows


def _already(cfg, w):
    d = cfg.runs_dir / "train"
    if d.is_dir():
        for m in d.glob("*/manifest.json"):
            try:
                if (json.loads(m.read_text()).get("imported") or {}).get("weights") == str(w):
                    return m.parent.name
            except (OSError, ValueError):
                continue
    return None


def import_runs(cfg, cat, req):
    """req: {items: [{weights, folder?, model, title?}]} -> {imported: [run ids], skipped: [{weights, reason}]}"""
    import shutil
    import time
    from allyolo import ptinfo as PT
    from allyolo.runs import Run
    done, skipped = [], []
    for it in (req.get("items") or [])[:40]:
        w = Path(os.path.expanduser(str(it.get("weights") or ""))).resolve()
        if not w.is_file() or w.suffix.lower() != ".pt":
            skipped.append({"weights": str(w), "reason": "not a .pt file"})
            continue
        if _already(cfg, w):
            skipped.append({"weights": str(w), "reason": f"imported already ({_already(cfg, w)})"})
            continue
        run_dir = Path(it["folder"]).resolve() if it.get("folder") else None
        if run_dir and not run_dir.is_dir():
            run_dir = None
        try:
            info = PT.read(w)
        except ValueError:
            info = {}
        ta = info.get("train_args") or {}
        spec = cat.get(str(it.get("model") or "")) if it.get("model") else None
        model = spec["name"] if spec else (str(it.get("model") or "") or w.stem)
        dataset = _dataset_name(ta)
        title = str(it.get("title") or "").strip() or (w.stem if w.stem not in ("best", "last") else (run_dir or w.parent.parent).name)
        r = Run.create(cfg, "train", model, dataset, name="imported")
        try:
            b = r.path / "backend"
            b.mkdir()
            rows = 0
            if run_dir:
                for f in run_dir.iterdir():
                    if f.is_file() and (f.name in ("results.csv", "args.yaml", "results.txt", "opt.yaml", "hyp.yaml") or f.suffix.lower() in PLOTS) and f.stat().st_size < 20e6:
                        shutil.copy2(f, b / f.name)
                rows = len(epochs_of_folder(run_dir))
            if not (b / "results.csv").is_file():
                table = PT.results_rows(info)
                if table:
                    cols = list(table[0])
                    with open(b / "results.csv", "w", newline="") as fh:
                        wr = csv.DictWriter(fh, fieldnames=cols)
                        wr.writeheader()
                        wr.writerows(table)
                    rows = len(table)
            if ta and not (b / "args.yaml").is_file():
                (b / "args.yaml").write_text(yaml.safe_dump(ta, sort_keys=False))
            (r.path / "weights").mkdir()
            links = [w] + ([run_dir / "weights" / "last.pt"] if run_dir and w.name == "best.pt" and (run_dir / "weights" / "last.pt").is_file() else [])
            for f in links:
                try:
                    os.symlink(f, r.path / "weights" / ("best.pt" if f == w else f.name))
                except OSError:
                    pass                                    # no links on this file system: the path in the manifest still works
            met = _metrics(info.get("train_metrics"))
            if met:
                (r.path / "metrics.json").write_text(json.dumps(met, indent=1))
            when = str(info.get("date") or "")[:19].replace("T", " ") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(w.stat().st_mtime))
            r.update(status="ok", created=when, finished=when, title=title, family=spec["family"] if spec else None,
                     label=title, params={k: ta.get(k) for k in ("epochs", "imgsz", "batch", "device", "optimizer", "lr0", "patience") if ta.get(k) is not None},
                     result={"best": str(w)}, names=info.get("names"),
                     imported={"from": str(run_dir or w), "weights": str(w), "folder": str(run_dir) if run_dir else None,
                               "at": time.strftime("%Y-%m-%d %H:%M:%S"), "done": rows or None, "version": info.get("version")})
            done.append(r.path.name)
        except Exception as e:  # noqa
            shutil.rmtree(r.path, ignore_errors=True)
            skipped.append({"weights": str(w), "reason": str(e)[:200]})
    return {"imported": done, "skipped": skipped}
