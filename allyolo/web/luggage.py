"""Unattended luggage (web app): plans a pipeline run as a server job and lists the runs it left behind. The run folder is
<runs>/luggage/<name>/ (so the browser can fetch its preview and video through /api/media)."""
import json
import os
import time
import uuid
from pathlib import Path

from allyolo import ours as OURS
from allyolo.web import system

RUNNER = Path(__file__).resolve().parent.parent / "runners" / "luggage_runner.py"
PARAMS = {  # key: (type, low, high)
    "unattended_seconds": (float, 1, 3600), "conf_luggage": (float, 0.01, 0.95), "conf_person": (float, 0.01, 0.95),
    "imgsz": (int, 320, 2560), "owner_grace_sec": (float, 0, 60), "frame_limit": (int, 0, 10 ** 9), "only_owners": (int, 0, 1), "clean_view": (int, 0, 1), "hide_labels": (int, 0, 1),
}


def root(cfg):
    return Path(cfg.runs_dir) / "luggage"


def _slug(s):
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in s).strip("-")[:40] or "video"


def default_person(cfg, model):
    """The official COCO model of the same family and the x size (what the paper uses for persons), if it is downloaded."""
    fam = "yolo26" if str(model or "").startswith("yolo26") else "yolo12"
    f = Path(cfg.weights_dir) / "ultralytics" / f"{fam}x.pt"
    return str(f) if f.is_file() else f"{fam}x.pt"


def infer_arch(cat, path):
    """Which catalog model (and so which environment) a weights file belongs to, from its name; YOLOv12 when the name says nothing."""
    import re
    stem = Path(path).stem.lower()
    if cat.get(stem):
        return stem
    m = re.search(r"yolo-?v?(12|26)", stem)
    if m:
        return f"yolo{m.group(1)}s"
    return "yolo12s"


def plan(cfg, cat, req):
    from allyolo.web.installer import PlanError
    video = Path(os.path.expanduser(str(req.get("video") or "").strip()))
    if not str(req.get("video") or "").strip():
        raise PlanError("Choose a video.")
    video = video.resolve()
    if not video.is_file():
        raise PlanError(f"Video not found: {video}")
    if not system.inside(video, system.roots(cfg)):
        raise PlanError("That video is outside the folders AllYolo may use (web.roots in allyolo.yaml).")
    lug = Path(os.path.expanduser(str(req.get("luggage") or "").strip()))
    if not str(req.get("luggage") or "").strip() or not lug.is_file():
        raise PlanError("Choose the luggage model: a .pt file that exists.")
    arch = str(req.get("model") or "").strip() or infer_arch(cat, lug)
    spec = cat.get(arch)
    if spec is None:
        raise PlanError(f"Cannot tell which environment runs {lug.name}.")
    same = bool(req.get("same_model"))      # one model for luggage and people: it is loaded once and run once per frame
    person = str(lug) if same else (str(req.get("person") or "").strip() or default_person(cfg, arch))
    if os.sep in person and not Path(os.path.expanduser(person)).is_file():
        raise PlanError(f"Person model not found: {person}")
    # Both detectors run in one environment, so it has to suit both: YOLOv12 weights only load in the YOLOv12 code base,
    # YOLO26 weights only in a recent Ultralytics.
    pa = infer_arch(cat, person) if Path(person).name else arch
    for pick in (a for a in (arch, pa) if a.startswith("yolo12")), (a for a in (arch, pa) if a.startswith("yolo26")):
        found = next(pick, None)
        if found:
            arch = found
            spec = cat.get(arch)
            break
    env = cfg.env(spec["env"])
    pre = []
    rt = "rtdetr" in (lug.name + person).lower()
    if rt:
        # the current RT-DETR weights give collapsed boxes in Ultralytics 8.3 (the research environments); they need 8.4+
        latest = cfg.env("ultralytics-latest")
        if Path(latest["python"]).exists():
            env = latest
            if not latest.get("overlay_ok"):
                from allyolo import envs as ENVS
                pre = [dict(ENVS.overlay_step(latest), kind="cmd", skip=False)]
    if not (Path(env["python"]).exists() or __import__("shutil").which(env["python"])):
        raise PlanError(f"The {spec['title']} environment does not exist yet. Install {spec['title']} from the Models page first.")
    params = {}
    for k, (typ, lo, hi) in PARAMS.items():
        v = (req.get("params") or {}).get(k)
        if v in (None, ""):
            continue
        try:
            v = typ(v)
        except (TypeError, ValueError):
            raise PlanError(f"{k}: not a number.")
        params[k] = min(hi, max(lo, v))
    name = f"{time.strftime('%Y%m%d-%H%M%S')}__{_slug(video.stem)}__{uuid.uuid4().hex[:4]}"
    run_dir = root(cfg) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    label = str(req.get("label") or lug.stem)
    device = str(req.get("device") if req.get("device") not in (None, "") else cfg.defaults.get("device", "0"))
    tracker = str(req.get("tracker") or "ours")
    if tracker not in ("ours", "sort", "bytetrack"):
        raise PlanError("tracker must be ours, sort or bytetrack")
    imp = req.get("improve") or []
    if isinstance(imp, str):
        imp = ["spawn", "unseen", "owner", "guard", "anchor"] if imp in ("all", "improved") else [x for x in imp.replace(" ", "").split(",") if x and x not in ("off", "paper")]
    bad = [x for x in imp if x not in ("spawn", "unseen", "owner", "guard", "anchor")]
    if bad:
        raise PlanError("improve must be a list of spawn, unseen, owner, guard, anchor (or 'all' / 'off')")
    focus = []
    for tok in str(req.get("focus") or "").replace(";", ",").replace(" ", ",").split(","):
        tok = tok.strip().lstrip("#").lstrip("LlBbTtCc")
        digits = "".join(ch for ch in tok if ch.isdigit())
        if digits:
            focus.append(int(digits))
    dedupe = str(req.get("dedupe") or "auto")
    if dedupe not in ("auto", "off", "on", "strict"):
        raise PlanError("dedupe must be auto, off, on or strict")
    if dedupe == "auto":     # a detector without NMS of its own (RT-DETR) leaves duplicate and nested boxes
        dedupe = "on" if ("rtdetr" in lug.name.lower() or "rtdetr" in str(person).lower()) else "off"
    job = {"improve": imp, "dedupe": dedupe, "focus": focus, "tracker": tracker, "video": str(video), "luggage": str(lug), "person": os.path.expanduser(person), "label": label, "device": device, "params": params,
           "request": {k: req.get(k) for k in ("video", "luggage", "model", "person", "device", "params", "same_model", "label", "tracker", "focus", "dedupe", "improve")},
           "run_dir": str(run_dir), "pythonpath": env.get("pythonpath") or [], "reid_weights": str(Path(cfg.weights_dir) / "reid" / "osnet_x1_0_msmt17.pt")}
    which = "v12" if arch.startswith("yolo12") else "v26" if arch.startswith("yolo26") else None
    patch = Path(os.path.expanduser(str(req.get("patches") or OURS.PATCHES))) / (which or "-") / "ultralytics"
    if which and patch.is_dir():
        job.update(patch_src=str(patch), patch_cache=str(root(cfg) / ".patched" / which), patch_git=OURS.PATCH_GIT[which])
    (run_dir / "job.json").write_text(json.dumps(job, indent=1))
    cmd = [env["python"], str(RUNNER), str(run_dir / "job.json")]
    extra = {"PYTHONUNBUFFERED": "1"}
    if env.get("pythonpath"):
        extra["PYTHONPATH"] = os.pathsep.join(env["pythonpath"])
    step = {"key": "luggage", "title": f"Watch {video.name}", "kind": "cmd", "skip": False, "detail": f"{label}, alarm after {params.get('unattended_seconds', 10):g} s",
            "env_extra": extra, "cmds": [(cmd, str(run_dir))]}
    warnings = []
    if rt and pre:
        warnings.append("RT-DETR needs a newer Ultralytics than your research environments have. It is installed next to the environment first (a few minutes, once).")
    if which and "patch_src" not in job:
        warnings.append(f"The paper's patched Ultralytics files were not found ({patch}); the luggage weights will only load if this environment already has them.")
    if device == "cpu":
        warnings.append("On the CPU this is slow: every frame runs two detectors and a re-identification network.")
    return pre + [step], warnings, f"Unattended luggage: {video.name}", {"run": name, "dir": str(run_dir)}


def _read(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def runs(cfg, limit=30):
    out = []
    d = root(cfg)
    if not d.is_dir():
        return out
    for p in sorted((x for x in d.iterdir() if x.is_dir() and not x.name.startswith(".")), key=lambda x: x.name, reverse=True)[:limit]:
        s = _read(p / "summary.json")
        job = _read(p / "job.json") or {}
        item = {"id": p.name, "dir": str(p), "video": (s or job).get("video"), "label": job.get("label"), "tracker": job.get("tracker") or "ours", "improve": job.get("improve") or [], "luggage": job.get("luggage"), "request": job.get("request"),
                "state": (s or {}).get("status") or "unfinished", "error": (s or {}).get("error"), "alarms": (s or {}).get("alarms"),
                "frames": (s or {}).get("frames"), "fps": (s or {}).get("fps"), "seconds": (s or {}).get("seconds"),
                "started": (s or {}).get("started") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
                "params": (s or {}).get("params") or job.get("params"), "preview": str(p / "preview.jpg") if (p / "preview.jpg").is_file() else None}
        for k, f in (("video_out", "annotated_web.mp4"), ("video_raw", "annotated.mp4")):
            item[k] = str(p / f) if (p / f).is_file() else None
        out.append(item)
    return out


MODEL_DIRS = ["~/Doctorat/YoloLib/YoloModels/YoloV12/Luggage/runs/BestLuggageArchs"]


def found_models(cfg, cat, known):
    """Every .pt under the folders of trained luggage models (config key luggage_model_dirs), so they can be picked without adding them one by one."""
    import re
    out, seen = [], set()
    dirs = cfg.data.get("luggage_model_dirs") or MODEL_DIRS
    for d in dirs:
        base = Path(os.path.expanduser(str(d)))
        if not base.is_dir():
            continue
        files = sorted(base.rglob("*.pt"), key=lambda f: (len(f.relative_to(base).parts), str(f)))  # shallow copies first
        for f in files:
            rel = f.relative_to(base)
            if len(rel.parts) > 7 or f.stem == "last" or re.fullmatch(r"best\d+", f.stem) or str(f) in known or any(x.startswith(".") for x in rel.parts):
                continue
            st = f.stat()
            if (st.st_size, int(st.st_mtime)) in seen:  # the same file copied into xmodels/ and weights/
                continue
            seen.add((st.st_size, int(st.st_mtime)))
            parts = [x for x in rel.with_suffix("").parts if x != "weights"]
            fam = "26" if re.search(r"26", "/".join(rel.parts)) else "12"
            size = None
            for part in [f.stem] + [x for x in reversed(rel.parts[:-1])]:
                m = re.search(r"(?:12|26)([nsmlx])(?![a-z])", part.lower())
                if m:
                    size = m.group(1)
                    break
            arch = f"yolo{fam}{size or 's'}"
            if not cat.get(arch):
                arch = f"yolo{fam}s"
            out.append({"id": "found-" + re.sub(r"[^a-z0-9]+", "-", str(rel).lower()), "group": "Luggage", "title": " / ".join([base.name] + parts),
                        "model": arch, "path": str(f), "note": "found in " + str(base), "exists": True, "size": st.st_size, "user": False})
            if len(out) >= 300:
                return out
    return out


def state(cfg, cat, installer):
    models = [m for m in OURS.listing(cfg) if m["group"] == "Luggage" and m["exists"]]
    models += found_models(cfg, cat, {m["path"] for m in models})
    pretrained = sorted(str(f) for f in (Path(cfg.weights_dir)).rglob("*.pt")) if Path(cfg.weights_dir).is_dir() else []
    return {"models": models, "pretrained": pretrained, "runs": runs(cfg), "root": str(root(cfg)),
            "active": [dict(i.result or {}, id=i.id) for i in installer.items.values() if i.kind == "luggage" and i.state == "running"]}


def delete(cfg, rid):
    import shutil
    p = (root(cfg) / rid).resolve()
    if p.parent != root(cfg).resolve() or not p.is_dir():
        raise ValueError("No such run.")
    shutil.rmtree(p)
