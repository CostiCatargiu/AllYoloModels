"""Past runs for the web app: list them, read their saved detections, serve their video and single frames."""
import json
import mimetypes
import os
import threading
from pathlib import Path

from allyolo.runs import Run
from allyolo.web import system

_probe_cache = {}
_caps = {}
_lock = threading.Lock()


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def allowed(cfg, path):
    """Files the browser may fetch: media inside the web roots or inside the runs folder."""
    p = Path(os.path.expanduser(str(path))).resolve()
    rs = system.roots(cfg) + [cfg.runs_dir.resolve()]
    if not system.inside(p, rs):
        raise PermissionError("outside the allowed folders")
    if p.suffix.lower() not in system.VIDEO_EXT | system.IMAGE_EXT:
        raise PermissionError("not a video or image file")
    if not p.is_file():
        raise FileNotFoundError(str(p))
    return p


def probe(path):
    """fps, frame count and size of a video, or None."""
    p = Path(path)
    if not p.is_file():
        return None
    key = (str(p), p.stat().st_mtime)
    if key in _probe_cache:
        return _probe_cache[key]
    cv2 = _cv2()
    info = None
    if cv2 is not None and p.suffix.lower() in system.VIDEO_EXT:
        cap = cv2.VideoCapture(str(p))
        if cap.isOpened():
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            info = {"fps": round(cap.get(cv2.CAP_PROP_FPS) or 30.0, 3), "total": n or None,
                    "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
        cap.release()
    _probe_cache[key] = info
    return info


def _count_lines(f):
    try:
        with open(f, "rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def summary(run):
    m = run.read()
    res = m.get("result") or {}
    speed = res.get("speed") or {}
    f = run.path / "preds.jsonl"
    src = m.get("source")
    out = None
    for cand in (speed.get("output"), res.get("save_dir")):
        if cand and Path(str(cand)).is_file():
            out = str(cand)
            break
    return {
        "id": run.path.name, "model": m.get("label") or m.get("model"), "family": m.get("family"),
        "weights": m.get("weights"), "source": src, "source_exists": bool(src and Path(str(src)).exists()),
        "created": m.get("created"), "seconds": m.get("seconds"), "status": m.get("status"), "live": bool(res.get("live")),
        "frames": speed.get("frames") or res.get("n") or _count_lines(f),
        "avg_ms": speed.get("avg_ms") if "avg_ms" in speed else None,
        "conf": (m.get("params") or {}).get("conf"), "size": f.stat().st_size if f.exists() else 0,
        "has_names": bool(res.get("names")), "output": out, "thumb": _first_image(src),
    }


def _first_image(src):
    """A picture to show for a run made on a folder of pictures (the first one, without reading the whole folder)."""
    p = Path(str(src or ""))
    if p.is_file():
        return str(p) if p.suffix.lower() in system.IMAGE_EXT else None
    if not p.is_dir():
        return None
    try:
        for _ in range(4):
            names = sorted(os.listdir(p))
            img = next((n for n in names if Path(n).suffix.lower() in system.IMAGE_EXT), None)
            if img:
                return str(p / img)
            sub = next((n for n in names if (p / n).is_dir() and not n.startswith(".")), None)
            if not sub:
                return None
            p = p / sub
    except OSError:
        return None
    return None


def list_runs(cfg):
    d = cfg.runs_dir / "predict"
    out = []
    if d.is_dir():
        for p in sorted(d.iterdir(), reverse=True):
            if (p / "manifest.json").exists() and (p / "preds.jsonl").exists():
                try:
                    out.append(summary(Run(p)))
                except Exception:  # noqa
                    continue
    return out


def delete(cfg, rid, busy=()):
    """Remove a saved run (its folder under runs/predict/: manifest, detections, recorded video). The video it was made
    on is not touched. busy: ids of runs a session is still writing."""
    import shutil
    name = Path(str(rid)).name
    p = cfg.runs_dir / "predict" / name
    if not name or name in (".", "..") or not (p / "manifest.json").exists():
        raise FileNotFoundError(rid)
    if name in set(busy):
        raise PermissionError("this run is still running - stop it first")
    shutil.rmtree(p)
    return {"deleted": name}


def detail(cfg, rid, cat=None):
    p = cfg.runs_dir / "predict" / Path(rid).name
    if not (p / "manifest.json").exists():
        return None
    run = Run(p)
    s = summary(run)
    m = run.read()
    names = (m.get("result") or {}).get("names") or {}
    s["names"] = {str(k): v for k, v in names.items()} if isinstance(names, dict) else {str(i): n for i, n in enumerate(names)}
    s["params"] = m.get("params") or {}
    s["task"] = model_task(m, cat)
    s["skeleton"] = m.get("skeleton")
    s["media"] = probe(s["source"]) if s["source_exists"] else None
    s["is_video"] = bool(s["source"] and Path(str(s["source"])).suffix.lower() in system.VIDEO_EXT)
    s["images"], s["image_root"] = images_of(s["source"]) if s["source_exists"] and not s["is_video"] else (None, None)
    return s


def model_task(m, cat=None):
    """detect | segment | pose | classify of the model of a run. Runs made before 'model_task' was saved: the run's task
    when it was overwritten with the model's, else the catalog's entry for the model."""
    t = m.get("model_task") or (m.get("task") if m.get("task") in ("segment", "pose", "classify") else None)
    if t:
        return t
    if cat is not None:
        for k in (m.get("model"), m.get("label")):
            try:
                spec = cat.get(k) if k else None
            except Exception:  # noqa
                spec = None
            if spec and spec.get("task"):
                return spec["task"]
    return "detect"


def images_of(source, limit=50000):
    """The pictures of an image run, in the order the live worker read them (frame i = picture i), relative to the folder."""
    p = Path(str(source))
    if p.is_file() and p.suffix.lower() in system.IMAGE_EXT:
        return [p.name], str(p.parent)
    if not p.is_dir():
        return None, None
    files = sorted(f for f in p.rglob("*") if f.suffix.lower() in system.IMAGE_EXT)
    if len(files) > limit:
        return None, None
    return [f.relative_to(p).as_posix() for f in files], str(p)


def preds_file(cfg, rid):
    f = cfg.runs_dir / "predict" / Path(rid).name / "preds.jsonl"
    return f if f.is_file() else None


def media_type(p):
    return mimetypes.guess_type(str(p))[0] or "application/octet-stream"


def frame_jpeg(path, n, width=0, quality=82):
    """Frame n of a video (or the image itself) as JPEG bytes. A capture stays open between calls so that
    reading the next frame is cheap."""
    cv2 = _cv2()
    if cv2 is None:
        raise RuntimeError("OpenCV is not installed in the server environment")
    p = Path(path)
    with _lock:
        if p.suffix.lower() in system.IMAGE_EXT:
            im = cv2.imread(str(p))
        else:
            key = str(p)
            cap, pos = _caps.get(key, (None, -1))
            if cap is None:
                if len(_caps) >= 2:
                    for k in list(_caps):
                        _caps.pop(k)[0].release()
                cap, pos = cv2.VideoCapture(key), -1
                if not cap.isOpened():
                    raise RuntimeError("cannot open the video")
            if pos != n - 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, im = cap.read()
            _caps[key] = (cap, n if ok else -1)
            if not ok:
                im = None
        if im is None:
            raise IndexError("no such frame")
        if width and im.shape[1] > width:
            im = cv2.resize(im, (width, max(1, round(im.shape[0] * width / im.shape[1]))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()


def describe(cfg, path):
    """What the setup form needs to preview a source: kind, size and, for a video, fps / frames / resolution."""
    p = Path(os.path.expanduser(str(path))).resolve()
    if not system.inside(p, system.roots(cfg)):
        raise PermissionError("outside the allowed folders (web.roots in allyolo.yaml)")
    if p.is_dir():
        imgs = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in system.IMAGE_EXT and not f.name.startswith("."))
        return {"kind": "folder", "name": p.name, "path": str(p), "count": len(imgs), "first": str(imgs[0]) if imgs else None}
    if not p.is_file():
        raise FileNotFoundError(str(p))
    ext = p.suffix.lower()
    out = {"name": p.name, "path": str(p), "size": p.stat().st_size}
    if ext in system.VIDEO_EXT:
        pr = probe(p) or {}
        out.update(kind="video", **pr)
        if pr.get("total") and pr.get("fps"):
            out["duration"] = round(pr["total"] / pr["fps"], 2)
    elif ext in system.IMAGE_EXT:
        out["kind"] = "image"
    else:
        raise PermissionError("not a video or image file")
    return out
