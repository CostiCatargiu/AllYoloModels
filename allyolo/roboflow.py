"""Download a dataset from Roboflow (a Universe project or one of your own) as a YOLO dataset, for detection, segmentation or classification.

    allyolo get-roboflow https://universe.roboflow.com/workspace/project/3 --task auto
    allyolo get-roboflow workspace/project --task segment          (no version: the latest one)

The API key comes from the ROBOFLOW_API_KEY variable or from the file the web app saves (<AllYolo>/.allyolo/roboflow.json, readable by you only).
It is never put on a command line or in a log line. Datasets land in <AllYolo>/datasets/roboflow/<workspace>-<project>-v<version>/.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from allyolo import benchmarks as B

API = os.environ.get("ROBOFLOW_API_URL", "https://api.roboflow.com")      # the variable is for tests
MARKER = ".allyolo-roboflow.json"
# what the user asks for -> the export format of Roboflow (the YOLOv8 one carries polygons for segmentation projects)
FORMAT = {"detect": "yolov8", "segment": "yolov8", "classify": "folder"}
# project type (Roboflow's words) -> the task it can give
PROJECT_TASK = {"object-detection": "detect", "instance-segmentation": "segment", "classification": "classify"}
TASK_WORD = {"detect": "detection", "segment": "segmentation", "classify": "classification"}
TYPE_WORD = {"object-detection": "object detection", "instance-segmentation": "instance segmentation", "classification": "single-label classification",
             "multi-label-classification": "multi-label classification", "keypoint-detection": "keypoint detection",
             "semantic-segmentation": "semantic segmentation"}


class RoboflowError(Exception):
    pass


def root(cfg):
    return Path(cfg.root) / "datasets" / "roboflow"


def _keyfile(cfg):
    return Path(cfg.root) / ".allyolo" / "roboflow.json"


# --------------------------------------------------------------------------------------------- the key
def saved_key(cfg):
    try:
        return json.loads(_keyfile(cfg).read_text()).get("key") or ""
    except (OSError, ValueError):
        return ""


def save_key(cfg, key):
    f = _keyfile(cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"key": key.strip()}))
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass


def forget_key(cfg):
    try:
        _keyfile(cfg).unlink()
    except OSError:
        pass


def key_info(cfg):
    k = saved_key(cfg)
    return {"saved": bool(k), "hint": k[-4:] if len(k) >= 8 else ""}


def clean(text, key=""):
    """An error text without the key in it."""
    t = str(text)
    if key:
        t = t.replace(key, "***")
    return re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", t)


# --------------------------------------------------------------------------------------------- what to download
def parse_ref(text):
    """'https://universe.roboflow.com/ws/project/dataset/3', 'https://app.roboflow.com/ws/project/3', 'ws/project/3', 'ws/project'
    -> (workspace, project, version or None)."""
    t = (text or "").strip()
    if not t:
        raise RoboflowError("Give the Roboflow link, or workspace/project/version.")
    t = re.sub(r"^https?://", "", t)
    t = t.split("?")[0].split("#")[0].strip("/")
    parts = [p for p in t.split("/") if p]
    if parts and re.match(r"^(universe|app|public|www)\.roboflow\.com$", parts[0], re.I):
        parts = parts[1:]
    elif parts and "." in parts[0] and parts[0].lower().endswith("roboflow.com"):
        parts = parts[1:]
    if parts and parts[0] in ("browse", "universe"):
        raise RoboflowError("That link is a list of datasets. Open one dataset and copy its link (it ends with the project name).")
    if len(parts) < 2:
        raise RoboflowError("That is not a project: it needs workspace/project, for example universe.roboflow.com/my-team/my-project.")
    ws, proj = parts[0], parts[1]
    ver = None
    rest = parts[2:]
    for p in rest:                       # the version is the last number; '.../dataset/3', '.../3', '.../model/3'
        if p.isdigit():
            ver = int(p)
    if not re.match(r"^[A-Za-z0-9._-]+$", ws) or not re.match(r"^[A-Za-z0-9._-]+$", proj):
        raise RoboflowError("The workspace and project may only contain letters, digits, '-', '_' and '.'.")
    return ws, proj, ver


def folder_name(ws, proj, ver):
    return f"{ws}-{proj}-v{ver}"


# --------------------------------------------------------------------------------------------- the API
def _get_json(url, key=""):
    req = urllib.request.Request(url, headers={"User-Agent": "AllYolo"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")
            msg = (json.loads(body).get("error") or {})
            msg = msg.get("message") if isinstance(msg, dict) else msg
        except Exception:  # noqa
            msg = None
        if e.code in (401, 403):
            raise RoboflowError("Roboflow did not accept the API key (or the key has no access to that project). Copy it again from "
                                "Roboflow: Settings, then API keys.") from None
        if e.code == 404:
            raise RoboflowError("Roboflow does not know that workspace, project or version. " + (clean(msg, key) if msg else "")) from None
        raise RoboflowError(f"Roboflow answered {e.code}. {clean(msg or body[:200], key)}") from None
    except urllib.error.URLError as e:
        raise RoboflowError(f"Could not reach Roboflow: {clean(e.reason, key)}") from None


def project_info(ws, proj, key):
    q = urllib.parse.urlencode({"api_key": key})
    return _get_json(f"{API}/{ws}/{proj}?{q}", key)


def latest_version(info):
    vs = []
    for v in info.get("versions") or []:
        m = re.search(r"/(\d+)$", str(v.get("id", "")))
        n = v.get("version") if isinstance(v.get("version"), int) else (int(m.group(1)) if m else None)
        if n is not None:
            vs.append((v.get("created") or 0, n))
    if not vs:
        raise RoboflowError("This project has no generated version yet. In Roboflow, open the project and press Generate.")
    return max(vs)[1]


def resolve_task(project_type, wanted):
    """The task to download: what the user chose, checked against what the project can give."""
    can = PROJECT_TASK.get(project_type)
    word = TYPE_WORD.get(project_type, project_type or "unknown type")
    if can is None:
        raise RoboflowError(f"This project is {word}; AllYolo reads detection, segmentation and single-label classification projects.")
    if wanted in (None, "", "auto"):
        return can
    if wanted not in FORMAT:
        raise RoboflowError(f"Unknown type '{wanted}': detection, segmentation or classification.")
    if wanted != can:
        raise RoboflowError(f"This project is {word}, so Roboflow can only give it as {TASK_WORD[can]}, not as {TASK_WORD[wanted]}. "
                            f"Choose {TASK_WORD[can]}, or Auto.")
    return wanted


def export_link(ws, proj, ver, fmt, key):
    q = urllib.parse.urlencode({"api_key": key})
    r = _get_json(f"{API}/{ws}/{proj}/{ver}/{fmt}?{q}", key)
    link = (r.get("export") or {}).get("link") or (r.get("version") or {}).get("export", {}).get("link")
    if not link:
        raise RoboflowError("Roboflow did not give a download link for this version. Open it on roboflow.com and press Download dataset once, then try again.")
    return link


# --------------------------------------------------------------------------------------------- tidy the unpacked dataset
def _fix_yaml(dest, task):
    """Roboflow's data.yaml points at '../train/images' (a layout of its own): make the paths explicit, named after the folders that exist."""
    import yaml
    f = dest / "data.yaml"
    y = yaml.safe_load(f.read_text()) if f.exists() else {}
    y = y if isinstance(y, dict) else {}
    out = {"path": str(dest)}
    for key, names in (("train", ("train",)), ("val", ("valid", "val", "validation")), ("test", ("test",))):
        for n in names:
            if (dest / n / "images").is_dir():
                out[key] = f"{n}/images"
                break
    if "train" not in out:
        raise RoboflowError("The download has no train/images folder: it is not a YOLO export.")
    if "val" not in out:
        out["val"] = out["train"]
    nm = y.get("names")
    if isinstance(nm, dict):
        nm = [nm[k] for k in sorted(nm, key=lambda x: int(x))]
    out["nc"] = len(nm or [])
    out["names"] = list(nm or [])
    if f.exists():
        shutil.copy2(f, dest / "data.roboflow.yaml")
    f.write_text("# written by AllYolo from the Roboflow export (the original is data.roboflow.yaml)\n" + yaml.safe_dump(out, sort_keys=False, allow_unicode=True))


def _count(dest, task):
    n = 0
    for sp in ("train", "valid", "val", "test"):
        d = dest / sp
        if task == "classify":
            n += sum(1 for _ in d.rglob("*") if _.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")) if d.is_dir() else 0
        elif (d / "images").is_dir():
            n += sum(1 for _ in (d / "images").iterdir())
    return n


# --------------------------------------------------------------------------------------------- the whole job
def get(cfg, ref, task="auto", version=None, key=None, log=print):
    key = (key or os.environ.get("ROBOFLOW_API_KEY") or saved_key(cfg) or "").strip()
    if not key:
        raise RoboflowError("The API key is missing. In Roboflow: Settings, then API keys.")
    ws, proj, ver = parse_ref(ref)
    ver = int(version) if version else ver
    B.progress(0.02, "Asking Roboflow about the project", force=True)
    info = project_info(ws, proj, key)
    p = info.get("project") or info
    if os.environ.get("ROBOFLOW_REMEMBER") == "1":
        save_key(cfg, key)                  # Roboflow accepted it
    task = resolve_task(p.get("type"), task)
    if ver is None:
        ver = latest_version(info)
    B.progress(0.05, f"{p.get('name') or proj}: version {ver}, {TASK_WORD[task]}", force=True)
    link = export_link(ws, proj, ver, FORMAT[task], key)
    dest = root(cfg) / folder_name(ws, proj, ver)
    if (dest / MARKER).exists():
        raise RoboflowError(f"{dest.name} is already downloaded.")
    tmp = root(cfg) / (dest.name + ".download")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    zf = tmp / "export.zip"
    try:
        try:
            B.fetch(link, zf, label=f"{proj} v{ver}")
        except Exception as e:                 # noqa
            raise RoboflowError(f"The download stopped: {clean(e, key)}") from None
        B.unzip(zf, tmp / "data", label=f"{proj} v{ver}")
        zf.unlink(missing_ok=True)
        if task == "classify" and (tmp / "data" / "valid").is_dir() and not (tmp / "data" / "val").is_dir():
            (tmp / "data" / "valid").rename(tmp / "data" / "val")        # the name the rest of AllYolo knows
        data = tmp / "data"
        if dest.exists():
            shutil.rmtree(dest)
        data.rename(dest)
        if task != "classify":
            try:
                _fix_yaml(dest, task)       # after the move: the yaml holds the final path
            except Exception:
                shutil.rmtree(dest, ignore_errors=True)
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    meta = {"workspace": ws, "project": proj, "version": ver, "task": task, "format": FORMAT[task], "title": p.get("name") or proj,
            "type": p.get("type"), "images": _count(dest, task), "downloaded": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "url": f"https://universe.roboflow.com/{ws}/{proj}/dataset/{ver}"}
    (dest / MARKER).write_text(json.dumps(meta, indent=1))
    B.progress(1.0, f"Ready: {meta['images']:,} pictures", force=True)
    return dest, meta


# --------------------------------------------------------------------------------------------- what is on the disk
def list_downloads(cfg):
    out = []
    r = root(cfg)
    if not r.is_dir():
        return out
    for d in sorted(r.iterdir()):
        m = d / MARKER
        if d.is_dir() and m.exists():
            try:
                meta = json.loads(m.read_text())
            except (OSError, ValueError):
                continue
            ref = d if meta.get("task") == "classify" else d / "data.yaml"
            out.append(dict(meta, folder=str(d), ref=str(ref)))
    return out


def delete(cfg, name):
    d = root(cfg) / name
    if not (d / MARKER).exists() or d.resolve().parent != root(cfg).resolve():
        raise RoboflowError("Not a Roboflow download.")
    shutil.rmtree(d)


# --------------------------------------------------------------------------------------------- "datasets created by me"
# The author's own datasets, from the READMEs of their repositories; more are added on the page and kept in <AllYolo>/.allyolo/mydatasets.json
MINE_DEFAULTS = [
    {"id": "luggage-v6", "title": "LuggageDataset v6", "workspace": "guns-detection-cvwjs", "project": "luggagedataset-24pgo", "version": 6, "task": "detect",
     "note": "Abandoned luggage: backpack, bag, trolley. The version used in the paper."},
    {"id": "weapon-v13", "title": "WeaponDataset v13", "workspace": "gundetectiondataset", "project": "weapondataset-oi2g3", "version": 13, "task": "detect",
     "note": "Knife, long gun, pistol and other, 24,084 pictures."},
]


def _minefile(cfg):
    return Path(cfg.root) / ".allyolo" / "mydatasets.json"


def _user_mine(cfg):
    try:
        v = json.loads(_minefile(cfg).read_text())
        return [x for x in v if isinstance(x, dict) and x.get("id")]
    except (OSError, ValueError):
        return []


def mine_list(cfg):
    done = {d["folder"].rsplit("/", 1)[-1]: d for d in list_downloads(cfg)}
    out = []
    for x in MINE_DEFAULTS + _user_mine(cfg):
        row = dict(x, user=x not in MINE_DEFAULTS)
        d = done.get(folder_name(x["workspace"], x["project"], x["version"])) if x.get("version") else None
        row["ready"] = bool(d)
        if d:
            row.update(ref=d["ref"], folder=d["folder"], images=d.get("images"))
        out.append(row)
    return out


def mine_add(cfg, title, ref, task="auto", version=None):
    ws, proj, ver = parse_ref(ref)
    if version not in (None, ""):
        ver = int(version)
    if task not in ("auto", "detect", "segment", "classify"):
        raise RoboflowError("Choose detection, segmentation, classification or Auto.")
    mid = f"{ws}/{proj}/{ver or 'latest'}"
    cur = _user_mine(cfg)
    if any(x["id"] == mid for x in cur) or any(folder_name(d["workspace"], d["project"], d["version"]) == folder_name(ws, proj, ver or 0) for d in MINE_DEFAULTS):
        raise RoboflowError("That dataset is already in the list.")
    cur.append({"id": mid, "title": (title or "").strip() or proj, "workspace": ws, "project": proj, "version": ver, "task": task, "note": ""})
    f = _minefile(cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cur, indent=1))
    return mid


def mine_delete(cfg, mid):
    cur = _user_mine(cfg)
    new = [x for x in cur if x["id"] != mid]
    if len(new) == len(cur):
        raise RoboflowError("Only the datasets you added can be removed from the list.")
    _minefile(cfg).write_text(json.dumps(new, indent=1))
