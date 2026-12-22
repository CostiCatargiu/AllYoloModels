"""Install models from the web app: clone the authors' code, create the environment, install PyTorch,
download the weights. Every step is reported to the browser, which polls /api/installs/<id>."""
import asyncio
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import json
import tempfile

from allyolo.config import needs_own_env
from allyolo import envs as ENVS
from allyolo import exporting as EXP
from allyolo.backends.repo_backend import RepoBackend
from allyolo.web import system
from allyolo.web.sessions import ANSI, CURL, TQDM, human
EPOCH = re.compile(r"^\s*(\d+)/(\d+)\s+\S")

GIT = re.compile(r"(Receiving objects|Resolving deltas):\s+(\d+)%")
PIP_DL = re.compile(r"^\s*Downloading\s+(\S+).*?\(([\d.]+\s?[kKMG]?B)\)")
PIP_NOW = re.compile(r"^(Collecting|Installing collected packages|Successfully installed|Building wheel|Preparing metadata)\b")
WEIGHT_EXT = {".pt", ".pth", ".onnx", ".torchscript", ".engine"}
PY_VERSION = "import sys; print('%d.%d' % sys.version_info[:2])"

_probe_cache = {}


def probe_cached(env, ttl=90):
    key = env["python"]
    hit = _probe_cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    r = ENVS.probe(env)
    _probe_cache[key] = (time.time(), r)
    return r


def forget(env):
    _probe_cache.pop(env["python"], None)


# ------------------------------------------------------------------------------------------ what is installed
def env_state(cfg, f):
    """Where a family runs, and whether that place exists. 'own' = an environment made for it (envs/<name> or allyolo.yaml)."""
    env = cfg.env(f["env"])
    exists = Path(env["python"]).exists() or bool(shutil.which(env["python"]))
    own = not env["source"].startswith("current python")
    configured = (cfg.data.get("envs") or {}).get(f["env"]) is not None
    return env, exists, own, configured


def weight_entries(cfg, cat, fam):
    """Every pretrained file of a family: where it would live, whether it is there, where it comes from."""
    f = cat.families[fam]
    out, seen = [], set()
    for name in cat.names(fam):
        spec = cat.get(name)
        if spec is None:
            continue
        if f.get("backend") == "darknet":        # weights + network description + class names, side by side
            for url in [spec.get("weights_url")] + list(spec.get("extra_urls") or []):
                dst = cfg.weights_dir / fam / Path(urlparse(url).path).name
                if (name, dst.name) in seen:
                    continue
                seen.add((name, dst.name))
                out.append({"model": name, "file": dst.name, "kind": "inference" if url == spec.get("weights_url") else "support",
                            "url": url, "path": str(dst), "exists": dst.is_file(), "size": dst.stat().st_size if dst.is_file() else None})
        elif f.get("backend") == "repo":
            for kind, key in (("inference", "weights_url"), ("training", "train_weights_url")):
                url = spec.get(key)
                if not url or url in seen:
                    continue
                seen.add(url)
                dst = cfg.weights_dir / fam / Path(urlparse(url).path).name
                out.append({"model": name, "file": dst.name, "kind": kind, "url": url, "path": str(dst), "exists": dst.is_file(),
                            "size": dst.stat().st_size if dst.is_file() else None})
        elif f.get("backend") == "torchvision":   # torchvision downloads its own weights on first use
            continue
        elif f.get("backend") == "transformers":  # a Hugging Face Hub model, kept in weights/huggingface/hub/
            from allyolo.backends import hf as HF
            rid = spec.get("hf")
            if not rid or rid in seen:
                continue
            seen.add(rid)
            ok = HF.cached(cfg, rid)
            out.append({"model": name, "file": rid, "kind": "inference", "url": f"https://huggingface.co/{rid}", "path": str(HF.cache_dir(cfg, rid)),
                        "exists": ok, "size": HF.size_of(cfg, rid) if ok else None, "hub": True})
        else:
            w = spec.get("weights")
            if not w or w in seen:
                continue
            seen.add(w)
            dst = cfg.weights_dir / "ultralytics" / w
            out.append({"model": name, "file": w, "kind": "inference", "url": spec.get("weights_url"), "path": str(dst), "exists": dst.is_file(),
                        "size": dst.stat().st_size if dst.is_file() else None})
    return out


def library(cfg, cat, probe=False):
    """Everything the Models page shows. Cheap unless probe=True (which imports torch in each environment, cached)."""
    out = []
    rb = RepoBackend(cfg)
    for fam, f in cat.families.items():
        item = {"family": fam, "title": f.get("title", fam), "year": f.get("year"), "released": f.get("released"), "backend": f.get("backend"), "env": f.get("env"),
                "planned": f.get("status") == "planned", "note": f.get("note"), "models": cat.names(fam)}
        if item["planned"]:
            out.append(item)
            continue
        env, exists, own, configured = env_state(cfg, f)
        repo = None
        if f.get("backend") == "repo":
            spec = cat.get(cat.names(fam)[0])
            rd = rb.repo_dir(spec, env)
            repo = {"path": str(rd), "ok": rd.is_dir(), "url": f["repo"]["url"], "ref": f["repo"].get("ref")}
        e = {"python": env["python"], "source": env["source"], "exists": exists, "own": own or not needs_own_env(f),
             "configured": configured, "probed": False}
        if probe and exists:
            p = probe_cached(env)
            e.update(probed=True, torch=p.get("torch"), cuda=p.get("cuda"), gpu=p.get("gpu"), ultralytics=p.get("ultralytics"),
                     version=p.get("python"), error=p.get("error") or p.get("torch_error"))
        w = weight_entries(cfg, cat, fam)
        env_ok = exists and e["own"] and (not e["probed"] or (e.get("torch") and (f.get("backend") in ("repo", "torchvision") or e.get("ultralytics"))))
        env_ok = env_ok and (not env.get("overlay") or env.get("overlay_ok"))
        if e.get("probed") and ENVS.cuda_mismatch(p if e.get("probed") else None):
            env_ok = False
            e["error"] = "PyTorch here is built for CUDA %s; the NVIDIA driver runs CUDA %s at most" % ENVS.cuda_mismatch(p)
        item.update(repo=repo, env=e, env_name=f.get("env"), weights=w, python_max=f.get("python_max"), notes=f.get("notes"),
                    installed=bool(env_ok and (repo is None or repo["ok"])), needs_install=not (env_ok and (repo is None or repo["ok"])))
        out.append(item)
    return out


# ------------------------------------------------------------------------------------------ planning
class PlanError(ValueError):
    pass


def _py_version(python):
    try:
        r = subprocess.run([python, "-c", PY_VERSION], capture_output=True, text=True, timeout=20)
        return tuple(int(x) for x in r.stdout.strip().split(".")[:2])
    except Exception:  # noqa
        return None


_ver_cache = {}


def py_version_cached(path):
    real = os.path.realpath(path)
    if real not in _ver_cache:
        _ver_cache[real] = _py_version(path)
    return _ver_cache[real]


def find_pythons(cfg, limit=None):
    """Pythons that could build an environment: on PATH, the ones this project downloaded, uv and pyenv ones.
    Newest first; with limit=(3, 10) only those that old or older."""
    import glob
    cands = []
    for minor in range(14, 6, -1):
        w = shutil.which(f"python3.{minor}")
        if w:
            cands.append((w, "this computer"))
    cands += [(x, "this computer") for x in sorted(glob.glob("/usr/bin/python3.*") + glob.glob("/usr/local/bin/python3.*")) if re.search(r"python3\.\d+$", x)]
    cands += [(x, "downloaded for this project") for x in glob.glob(str(cfg.root / "pythons" / "*" / "bin" / "python3.*")) if re.search(r"python3\.\d+$", x)]
    home = os.path.expanduser("~")
    cands += [(x, "uv") for x in glob.glob(home + "/.local/share/uv/python/*/bin/python3.*") if re.search(r"python3\.\d+$", x)]
    cands += [(x, "pyenv") for x in glob.glob(home + "/.pyenv/versions/*/bin/python3.*") if re.search(r"python3\.\d+$", x)]
    if os.name == "nt":                          # Windows: the py launcher's list, python.org installs, uv and this project
        try:
            out = subprocess.run(["py", "-0p"], capture_output=True, text=True, timeout=10).stdout
            cands += [(m, "this computer") for m in re.findall(r"([A-Za-z]:\\[^\r\n]*?python\.exe)", out)]
        except (OSError, subprocess.SubprocessError):
            pass
        local = os.environ.get("LOCALAPPDATA", home + "\\AppData\\Local")
        cands += [(x, "this computer") for x in glob.glob(local + "\\Programs\\Python\\Python3*\\python.exe")]
        cands += [(x, "downloaded for this project") for x in glob.glob(str(cfg.root / "pythons" / "*" / "python.exe"))]
        cands += [(x, "uv") for x in glob.glob(os.environ.get("APPDATA", "") + "\\uv\\python\\*\\python.exe")]
    seen, out = set(), []
    for path, src in cands:
        real = os.path.realpath(path)
        if real in seen or not os.access(path, os.X_OK):
            continue
        seen.add(real)
        v = py_version_cached(path)
        if v and (limit is None or v <= limit):
            out.append({"path": path, "version": f"{v[0]}.{v[1]}", "source": src, "_v": v})
    out.sort(key=lambda x: x["_v"], reverse=True)
    for x in out:
        x.pop("_v")
    return out


def choose_python(cfg, f, requested):
    """-> (interpreter or None, note, download_version or None).
    requested: '' = automatic, 'download' = fetch one, otherwise a path. A family with python_max gets an old enough Python:
    one that is already here, or one downloaded into the project when none is."""
    mx = f.get("python_max")
    limit = tuple(int(x) for x in str(mx).split(".")) if mx else None
    if requested == "download":
        if not mx:
            raise PlanError("This family does not need an older Python.")
        return None, f"Python {mx} is downloaded into this project (pythons/). Nothing else on this computer changes.", mx
    if requested:
        v = py_version_cached(requested)
        if v is None:
            raise PlanError(f"{requested} is not a working Python.")
        if limit and v > limit:
            raise PlanError(f"{requested} is Python {v[0]}.{v[1]}, but {f['title']} needs Python {mx} or older.")
        return requested, None, None
    if not limit or (py_version_cached(sys.executable) or (99, 0)) <= limit:
        return sys.executable, None, None
    found = find_pythons(cfg, limit)
    if found:
        return found[0]["path"], f"Using Python {found[0]['version']} from {found[0]['path']}, because {f['title']} needs Python {mx} or older.", None
    return None, f"{f['title']} needs Python {mx} or older and none is installed, so Python {mx} is downloaded into this project (about 30 MB).", mx


def plan(cfg, cat, req):
    """-> (steps, warnings). A step is {key, title, detail, kind, cmds | files, skip}."""
    kind = req.get("kind", "family")
    if kind == "export":
        return plan_export(cfg, cat, req)
    if kind == "bench":
        return plan_bench(cfg, cat, req)
    if kind == "propose":
        return plan_propose(cfg, cat, req)
    fam = req.get("family")
    if fam not in cat.families or cat.families[fam].get("status") == "planned":
        raise PlanError(f"unknown or unavailable model family: {fam}")
    f = cat.families[fam]
    warnings, steps = [], []

    if kind == "url":
        url = str(req.get("url") or "").strip()
        u = urlparse(url)
        name = Path(u.path).name
        if u.scheme not in ("http", "https") or not u.netloc or Path(name).suffix.lower() not in WEIGHT_EXT:
            raise PlanError("Give a link that starts with https:// and ends with a weights file name (.pt, .pth, .onnx).")
        dst = cfg.weights_dir / (fam if f.get("backend") in ("repo", "darknet") else "ultralytics") / name
        steps.append({"key": "weights", "title": "Download the weights", "detail": name, "kind": "weights",
                      "files": [{"url": url, "dst": str(dst), "name": name}], "skip": False})
        return steps, warnings

    env, exists, own, configured = env_state(cfg, f)
    rb = RepoBackend(cfg)
    spec0 = cat.get(cat.names(fam)[0])
    repo_ok = True
    if f.get("backend") == "repo":
        repo_ok = rb.repo_dir(spec0, env).is_dir()
    need_env = not (exists and (own or not needs_own_env(f)))
    probed = None
    if exists and not need_env:
        probed = probe_cached(env, ttl=5)
        broken = probed.get("torch") is None or (f.get("backend") != "repo" and not probed.get("ultralytics"))
    else:
        broken = True
    if configured and not exists:
        raise PlanError(f"allyolo.yaml points {f['env']} to {env['python']}, which does not exist. Fix the path there, or remove that entry and install again.")
    if configured and exists and broken and f.get("backend") == "repo" and probed is not None and probed.get("torch") is None:
        warnings.append(f"{f['env']} is set to {env['python']} in allyolo.yaml, and PyTorch is missing there. Packages will be installed into that environment.")

    if env.get("overlay") and exists:                # the base environment works: only the package next to it is missing
        if not env.get("overlay_ok"):
            st = ENVS.overlay_step(env)
            steps.append(dict(st, kind="cmd", skip=False))
            steps.append({"key": "check", "title": "Check that it works", "detail": "Imports PyTorch and looks for the GPU", "kind": "check", "skip": False})
    elif probed is not None and not broken and ENVS.cuda_mismatch(probed) and ENVS.torch_index_for_driver():
        built, drv = ENVS.cuda_mismatch(probed)
        idx = ENVS.torch_index_for_driver()
        steps.append({"key": "torch", "title": "Install a PyTorch your NVIDIA driver can run", "kind": "cmd", "skip": False,
                      "detail": f"The PyTorch here is built for CUDA {built}; the driver runs CUDA {drv} at most. It is swapped for the "
                                f"{idx.rsplit('/', 1)[-1]} build, the other packages stay. About 2 GB.",
                      "cmds": ENVS.torch_repair_steps(env["python"], idx)})
        steps.append({"key": "check", "title": "Check that it works", "detail": "Imports PyTorch and looks for the GPU", "kind": "check", "skip": False})
    elif not repo_ok or need_env or broken:
        if not shutil.which("git") and not repo_ok:
            raise PlanError("git is not installed on this computer, and it is needed to download the code.")
        need_py = not (exists and not need_env)
        py, note, download = choose_python(cfg, f, req.get("python")) if need_py else (None, None, None)
        if note:
            warnings.append(note)
        if download:
            steps.append({"key": "python", "title": f"Download Python {download}", "kind": "pyinstall", "version": download, "skip": False,
                          "detail": "A standalone Python, about 30 MB, kept in this project's pythons/ folder. Needs no administrator rights."})
        try:
            raw = ENVS.build_steps(cfg, cat, f["env"], python=py or "@python@", torch_index=req.get("torch_index"), family=fam)
        except SystemExit as e:
            raise PlanError(str(e))
        if not need_env and not broken:            # the environment works: only this family's code is missing (YOLOv7 u7)
            raw = [st for st in raw if st["key"] == "repo"]
        titles = {"repo": ("Download the code", f.get("repo", {}).get("url", "")), "venv": ("Create the environment", "A private Python environment for " + f["title"]),
                  "pip": ("Update pip", ""), "torch": ("Install PyTorch", ""),
                  "deps": ("Install PyTorch and the requirements" if f.get("backend") == "repo" else
                           "Install " + " and ".join(x.split("=")[0].split("<")[0] for x in f["env_pip"] if not x.startswith("setuptools")) if f.get("env_pip") else "Install ultralytics",
                           "This is the long one: PyTorch alone is about 2 GB. It can take several minutes.")}
        grouped = {}
        for st in raw:
            k = {"venv": "env", "pip": "env"}.get(st["key"], st["key"])
            g = grouped.setdefault(k, {"key": k, "kind": "cmd", "cmds": [], "skip": False})
            g["cmds"] += st["cmds"]
        names = {"repo": "Download the " + f.get("title", fam) + " code", "env": "Create the environment", "torch": "Install PyTorch",
                 "deps": titles["deps"][0]}
        details = {"repo": titles["repo"][1], "env": "A private Python environment, so nothing else on this computer changes",
                   "torch": "", "deps": titles["deps"][1]}
        for k in ("repo", "env", "torch", "deps"):
            if k in grouped:
                grouped[k]["title"], grouped[k]["detail"] = names[k], details[k]
                steps.append(grouped[k])
        steps.append({"key": "check", "title": "Check that it works", "detail": "Imports PyTorch" + (" and " + ", ".join(f["check_imports"]) if f.get("check_imports") and f.get("backend") != "repo" else "") + ", and looks for the GPU", "kind": "check", "skip": False})
    wanted = req.get("models") or []
    entries = [w for w in weight_entries(cfg, cat, fam) if w["model"] in wanted and (w["kind"] in ("inference", "support") or req.get("training"))]
    if req.get("training"):
        entries += [w for w in weight_entries(cfg, cat, fam) if w["kind"] == "training" and w["model"] in wanted and w not in entries]
    todo, seen_paths = [], set()
    for w in entries:
        if not w["exists"] and w["path"] not in seen_paths:
            seen_paths.add(w["path"])
            todo.append(w)
    if f.get("backend") == "transformers":
        if todo:
            from allyolo.backends import hf as HF
            steps.append({"key": "weights", "title": "Download the weights from the Hugging Face Hub", "kind": "cmd", "skip": False,
                          "detail": ", ".join(w["file"] for w in todo), "cmds": [HF.download_cmd(env, cfg, [w["file"] for w in todo])]})
    elif f.get("backend") in ("repo", "darknet"):
        if todo:
            steps.append({"key": "weights", "title": "Download the weights", "detail": ", ".join(w["file"] for w in todo), "kind": "weights",
                          "files": [{"url": w["url"], "dst": w["path"], "name": w["file"]} for w in todo], "skip": False})
    elif todo:
        direct = [w for w in todo if w.get("url")]          # a known download link: fetched directly, whatever the Ultralytics version
        rest = [w for w in todo if not w.get("url")]
        if direct:
            steps.append({"key": "weights", "title": "Download the weights", "detail": ", ".join(w["file"] for w in direct), "kind": "weights",
                          "files": [{"url": w["url"], "dst": w["path"], "name": w["file"]} for w in direct], "skip": False})
        if rest:
            steps.append({"key": "weights-ul" if direct else "weights", "title": "Download the weights", "detail": ", ".join(w["file"] for w in rest), "kind": "ultra",
                          "files": [{"name": w["file"], "dst": w["path"]} for w in rest], "env": f["env"], "skip": False})
    if not steps:
        raise PlanError("Everything for this is already installed.")
    return steps, warnings


def plan_export(cfg, cat, req):
    try:
        ex = EXP.export_jobs(cfg, cat, req)
    except EXP.ExportError as e:
        raise PlanError(str(e))
    spec, env, job = ex["spec"], ex["env"], ex["job"]
    f = cat.families[spec["family"]]
    if not (Path(env["python"]).exists() or shutil.which(env["python"])):
        raise PlanError(f"The {spec['title']} environment does not exist yet. Install {spec['title']} from the Models page first.")
    p = probe_cached(env, ttl=30)
    if p.get("torch") is None:
        raise PlanError(f"PyTorch does not work in the {spec['title']} environment, so nothing can be converted there. Install it again from the Models page.")
    has_gpu = bool(p.get("gpu"))
    if job["device"] != "cpu" and not has_gpu:
        raise PlanError("PyTorch does not see a GPU in this environment. Choose CPU as the device (ONNX only).")
    steps, warnings = [], []
    try:
        tp = EXP.tools_plan(cfg, env, ex["formats"], spec["backend"], job["device"])
    except EXP.ExportError as e:
        raise PlanError(str(e))
    cmds = EXP.tools_commands(env, tp)
    if cmds:
        what = []
        if tp["uninstall"]:
            what.append("remove " + ", ".join(tp["uninstall"]))
        if tp["pip"]:
            what.append("install " + ", ".join(tp["pip"]))
        steps.append({"key": "tools", "title": "Install the conversion tools", "kind": "cmd", "cmds": cmds, "skip": False,
                      "detail": "; ".join(what) + (" (TensorRT is large, about 1 GB)" if any(x.startswith("tensorrt") for x in tp["pip"]) else "") + ". PyTorch is left as it is."})
    pe = EXP.pip_env(tp)
    names = " and ".join(EXP.FORMATS[x]["title"] for x in ex["formats"])
    workdir = str(cfg.weights_dir / "ultralytics") if spec["backend"] == "ultralytics" else str(ex["repo"])
    steps.append({"key": "export", "title": f"Convert to {names}", "kind": "export", "skip": False, "job": dict(job, workdir=workdir), "cwd": workdir, "env": env, "pip_env": pe,
                  "detail": "TensorRT builds an engine for this GPU: it can take a few minutes." if "engine" in ex["formats"] else "A few seconds to a minute."})
    if job["device"] != "cpu" and not job["half"]:
        warnings.append("Full precision (FP32): exact numbers, but slower than FP16.")
    return steps, warnings


def plan_bench(cfg, cat, req):
    try:
        b = EXP.bench_job(cfg, cat, req)
    except EXP.ExportError as e:
        raise PlanError(str(e))
    spec, env, job = b["spec"], b["env"], b["job"]
    if not (Path(env["python"]).exists() or shutil.which(env["python"])):
        raise PlanError(f"The {spec['title']} environment does not exist yet. Install {spec['title']} from the Models page first.")
    workdir = str(cfg.weights_dir / "ultralytics") if spec["backend"] != "repo" else str(b["repo"])
    Path(workdir).mkdir(parents=True, exist_ok=True)
    n = len(job["variants"])
    steps, pe = [], {}
    if job["device"] != "cpu" and any(v["fmt"] == "onnx" for v in job["variants"]):
        # ONNX Runtime built for another CUDA than PyTorch's runs on the CPU without saying so: make it the right one first
        try:
            tp = EXP.tools_plan(cfg, env, ["onnx"], spec["backend"], job["device"])
        except EXP.ExportError as e:
            raise PlanError(str(e))
        cmds = EXP.tools_commands(env, tp)
        pe = EXP.pip_env(tp)
        if cmds:
            what = (["remove " + ", ".join(tp["uninstall"])] if tp["uninstall"] else []) + (["install " + ", ".join(tp["pip"])] if tp["pip"] else [])
            steps.append({"key": "tools", "title": "Fix the ONNX Runtime install", "kind": "cmd", "cmds": cmds, "skip": False,
                          "detail": "; ".join(what) + ". PyTorch is left as it is."})
    steps.append({"key": "bench", "title": f"Run {n} format{'s' if n > 1 else ''} on the video", "kind": "bench", "skip": False, "job": job, "cwd": workdir, "env": env, "pip_env": pe,
                  "detail": f"{job['warmup']} warm-up frames, then {job['frames']} timed frames for each"})
    return steps, []


def plan_propose(cfg, cat, req):
    from allyolo import labeling as LB, proposals as PR
    try:
        proj = LB.Project(PR_ref(cfg, req))
        b = PR.propose_job(cfg, cat, proj, req)
    except LB.LabelError as e:
        raise PlanError(str(e))
    except EXP.ExportError as e:
        raise PlanError(str(e))
    spec, env = b["spec"], b["env"]
    if not (Path(env["python"]).exists() or shutil.which(env["python"])):
        shutil.rmtree(b["out"], ignore_errors=True)
        raise PlanError(f"The {spec['title']} environment does not exist yet. Install {spec['title']} from the Models page first.")
    workdir = str(b["repo"]) if spec["backend"] == "repo" else str(cfg.weights_dir / {"torchvision": "torchvision", "transformers": "huggingface"}.get(spec["backend"], "ultralytics"))
    Path(workdir).mkdir(parents=True, exist_ok=True)
    job = dict(b["job"])
    steps = [{"key": "propose", "title": f"Suggest boxes on {b['count']} picture{'s' if b['count'] != 1 else ''}", "kind": "propose", "skip": False, "job": job,
              "cwd": workdir, "env": env, "pip_env": {}, "proj": str(proj.ref), "sid": b["sid"], "out": str(b["out"]), "split": b["split"],
              "mtitle": b["title"], "adopt": bool(req.get("adopt")),
              "detail": "Nothing is added to your labels. You look at each suggestion and accept or reject it."}]
    return steps, []


def PR_ref(cfg, req):
    """The project path from a request; it has to be inside the folders the web app may browse."""
    from allyolo.web import system
    p = Path(os.path.expanduser(str(req.get("project") or ""))).resolve()
    if not system.inside(p, system.roots(cfg)):
        raise PlanError("That folder is outside the folders AllYolo may use.")
    return p


# ------------------------------------------------------------------------------------------ running
class Cancelled(Exception):
    pass


class Install:
    def __init__(self, iid, title, family, steps, warnings):
        self.id, self.title, self.family, self.warnings = iid, title, family, warnings
        self.steps = [{"key": s["key"], "title": s["title"], "detail": s.get("detail", ""), "state": "pending", "progress": None, "secs": None} for s in steps]
        self.plan = steps
        self.state = "running"                      # running | done | error | cancelled
        self.error = None
        self.log, self.log_n = [], 0
        self.proc = None
        self.stopping = False
        self.started = time.time()
        self.task = None
        self.python = None                          # an interpreter downloaded by this install
        self.kind = "install"                       # install | export | bench
        self.result = None                          # a speed test's table, filled in as it runs

    def step(self, key, state=None, detail=None, progress="keep", secs=None):
        for s in self.steps:
            if s["key"] == key:
                if state:
                    s["state"] = state
                if detail is not None:
                    s["detail"] = detail
                if progress != "keep":
                    s["progress"] = progress
                if secs is not None:
                    s["secs"] = secs

    def add_log(self, text):
        text = ANSI.sub("", text).rstrip()
        if text.strip():
            self.log.append((self.log_n, text))
            self.log_n += 1
            del self.log[:-4000]

    def info(self, since=0):
        return {"id": self.id, "title": self.title, "family": self.family, "kind": self.kind, "result": self.result,
                "state": self.state, "error": self.error, "warnings": self.warnings,
                "steps": self.steps, "log": [t for n, t in self.log if n >= since], "log_n": self.log_n, "seconds": round(time.time() - self.started, 1)}


class Installer:
    def __init__(self, cfg, cat):
        self.cfg, self.cat = cfg, cat
        self.items = {}

    def get(self, iid):
        return self.items.get(iid)

    def active(self, family=None):
        return [i for i in self.items.values() if i.state == "running" and (family is None or i.family == family)]

    def list(self):
        return [{"id": i.id, "title": i.title, "family": i.family, "state": i.state, "kind": i.kind, "result": i.result} for i in self.items.values()]

    def active_results(self, kind):
        """result dicts of the running jobs of one kind (dataset ids being downloaded, benchmark ids being measured)."""
        return [i.result or {} for i in self.items.values() if i.kind == kind and i.state == "running"]

    def train_tags(self):
        """Tags of the trainings that are still running (a train run without a live job has stopped)."""
        return {i.result["tag"] for i in self.items.values() if i.kind == "train" and i.state == "running" and i.result}

    async def create(self, req):
        kind = req.get("kind", "family")
        if kind == "dsexport":
            from allyolo.web import mydata as MD
            steps, warnings, title, result = await asyncio.to_thread(MD.plan_export, self.cfg, self.cat, req)
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, warnings)
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind == "webimages":
            from allyolo import webimages as W
            for i in self.items.values():
                if i.kind == kind and i.state == "running" and (i.result or {}).get("name") == req.get("name"):
                    raise PlanError("Pictures are already being downloaded into this dataset. Wait for it, or cancel it.")
            steps, warnings, title, result = await asyncio.to_thread(W.plan, self.cfg, req)
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, warnings)
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind in ("zs-install", "autolabel"):
            from allyolo import autolabel as AL
            for i in self.items.values():                    # one at a time: they would share the GPU (and the environment)
                if i.kind == kind and i.state == "running":
                    if kind == "zs-install":
                        return i
                    raise PlanError("Another auto-label run is still going. Wait for it, or cancel it.")
            try:
                if kind == "zs-install":
                    steps, title, result = await asyncio.to_thread(AL.plan_install, self.cfg), "Zero-shot models", None
                else:
                    steps, title, result = await asyncio.to_thread(AL.plan_run, self.cfg, req)
            except AL.AutoError as e:
                raise PlanError(str(e))
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, [])
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            for old in [k for k, v in self.items.items() if v.state != "running"][:-12]:
                self.items.pop(old, None)
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind == "luggage":
            from allyolo.web import luggage as LG
            steps, warnings, title, result = await asyncio.to_thread(LG.plan, self.cfg, self.cat, req)
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, warnings)
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            for old in [k for k, v in self.items.items() if v.state != "running"][:-12]:
                self.items.pop(old, None)
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind == "roboflow":
            from allyolo.web import benchdata as BD
            steps, warnings, title, result = await asyncio.to_thread(BD.plan_roboflow, self.cfg, self.cat, req)
            for i in self.items.values():
                if i.kind == "roboflow" and i.state == "running" and (i.result or {}).get("id") == result["id"]:
                    return i
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, warnings)
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind in ("openimages", "oid-import"):
            from allyolo.web import benchdata as BD
            steps, warnings, title, result = await asyncio.to_thread(BD.plan_openimages if kind == "openimages" else BD.plan_oid_import,
                                                                     self.cfg, self.cat, req)
            for i in self.items.values():
                if i.kind == kind and i.state == "running" and (i.result or {}).get("id") == result["id"]:
                    return i
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, warnings)
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            for old in [k for k, v in self.items.items() if v.state != "running"][:-12]:
                self.items.pop(old, None)
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind in ("dataset", "benchmark"):
            from allyolo.web import benchdata as BD
            if kind == "dataset":
                for i in self.items.values():
                    if i.kind == "dataset" and i.state == "running" and (i.result or {}).get("id") == req.get("id"):
                        return i
            steps, warnings, title, result = await asyncio.to_thread(BD.plan_dataset if kind == "dataset" else BD.plan_benchmark,
                                                                     self.cfg, self.cat, req)
            inst = Install(uuid.uuid4().hex[:10], title, None, steps, warnings)
            inst.kind, inst.result = kind, result
            self.items[inst.id] = inst
            for old in [k for k, v in self.items.items() if v.state != "running"][:-12]:
                self.items.pop(old, None)
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind == "train":
            from allyolo.web import training as TR
            steps, warnings, fam, tag = await asyncio.to_thread(TR.plan, self.cfg, self.cat, req)
            inst = Install(uuid.uuid4().hex[:10], steps[0]["title"], fam, steps, warnings)
            inst.kind, inst.result = "train", {"tag": tag, "model": req.get("model"), "data": req.get("data")}
            self.items[inst.id] = inst
            for old in [k for k, v in self.items.items() if v.state != "running"][:-8]:
                self.items.pop(old, None)
            inst.task = asyncio.create_task(self._run(inst))
            return inst
        if kind in ("export", "bench", "propose"):
            spec = self.cat.get(str(req.get("model") or ""))
            fam = spec["family"] if spec else None
        else:
            fam = req.get("family")
        busy = self.active(fam)
        if busy:
            return busy[0]
        steps, warnings = await asyncio.to_thread(plan, self.cfg, self.cat, req)
        title = self.cat.families[fam].get("title", fam)
        if kind == "url":
            title = f"{title} weights"
        elif kind == "export":
            title = f"Convert {req['model']}"
        elif kind == "bench":
            title = f"Speed test {req['model']}"
        elif kind == "propose":
            title = f"Suggest labels with {req['model']}"
        inst = Install(uuid.uuid4().hex[:10], title, fam, steps, warnings)
        inst.kind = {"export": "export", "bench": "bench", "propose": "propose"}.get(kind, "install")
        self.items[inst.id] = inst
        for old in [k for k, v in self.items.items() if v.state != "running"][:-8]:
            self.items.pop(old, None)
        inst.task = asyncio.create_task(self._run(inst))
        return inst

    async def cancel(self, iid):
        inst = self.items.get(iid)
        if inst and inst.state == "running":
            inst.stopping = True
            self._kill(inst)
        return inst

    async def stop_all(self):
        for i in self.active():
            i.stopping = True
            self._kill(i)

    @staticmethod
    def _kill(inst):
        p = inst.proc
        if p and p.returncode is None:
            try:
                if os.name == "nt":                   # no process groups: end the tree with taskkill
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=15)
                else:
                    os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
                with_suppress_kill(p)

    async def _run(self, inst):
        try:
            for st in inst.plan:
                if inst.stopping:
                    raise Cancelled()
                key = st["key"]
                t0 = time.time()
                inst.step(key, "active", progress=None)
                if st["kind"] == "cmd":
                    await self._cmds(inst, st)
                elif st["kind"] == "pyinstall":
                    await self._pyinstall(inst, st)
                elif st["kind"] == "check":
                    await self._check(inst, st)
                elif st["kind"] == "weights":
                    await self._weights(inst, st)
                elif st["kind"] == "ultra":
                    await self._ultra(inst, st)
                elif st["kind"] == "export":
                    await self._export(inst, st)
                elif st["kind"] == "bench":
                    await self._bench(inst, st)
                elif st["kind"] == "propose":
                    await self._propose(inst, st)
                elif st["kind"] == "autolabel":
                    await self._autolabel(inst, st)
                inst.step(key, "error" if st.get("failed") else "done", progress=1.0 if key == "weights" else None, secs=round(time.time() - t0, 1),
                          detail=(f"Finished {st['epochs']} epoch{'s' if st['epochs'] != 1 else ''}" if st.get("epochs") else st.get("detail", "")) if st["kind"] == "cmd" else None)
            inst.state = "done"
        except Cancelled:
            inst.state, inst.error = "cancelled", "Cancelled."
            for s in inst.steps:
                if s["state"] == "active":
                    s["state"] = "pending"
        except Exception as e:  # noqa
            inst.state, inst.error = "error", str(e)
            active = next((s for s in inst.steps if s["state"] == "active"), None)
            if active:
                active["state"], active["detail"] = "error", str(e).splitlines()[0][:240]
        finally:
            own = (self.cat.families.get(inst.family) or {}).get("env")
            for f in self.cat.families.values():
                if own and f.get("env") == own:
                    forget(self.cfg.env(own))
                    break

    async def _spawn(self, inst, cmd, cwd=None, on_line=None, env_extra=None):
        env = ENVS.lib_env(str(cmd[0]))
        env.update({"PYTHONUNBUFFERED": "1", "GIT_TERMINAL_PROMPT": "0", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_PROGRESS_BAR": "off"})
        env.update(env_extra or {})
        inst.add_log("$ " + " ".join(str(c) for c in cmd))
        try:
            proc = await asyncio.create_subprocess_exec(*[str(c) for c in cmd], cwd=cwd, env=env, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError as e:
            raise RuntimeError(f"cannot start {cmd[0]}: {e}")
        inst.proc = proc
        buf, tail = "", []
        while True:
            chunk = await proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk.decode("utf-8", "replace")
            parts = re.split(r"[\r\n]", buf)
            buf = parts.pop()
            for line in parts:
                inst.add_log(line)
                tail.append(ANSI.sub("", line).strip())
                if on_line:
                    on_line(line)
            if buf and (GIT.search(buf) or TQDM.search(buf)) and on_line:
                on_line(buf)
        if buf.strip():
            inst.add_log(buf)
            tail.append(buf.strip())
        rc = await proc.wait()
        inst.proc = None
        if inst.stopping:
            raise Cancelled()
        if rc != 0:
            last = [t for t in tail if t][-6:]
            raise RuntimeError(f"{' '.join(str(c) for c in cmd[:3])} stopped with exit code {rc}.\n" + "\n".join(last))
        return tail

    async def _cmds(self, inst, st):
        key = st["key"]
        total = len(st["cmds"])

        epochs = st.get("epochs")

        def on_line(line):
            text = ANSI.sub("", line).strip()
            if text.startswith("@@progress "):           # AllYolo's own jobs: "@@progress 0.42 what is happening"
                parts = text.split(" ", 2)
                try:
                    inst.step(key, detail=(parts[2] if len(parts) > 2 else "")[:140], progress=float(parts[1]))
                except ValueError:
                    pass
                return
            if epochs:                               # "  3/10  4.2G  1.234 ..." : the epoch a training is in
                m = EPOCH.match(text)
                if m and int(m.group(2)) in (epochs, epochs - 1):
                    k = int(m.group(1)) + (1 if int(m.group(2)) == epochs - 1 else 0)      # YOLOv5/v7/v9 count from 0
                    inst.step(key, detail=f"Epoch {k} of {epochs}", progress=min(1.0, max(0.0, (k - 1) / epochs)))
                return
            m = GIT.search(text)
            if m:
                inst.step(key, detail=f"{m.group(1)} {m.group(2)}%", progress=int(m.group(2)) / 100)
                return
            m = PIP_DL.match(text)
            if m:
                inst.step(key, detail=f"Downloading {m.group(1)} ({m.group(2)})", progress=None)
                return
            if PIP_NOW.match(text):
                inst.step(key, detail=text[:100], progress=None)

        for i, (cmd, cwd) in enumerate(st["cmds"], 1):
            if total > 1:
                inst.step(key, detail=f"Part {i} of {total}")
            cmd = [inst.python if c == "@python@" and inst.python else c for c in cmd]
            await self._spawn(inst, cmd, cwd, on_line, st.get("env_extra"))

    async def _pyinstall(self, inst, st):
        """A standalone Python from the uv project, installed under <project>/pythons without administrator rights."""
        ver = st["version"]
        root = self.cfg.root
        tools = root / "tools" / "uv"
        # pip --target puts the program in bin/ (on Windows bin\\uv.exe or Scripts\\uv.exe, by pip version)
        found = lambda: next((str(c) for c in (tools / "bin" / "uv", tools / "bin" / "uv.exe", tools / "Scripts" / "uv.exe") if c.is_file()), None)  # noqa: E731
        uv = shutil.which("uv") or found()
        if not uv:
            inst.step("python", detail="Getting the downloader (uv)")
            await self._spawn(inst, [sys.executable, "-m", "pip", "install", "--target", str(tools), "uv"])
            uv = found()
            if not uv:
                raise RuntimeError("uv was installed but its program was not found in " + str(tools))
        env = {"UV_PYTHON_INSTALL_DIR": str(root / "pythons"), "UV_PYTHON_INSTALL_BIN": "0", "UV_PYTHON_PREFERENCE": "managed"}

        def on_line(line):
            t = ANSI.sub("", line).strip()
            if t:
                inst.step("python", detail=t[:110])

        inst.step("python", detail=f"Downloading Python {ver}")
        await self._spawn(inst, [uv, "python", "install", ver], on_line=on_line, env_extra=env)
        tail = await self._spawn(inst, [uv, "python", "find", ver], env_extra=env)
        path = next((t for t in reversed(tail) if t.startswith("/") and Path(t).exists()), None)
        if not path:
            raise RuntimeError(f"Python {ver} was downloaded, but its location could not be found.")
        v = await asyncio.to_thread(_py_version, path)
        if not v:
            raise RuntimeError(f"{path} does not run.")
        inst.python = path
        inst.step("python", detail=f"Python {v[0]}.{v[1]} ready in {Path(path).parent.parent.name}")

    async def _check(self, inst, st):
        fam = self.cat.families[inst.family]
        env = self.cfg.env(fam["env"])
        forget(env)
        p = await asyncio.to_thread(ENVS.probe, env)
        _probe_cache[env["python"]] = (time.time(), p)
        inst.add_log(f"probe: {p}")
        if p.get("error"):
            raise RuntimeError(f"The environment does not start: {p['error']}")
        if p.get("torch") is None:
            raise RuntimeError("The packages are installed, but PyTorch cannot be imported in this environment.\n"
                               + (p.get("torch_error") or "No error text was printed.") + "\n" + self._hint(p.get("torch_error") or ""))
        mm = ENVS.cuda_mismatch(p)
        if mm:
            raise RuntimeError(f"PyTorch {p['torch']} is built for CUDA {mm[0]}, and the NVIDIA driver runs CUDA {mm[1]} at most, so the "
                               "GPU cannot be used. Install the family again: AllYolo then swaps PyTorch for a build the driver runs "
                               "(or update the NVIDIA driver).")
        if fam.get("backend") != "repo" and not p.get("ultralytics"):
            raise RuntimeError("ultralytics cannot be imported in this environment.")
        if fam.get("check_imports"):
            await self._check_imports(inst, fam, env)
        gpu = p.get("gpu") or ("CUDA" if p.get("cuda") else "CPU only")
        inst.step(st["key"], detail=f"PyTorch {p['torch']}, {gpu}")

    async def _check_imports(self, inst, fam, env):
        """Import the authors' own modules the way the live worker does, so a package missing from their requirements
        file shows up here, with its name, rather than when the first video starts."""
        repo = RepoBackend(self.cfg).repo_dir(self.cat.get(self.cat.names(inst.family)[0]), env) if fam.get("backend") == "repo" else Path("/")
        code = "import sys; sys.path[:0] = %r\n" % ([str(repo)] + list(env.get("pythonpath") or [])) + "\n".join("import " + m for m in fam["check_imports"])
        def run():
            return subprocess.run([env["python"], "-I", "-c", code], cwd=str(repo), capture_output=True, text=True, timeout=180,
                                  env=ENVS.lib_env(env["python"]))
        r = await asyncio.to_thread(run)
        if r.returncode:
            err = " | ".join((r.stderr or "").strip().splitlines()[-2:])[:400]
            inst.add_log("import check: " + err)
            m = re.search(r"No module named '([\w.]+)'", err)
            raise RuntimeError(f"The {fam['title']} code cannot be imported in this environment.\n{err}\n"
                               + (f"Fix: {env['python']} -m pip install {m.group(1).split('.')[0]}" if m else ""))
        inst.add_log("import check: ok")

    def _job_file(self, inst, job):
        d = self.cfg.root / ".allyolo"
        d.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f"job-{inst.id}-", suffix=".json", dir=str(d))
        with os.fdopen(fd, "w") as fh:
            json.dump(job, fh)
        return name

    async def _export(self, inst, st):
        env, job = st["env"], st["job"]
        n = len(job["formats"])
        done = [0]
        inst.result = {"files": []}

        def on_line(line):
            text = ANSI.sub("", line).strip()
            if not text.startswith("@@"):
                return
            kind, _, payload = text[2:].partition(" ")
            try:
                d = json.loads(payload)
            except ValueError:
                return
            if kind == "start":
                inst.step("export", detail=f"Converting to {EXP.FORMATS[d['format']]['title']} ({done[0] + 1} of {n})", progress=done[0] / n)
            elif kind == "exported":
                done[0] += 1
                inst.result["files"].append(d)
                inst.step("export", detail=f"{Path(d['path']).name}, {d['mb']} MB", progress=done[0] / n)
            elif kind == "error":
                inst.add_log("ERROR " + d.get("message", ""))
        jf = self._job_file(inst, job)
        try:
            extra = dict(st.get("pip_env") or {})
            if env.get("pythonpath"):
                extra["PYTHONPATH"] = os.pathsep.join(env["pythonpath"])
            Path(st["cwd"]).mkdir(parents=True, exist_ok=True)
            try:
                await self._spawn(inst, [env["python"], str(EXP.EXPORT_RUNNER), jf], cwd=st["cwd"], on_line=on_line, env_extra=extra)
            except RuntimeError as e:
                hint = EXP.explain("\n".join(t for _, t in inst.log))
                raise RuntimeError(f"{self._last_error(inst)}\n{hint}" if hint else self._last_error(inst)) from e
        finally:
            Path(jf).unlink(missing_ok=True)
        if done[0] < n:
            raise RuntimeError("The converter finished without writing every file. Look at the log.")
        inst.step("export", detail=", ".join(Path(x["path"]).name for x in inst.result["files"]), progress=1.0)

    @staticmethod
    def _last_error(inst):
        """The reason a converter stopped: its own '@@error' message, else the last line that names an error."""
        lines = [t for _, t in inst.log]
        for t in reversed(lines):
            if t.startswith("@@error"):
                try:
                    return json.loads(t[len("@@error"):]).get("message", t)
                except ValueError:
                    break
        for t in reversed(lines):
            if "Error" in t or "ERROR" in t or "[E]" in t:
                return t[:400]
        return "The converter stopped. Look at the log."

    async def _bench(self, inst, st):
        env, job = st["env"], st["job"]
        n = len(job["variants"])
        state = {"i": 0, "label": ""}
        inst.result = {"model": job["model"], "source": job["source"], "frames": job["frames"], "rows": [], "device": ""}

        def on_line(line):
            text = ANSI.sub("", line).strip()
            if not text.startswith("@@"):
                return
            kind, _, payload = text[2:].partition(" ")
            try:
                d = json.loads(payload)
            except ValueError:
                return
            if kind == "variant_start":
                state.update(i=d["index"], label=d["label"])
                inst.step("bench", detail=f"{d['label']} ({d['index'] + 1} of {n}): loading", progress=d["index"] / n)
            elif kind == "progress":
                frac = (state["i"] + d["frame"] / max(1, d["frames"])) / n
                inst.step("bench", detail=f"{state['label']} ({state['i'] + 1} of {n}): frame {d['frame']} of {d['frames']}" + (" (warm-up)" if d.get("warmup") else ""), progress=frac)
            elif kind == "variant":
                inst.result["rows"].append(d["row"])
            elif kind == "result":
                inst.result.update(device=d.get("device") or "", rows=d["rows"])
        jf = self._job_file(inst, job)
        try:
            extra = dict(st.get("pip_env") or {})
            if env.get("pythonpath"):
                extra["PYTHONPATH"] = os.pathsep.join(env["pythonpath"])
            await self._spawn(inst, [env["python"], str(EXP.BENCH_RUNNER), jf], cwd=st["cwd"], on_line=on_line, env_extra=extra)
        finally:
            Path(jf).unlink(missing_ok=True)
        if not inst.result["rows"]:
            raise RuntimeError("The speed test finished without a result. Look at the log.")
        inst.step("bench", detail=f"{len(inst.result['rows'])} formats measured", progress=1.0)

    async def _propose(self, inst, st):
        from allyolo import labeling as LB, proposals as PR
        env, job = st["env"], st["job"]
        inst.result = {"set": None}

        def on_line(line):
            text = ANSI.sub("", line).strip()
            if not text.startswith("@@"):
                return
            kind, _, payload = text[2:].partition(" ")
            try:
                d = json.loads(payload)
            except ValueError:
                return
            if kind == "start":
                inst.step("propose", detail=f"Loading {job['model']}…", progress=0.0)
            elif kind == "loaded":
                inst.step("propose", detail=f"Running on {d.get('device') or 'the CPU'}", progress=0.0)
            elif kind == "progress":
                inst.step("propose", detail=f"Picture {d['done']} of {d['of']}, {d['boxes']} suggestions so far", progress=d["done"] / max(1, d["of"]))
        jf = self._job_file(inst, job)
        ok = False
        try:
            extra = {}
            if env.get("pythonpath"):
                extra["PYTHONPATH"] = os.pathsep.join(env["pythonpath"])
            try:
                await self._spawn(inst, [env["python"], str(PR.RUNNER), jf], cwd=st["cwd"], on_line=on_line, env_extra=extra)
            except RuntimeError as e:
                raise RuntimeError(self._last_error(inst)) from e
            proj = LB.Project(st["proj"])
            try:
                meta = await asyncio.to_thread(PR.finish, proj, st["sid"], st["adopt"], st["mtitle"], st["split"], job)
            except LB.LabelError as e:
                raise RuntimeError(str(e)) from e
            ok = True
            inst.result = {"set": meta["id"], "images": meta["images"], "boxes": meta["boxes"], "note": meta.get("note", ""), "classes": proj.names}
            if meta.get("note"):
                inst.warnings.append(meta["note"])
        finally:
            Path(jf).unlink(missing_ok=True)
            if not ok:
                shutil.rmtree(st["out"], ignore_errors=True)
        inst.step("propose", detail=f"{meta['boxes']} suggestions on {meta['images']} pictures", progress=1.0)

    async def _autolabel(self, inst, st):
        from allyolo import autolabel as AL
        env, job, key = st["env"], st["job"], st["key"]
        st["dir"] = await asyncio.to_thread(AL.begin, self.cfg, st)

        def on_line(line):
            text = ANSI.sub("", line).strip()
            if not text.startswith("@@"):
                return
            kind, _, payload = text[2:].partition(" ")
            try:
                d = json.loads(payload)
            except ValueError:
                return
            if kind == "start":
                inst.step(key, detail=f"Loading {st['model']}…", progress=None)
            elif kind == "fetch":
                inst.step(key, detail=f"Downloading {d['name']} (once)" + (f": {human(d['done'])} of {human(d['total'])}" if d.get("total") else ""),
                          progress=min(1.0, d["done"] / d["total"]) if d.get("total") else None)
            elif kind == "loaded":
                inst.step(key, detail=f"Running on {d.get('device')}", progress=0.0)
            elif kind == "progress":
                inst.step(key, detail=f"Picture {d['done']:,} of {d['of']:,}", progress=d["done"] / max(1, d["of"]))
        jf = self._job_file(inst, job)
        ok, why = False, None
        try:
            extra = {"HF_HUB_DISABLE_TELEMETRY": "1"}
            if env.get("pythonpath"):
                extra["PYTHONPATH"] = os.pathsep.join(env["pythonpath"])
            try:
                await self._spawn(inst, [env["python"], str(AL.RUNNER), jf], cwd=st["dir"], on_line=on_line, env_extra=extra)
                ok = True
            except RuntimeError as e:
                why = self._last_error(inst)
                if not st.get("group") or inst.stopping:
                    raise RuntimeError(why) from e
                st["failed"] = why                            # a comparison goes on with the next model
        finally:
            Path(jf).unlink(missing_ok=True)
            meta = AL.finish(st["dir"], ok, why, keep=bool(st.get("group")))
            if st.get("last"):
                AL.forget_list(st)
            if not st.get("group"):
                inst.result = {"run": meta["id"]} if meta else None
        if st.get("failed"):
            inst.step(key, detail=f"Failed: {str(st['failed']).splitlines()[0][:200]}", progress=None)
        else:
            inst.step(key, detail=f"{meta['done']:,} pictures", progress=1.0)

    @staticmethod
    def _hint(err):
        e = err.lower()
        if "undefined symbol" in e or "nvjitlink" in e or "libcu" in e or "libnvrtc" in e:
            h = "This usually means another CUDA installation is found before the one PyTorch brought. Check LD_LIBRARY_PATH (echo $LD_LIBRARY_PATH) and remove the CUDA folders from it before starting allyolo serve."
        elif "numpy" in e:
            h = "PyTorch and NumPy do not match."
        elif "no module named" in e:
            h = "A package is missing from the environment."
        else:
            return ""
        return h

    async def _weights(self, inst, st):
        files = st["files"]
        n = len(files)
        for i, fl in enumerate(files):
            url, dst = fl["url"], Path(fl["dst"])
            label = f"{fl['name']} ({i + 1} of {n})" if n > 1 else fl["name"]
            inst.add_log(f"downloading {url}")
            inst.step("weights", detail=label, progress=i / n)
            last = [0.0]

            def prog(done, total, i=i, label=label):
                now = time.time()
                if now - last[0] < 0.15 and done != total:
                    return
                last[0] = now
                frac = (done / total) if total else None
                inst.step("weights", detail=f"{label}: {human(done)} of {human(total)}" if total else f"{label}: {human(done)}",
                          progress=((i + frac) / n) if frac is not None else None)

            try:
                await asyncio.to_thread(system.download, url, dst, prog, lambda: inst.stopping)
            except Exception as e:  # noqa
                if inst.stopping:
                    raise Cancelled()
                raise RuntimeError(f"could not download {url}: {e}\nYou can download it by hand and put it in {dst.parent}.")
            inst.add_log(f"saved {dst} ({human(dst.stat().st_size)})")
        inst.step("weights", detail=", ".join(f["name"] for f in files), progress=1.0)

    async def _ultra(self, inst, st):
        """Ultralytics knows where its own weights live, so its own downloader fetches them, inside the right environment."""
        env = self.cfg.env(st["env"])
        dst_dir = Path(st["files"][0]["dst"]).parent
        dst_dir.mkdir(parents=True, exist_ok=True)
        code = ("import sys\nfrom ultralytics.utils.downloads import attempt_download_asset as a\n"
                "for n in sys.argv[1:]:\n    print('Downloading', n, flush=True)\n    a(n)\n    print('saved', n, flush=True)\n")
        names = [f["name"] for f in st["files"]]
        n = len(names)
        done = [0]

        def on_line(line):
            text = ANSI.sub("", line).strip()
            if text.startswith("saved "):
                done[0] += 1
                inst.step("weights", detail=f"{text[6:]} ({done[0]} of {n})", progress=done[0] / n)
                return
            m = TQDM.search(text)
            if m:
                inst.step("weights", detail=f"{names[min(done[0], n - 1)]}: {m.group(2)} of {m.group(3)}", progress=(done[0] + int(m.group(1)) / 100) / n)
            elif text.startswith("Downloading "):
                inst.step("weights", detail=text[:100])

        extra = {"PYTHONPATH": os.pathsep.join(env["pythonpath"])} if env.get("pythonpath") else None
        await self._spawn(inst, [env["python"], "-c", code, *names], cwd=str(dst_dir), on_line=on_line, env_extra=extra)
        missing = [f["name"] for f in st["files"] if not Path(f["dst"]).is_file()]
        if missing:
            raise RuntimeError(f"Ultralytics reported success, but {', '.join(missing)} is not in {dst_dir}.")


def with_suppress_kill(p):
    try:
        p.kill()
    except ProcessLookupError:
        pass
