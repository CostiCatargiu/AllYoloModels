"""Small helpers for the web API: GPU stats, folder browser, model / weights listing."""
import asyncio
import os
import shutil
import time
from pathlib import Path

from allyolo.config import needs_own_env
from allyolo.runs import list_runs
from allyolo import exporting as EXP

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".mpg", ".mpeg", ".wmv", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

_gpu_cache = {"t": 0.0, "v": None}


async def gpu_stats():
    """nvidia-smi, cached for one second. None when there is no NVIDIA GPU."""
    now = time.time()
    if now - _gpu_cache["t"] < 1.0:
        return _gpu_cache["v"]
    _gpu_cache["t"] = now
    if not shutil.which("nvidia-smi"):
        _gpu_cache["v"] = None
        return None
    try:
        p = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(p.communicate(), 3)
        gpus = []
        for line in out.decode().strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            num = lambda s: float(s) if s.replace(".", "", 1).isdigit() else None  # noqa: E731
            gpus.append({"index": int(f[0]), "name": f[1], "util": num(f[2]), "mem_used": num(f[3]), "mem_total": num(f[4]),
                         "temp": num(f[5]), "power": num(f[6])})
        _gpu_cache["v"] = gpus
    except Exception:  # noqa
        _gpu_cache["v"] = None
    return _gpu_cache["v"]


# ------------------------------------------------------------------------------------------ folder browser
def roots(cfg):
    web = cfg.data.get("web") or {}
    rs = web.get("roots") or []
    rs = [Path(os.path.expanduser(str(r))).resolve() for r in rs]
    if not rs:
        rs = [Path.home().resolve()]
        if cfg.root.resolve() not in rs and not str(cfg.root.resolve()).startswith(str(rs[0])):
            rs.append(cfg.root.resolve())
    return [r for r in rs if r.is_dir()]


def inside(path, rs):
    p = path.resolve()
    return any(p == r or r in p.parents for r in rs)


def browse(cfg, path=None, files=None):
    """`files`: extra file extensions to list (".csv,.jsonl"), shown as type 'file'."""
    extra = {x.strip().lower() if x.strip().startswith(".") else "." + x.strip().lower() for x in str(files or "").split(",") if x.strip()}
    rs = roots(cfg)
    if not rs:
        raise ValueError("no browsable folders configured (web.roots in allyolo.yaml)")
    p = Path(os.path.expanduser(path)).resolve() if path else rs[0]
    if not inside(p, rs):
        raise PermissionError(f"outside the allowed folders: {', '.join(str(r) for r in rs)}")
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise FileNotFoundError(str(p))
    entries = []
    try:
        for e in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    entries.append({"name": e.name, "type": "dir"})
                elif e.suffix.lower() in extra:
                    entries.append({"name": e.name, "type": "file", "size": e.stat().st_size})
                elif e.suffix.lower() in VIDEO_EXT:
                    entries.append({"name": e.name, "type": "video", "size": e.stat().st_size})
                elif e.suffix.lower() in IMAGE_EXT:
                    entries.append({"name": e.name, "type": "image", "size": e.stat().st_size})
            except OSError:
                continue
    except PermissionError:
        pass
    parent = p.parent if inside(p.parent, rs) and p not in rs else None
    # forward slashes on Windows too (C:/Users/...): Python takes them, and the page splits paths on "/"
    return {"path": p.as_posix(), "parent": parent.as_posix() if parent else None, "roots": [r.as_posix() for r in rs], "entries": entries}


# ------------------------------------------------------------------------------------------ models / weights
_STATS = None


def _gpu_build_mismatch(env):
    """Environments AllYolo set up with their own packages (YOLO-NAS): is their PyTorch built for a CUDA newer than the
    NVIDIA driver runs? Checked once every 10 minutes."""
    from allyolo import envs as ENVS
    if not ENVS.driver_cuda():
        return False
    from allyolo.web.installer import probe_cached
    return bool(ENVS.cuda_mismatch(probe_cached(env, ttl=600)))


def model_stats():
    """Published accuracy and size per model (model_stats.yaml), read once."""
    global _STATS
    if _STATS is None:
        import yaml
        from allyolo.config import PKG_DIR
        try:
            _STATS = yaml.safe_load((PKG_DIR / "model_stats.yaml").read_text()) or {}
        except (OSError, ValueError):
            _STATS = {}
    return _STATS


def models(cfg, cat):
    """Catalog for the model picker, with a cheap readiness check (no subprocess)."""
    out = []
    for fam, f in cat.families.items():
        planned = f.get("status") == "planned"
        env = None
        ready, hint = not planned, None
        if not planned:
            env = cfg.env(f["env"])
            if not (Path(env["python"]).exists() or shutil.which(env["python"])):
                ready, hint = False, f"allyolo setup {f['env']} --yes"
            elif env.get("overlay") and not env.get("overlay_ok"):
                ready, hint = False, f"allyolo setup {f['env']} --yes"
            elif needs_own_env(f) and env["source"].startswith("current python"):
                ready, hint = False, f"allyolo setup {f['env']} --yes"
            elif f.get("env_pip") and _gpu_build_mismatch(env):
                ready, hint = False, f"PyTorch in '{f['env']}' cannot use the GPU: install the family again to swap it"
            elif f.get("backend") == "repo":
                from allyolo.backends.repo_backend import RepoBackend
                spec = cat.get(cat.names(fam)[0])
                if spec and not RepoBackend(cfg).repo_dir(spec, env).is_dir():
                    ready, hint = False, f"allyolo setup {f['env']} --yes"
                elif env["source"].startswith("current python"):
                    ready, hint = False, f"allyolo setup {f['env']} --yes"
        stats = model_stats()
        out.append({"family": fam, "title": f.get("title", fam), "year": f.get("year"), "released": f.get("released"), "note": f.get("note"), "backend": f.get("backend"),
                    "group": f.get("group") or "Other", "line": f.get("line") or fam, "imgsz": f.get("imgsz"), "notes": f.get("notes"),
                    "stats": {m: stats[m] for m in cat.names(fam) if m in stats},
                    "env": f.get("env"), "models": cat.names(fam), "ready": ready, "planned": planned, "hint": hint, "task": f.get("task") or "detect",
                    "installable": not planned and not ready, "exportable": EXP.exportable(f) if not planned else False,
                    "export_note": None if planned else EXP.why_not(f)})
    return out


def weights(cfg):
    items = []
    for r in reversed(list_runs(cfg, "train")):
        w = r.best_weights
        if w:
            m = r.read()
            items.append({"label": m.get("label") or r.path.name, "run": r.path.name, "path": str(w), "model": m.get("model"),
                          "kind": "trained"})
    wd = cfg.weights_dir
    if wd.is_dir():
        for f in sorted(wd.rglob("*.pt")):
            items.append({"label": f"{f.parent.name}/{f.name}", "path": str(f), "model": None, "kind": "pretrained"})
    items += EXP.list_exports(cfg)
    from allyolo import ours as OURS
    items += OURS.weights_items(cfg)
    return items


def download(url, dst, progress, stop=lambda: False):
    """Blocking download with progress(done_bytes, total_bytes_or_0). Writes dst.part first, so a half file is never used."""
    import urllib.request
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "allyolo"})
    done = 0
    try:
        with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            progress(0, total)
            while True:
                if stop():
                    raise RuntimeError("cancelled")
                b = r.read(1 << 18)
                if not b:
                    break
                f.write(b)
                done += len(b)
                progress(done, total)
    except BaseException:
        tmp.unlink(missing_ok=True)            # never leave a half file behind
        raise
    tmp.replace(dst)
    return dst
