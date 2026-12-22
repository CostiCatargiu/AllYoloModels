"""Converting models to ONNX / TensorRT engines and running speed tests on them.

Everything here only *describes* the work (job dictionaries, commands, file names); the work itself runs in the model's own
Python environment through runners/export_runner.py and runners/bench_runner.py. Shared by the CLI and the web app.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
EXPORT_RUNNER = PKG / "runners" / "export_runner.py"
BENCH_RUNNER = PKG / "runners" / "bench_runner.py"

FORMATS = {
    "onnx": {"ext": ".onnx", "title": "ONNX", "note": "Portable. Runs with ONNX Runtime on the GPU or the CPU."},
    "engine": {"ext": ".engine", "title": "TensorRT", "note": "Fastest on NVIDIA GPUs. Built for this GPU and this TensorRT version."},
}


class ExportError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- what can be converted
def exportable(spec):
    """Families that can be converted: everything in the Ultralytics API, and the repositories that ship an export script."""
    return spec.get("status") != "planned" and (spec.get("backend") == "ultralytics" or bool(spec.get("export_script")))


def why_not(spec):
    if spec.get("status") == "planned":
        return f"{spec.get('title')} is not available yet."
    if exportable(spec):
        return None
    if spec.get("backend") == "darknet":
        return f"{spec['title']} runs from its original Darknet files; there is no export for it."
    if spec.get("backend") == "torchvision":
        return f"{spec['title']} runs through torchvision in PyTorch; converting it to ONNX or TensorRT is not set up in AllYolo."
    if spec.get("backend") == "transformers":
        return f"{spec['title']} runs through Hugging Face transformers in PyTorch; converting it to ONNX or TensorRT is not set up in AllYolo."
    return f"{spec['title']} has no export script in its repository that AllYolo can run yet."


def label(meta):
    """'yolov8n · TensorRT FP16 · 640'"""
    f = FORMATS.get(meta.get("format"), {}).get("title", meta.get("format", "?"))
    return f"{meta.get('model', '?')} · {f} {'FP16' if meta.get('half') else 'FP32'} · {meta.get('imgsz')}"


# ---------------------------------------------------------------------------------------------- files
def exports_dir(cfg):
    return cfg.weights_dir / "exports"


def _tag(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-")[:60]


def dest_path(cfg, spec, fmt, half, imgsz, tag=""):
    """weights/exports/<model>[-<tag>]-<size>-<fp16|fp32>.<ext>"""
    name = "-".join(x for x in (spec["name"], _tag(tag), str(int(imgsz)), "fp16" if half else "fp32") if x)
    return exports_dir(cfg) / (name + FORMATS[fmt]["ext"])


def sidecar_path(p):
    return Path(str(p) + ".json")


def sidecar(path):
    """What an exported file is (model, format, precision, size), or None for any other file."""
    try:
        p = sidecar_path(path)
        return json.loads(p.read_text()) if p.is_file() else None
    except (OSError, ValueError):
        return None


def list_exports(cfg):
    out = []
    d = exports_dir(cfg)
    if not d.is_dir():
        return out
    for f in sorted(d.iterdir()):
        if f.suffix not in (".onnx", ".engine"):
            continue
        m = sidecar(f) or {}
        out.append({"label": label(m) if m else f.name, "path": str(f), "model": m.get("model"), "kind": "exported", "format": m.get("format") or f.suffix[1:],
                    "half": m.get("half"), "imgsz": m.get("imgsz"), "size": f.stat().st_size, "family": m.get("family"), "source": m.get("source")})
    return out


# ---------------------------------------------------------------------------------------------- planning an export
def _source_weights(cfg, spec, weights):
    """-> (path or name handed to the exporter, tag for the file name, note)."""
    if weights:
        p = Path(str(weights)).expanduser()
        if not p.is_file():
            raise ExportError(f"The weights file {p} does not exist.")
        if p.suffix != ".pt":
            raise ExportError("Only .pt files can be converted.")
        tag = p.parent.parent.name if p.parent.name == "weights" else p.stem
        return str(p.resolve()), tag, None
    if spec["backend"] == "ultralytics":
        return spec["weights"], "", None                 # Ultralytics fetches it into weights/ultralytics by itself
    url = spec.get("weights_url")
    p = cfg.weights_dir / spec["family"] / (Path(url).name if url else spec["weights"])
    if not p.is_file():
        raise ExportError(f"{spec['name']} is not downloaded yet ({p.name}). Install it from the Models page first.")
    return str(p), "", None


def export_jobs(cfg, cat, req):
    """-> dict(spec, env, repo, job, formats, dests). `req`: model, formats[], half, imgsz, device, weights."""
    spec = cat.get(str(req.get("model") or ""))
    if spec is None:
        raise ExportError(f"Unknown model '{req.get('model')}'.")
    why = why_not(spec)
    if why:
        raise ExportError(why)
    fmts = [f for f in (req.get("formats") or []) if f in FORMATS]
    if not fmts:
        raise ExportError("Choose ONNX, TensorRT or both.")
    imgsz = int(req.get("imgsz") or cfg.defaults.get("imgsz", 640))
    if imgsz < 32 or imgsz % 32:
        raise ExportError("The image size must be a multiple of 32.")
    device = str(req.get("device") if req.get("device") not in (None, "") else cfg.defaults.get("device", "0"))
    half = bool(req.get("half", True)) and device != "cpu"
    if "engine" in fmts and device == "cpu":
        raise ExportError("TensorRT needs an NVIDIA GPU. Choose a GPU as the device.")
    src, tag, _ = _source_weights(cfg, spec, req.get("weights"))
    env = cfg.env(spec["env"])
    repo = None
    if spec["backend"] == "repo":
        from allyolo.backends.repo_backend import RepoBackend
        repo = RepoBackend(cfg).repo_dir(spec, env)
        if not repo.is_dir():
            raise ExportError(f"The {spec['title']} code is not downloaded. Install it from the Models page first.")
    dests = {f: str(dest_path(cfg, spec, f, half, imgsz, tag)) for f in fmts}
    meta = {"model": spec["name"], "family": spec["family"], "backend": spec["backend"], "imgsz": imgsz, "half": half, "source": src, "created": time.strftime("%Y-%m-%d %H:%M")}
    job = {"backend": spec["backend"], "family": spec["family"], "weights": src, "formats": fmts, "half": half, "imgsz": imgsz, "device": device,
           "dests": dests, "meta": meta, "repo": str(repo) if repo else None, "script": spec.get("export_script"), "pythonpath": env.get("pythonpath") or []}
    return {"spec": spec, "env": env, "repo": repo, "job": job, "formats": fmts, "dests": dests}


TOOLS_PROBE = """
import importlib.util as u, importlib.metadata as m, json
d = {mod: u.find_spec(mod) is not None for mod in %r}
try:
    import onnxruntime as o
    d["_providers"] = o.get_available_providers()
except Exception:
    d["_providers"] = []
try:
    from onnxruntime.capi import build_and_package_info as b
    d["_ort_cuda"] = getattr(b, "cuda_version", None)
    import onnxruntime as o2
    d["_ort_ver"] = o2.__version__
except Exception:
    d["_ort_cuda"] = None
    d["_ort_ver"] = None
try:
    import torch
    d["_cuda"] = torch.version.cuda
except Exception:
    d["_cuda"] = None
d["_pins"] = {}
for n in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        d["_pins"][n] = m.version(n)
    except Exception:
        pass
d["_trt"] = {}
for dist in m.distributions():
    nm = dist.metadata["Name"] or ""
    if nm.lower().replace("_", "-").startswith("tensorrt"):
        d["_trt"][nm] = dist.version
print("@@" + json.dumps(d))
"""

# packages that must never be changed by installing the conversion tools: PyTorch and what is built against it
PIN_PACKAGES = ("torch", "torchvision", "torchaudio", "triton")


def _norm(name):
    return str(name).lower().replace("_", "-")


def tools_plan(cfg, env, fmts, backend, device):
    """What has to be installed for these formats, without touching PyTorch.

    -> dict(pip=[requirement...], uninstall=[name...], constraints=path or None)
    TensorRT: the build for the CUDA version PyTorch itself uses (tensorrt-cu12 for cu121) and a 10.x release. The plain `tensorrt`
    package follows the newest CUDA, and TensorRT 11 makes Ultralytics install NVIDIA ModelOpt, which replaces PyTorch.
    """
    from allyolo import envs
    gpu = device != "cpu"
    mods = [("onnx", "onnx")] + ([("onnxslim", "onnxslim")] if backend == "ultralytics" else [])
    r = subprocess.run([env["python"], "-I", "-c", TOOLS_PROBE % ([m for m, _ in mods] + ["tensorrt", "onnxruntime"],)], capture_output=True, text=True, timeout=120,
                       env=envs.lib_env(env["python"]))
    line = [l for l in r.stdout.splitlines() if l.startswith("@@")]
    d = json.loads(line[-1][2:]) if line else {}
    pip = [p for m, p in mods if not d.get(m)]
    unins = []
    cu = str(d.get("_cuda") or "").split(".")[0]
    if gpu and "onnx" in fmts:
        # ONNX Runtime must be built for the same CUDA as PyTorch, or it silently runs on the CPU (1.27 and later: CUDA 13;
        # 1.19 and 1.20: any CUDA 12; 1.21 to 1.26 need CUDA 12.8, newer than the 12.1 libraries PyTorch 2.5 brings)
        spec = ">=1.19,<1.21" if cu == "12" else ">=1.27" if cu == "13" else ""
        ver = str(d.get("_ort_ver") or "")
        try:
            v = tuple(int(x) for x in ver.split(".")[:2])
        except ValueError:
            v = (0, 0)
        built = str(d.get("_ort_cuda") or "").split(".")[0]
        ok = bool(ver) and built == cu and (v < (1, 21) if cu == "12" else v >= (1, 27))
        if spec and not ok:
            unins += ["onnxruntime", "onnxruntime-gpu"]
            pip.append("onnxruntime-gpu" + spec)
        elif not spec and not d.get("onnxruntime"):
            pip.append("onnxruntime")
    elif not d.get("onnxruntime"):
        pip.append("onnxruntime")
    if "engine" in fmts:
        if not cu.isdigit():
            raise ExportError("PyTorch in this environment has no CUDA, so it cannot build a TensorRT engine.")
        want = f"tensorrt-cu{cu}"
        have = {_norm(k): v for k, v in (d.get("_trt") or {}).items()}
        ok = d.get("tensorrt") and want in have and have[want].split(".")[0].isdigit() and int(have[want].split(".")[0]) < 11
        if not ok:
            unins += list((d.get("_trt") or {}).keys())              # any other TensorRT build (cu13, version 11) would be loaded instead
            pip.append(f"{want}>=10.3,<11")
    pins = d.get("_pins") or {}
    cfile = None
    if pins:
        import hashlib
        folder = cfg.root / ".allyolo"
        folder.mkdir(parents=True, exist_ok=True)
        cfile = folder / f"constraints-{hashlib.sha1(env['python'].encode()).hexdigest()[:8]}.txt"
        cfile.write_text("".join(f"{k}=={v}\n" for k, v in pins.items()))
    return {"pip": pip, "uninstall": unins, "constraints": str(cfile) if cfile else None}


def tools_commands(env, plan):
    """The pip commands for a tools_plan(): [(cmd, cwd)]. `-c` keeps pip from replacing PyTorch."""
    cmds = []
    if plan["uninstall"]:
        cmds.append(([env["python"], "-m", "pip", "uninstall", "-y", *plan["uninstall"]], None))
    if plan["pip"]:
        cc = ["-c", plan["constraints"]] if plan["constraints"] else []
        cmds.append(([env["python"], "-m", "pip", "install", *cc, *plan["pip"]], None))
    return cmds


def pip_env(plan):
    """Environment for the converter itself: Ultralytics installs missing packages on its own, and must not replace PyTorch either."""
    return {"PIP_CONSTRAINT": plan["constraints"]} if plan.get("constraints") else {}


HINTS = (
    ("CUDA driver version is insufficient", "The TensorRT in this environment is built for a newer CUDA than your NVIDIA driver supports. Run the conversion again: it now installs the TensorRT that matches PyTorch's CUDA."),
    ("modelopt", "Ultralytics tried to install NVIDIA ModelOpt (needed by TensorRT 11), which would replace PyTorch. The converter blocks that; use TensorRT 10 (tensorrt-cu12<11)."),
    ("out of memory", "The GPU ran out of memory while building the engine. Close other programs that use the GPU, or convert a smaller model."),
    ("No module named 'tensorrt'", "TensorRT is not installed in this model's environment. Run the conversion again to install it."),
)


def explain(text):
    low = str(text)
    for key, msg in HINTS:
        if key in low:
            return msg
    return None


# ---------------------------------------------------------------------------------------------- planning a speed test
def pt_weights(cfg, spec, weights):
    """The PyTorch (or Darknet) weights a model runs with: the official ones, or a .pt file the person chose."""
    if spec["backend"] == "ultralytics" and not weights:
        cand = cfg.weights_dir / "ultralytics" / spec["weights"]
        return str(cand) if cand.is_file() else spec["weights"]
    if spec["backend"] == "darknet":
        return str(cfg.weights_dir / spec["family"] / Path(spec["weights_url"]).name)
    if spec["backend"] == "torchvision" and not weights:
        if str(spec.get("arch", "")).startswith("fast_rcnn"):
            raise ExportError("Fast R-CNN has no ready-made weights. Train it on the Train page, then choose the trained weights.")
        return "coco"                                     # the official COCO weights, fetched by torchvision
    if spec["backend"] == "transformers":
        return str(weights) if weights else spec["hf"]    # a Hub id (fetched the first time) or a save_pretrained() folder
    return _source_weights(cfg, spec, weights)[0]


def bench_job(cfg, cat, req):
    """`req`: model, source (a video), variants [{kind: 'pt'|path, ...}], frames, warmup, imgsz, conf, iou, device, weights."""
    spec = cat.get(str(req.get("model") or ""))
    if spec is None:
        raise ExportError(f"Unknown model '{req.get('model')}'.")
    if spec.get("status") == "planned":
        raise ExportError(f"{spec['title']} is not available yet.")
    source = str(req.get("source") or "").strip()
    if not source:
        raise ExportError("Choose a video.")
    sp = Path(source).expanduser()
    if not sp.is_file():
        raise ExportError(f"The video {sp} does not exist.")
    imgsz = int(req.get("imgsz") or cfg.defaults.get("imgsz", 640))
    env = cfg.env(spec["env"])
    repo = None
    if spec["backend"] == "repo":
        from allyolo.backends.repo_backend import RepoBackend
        repo = RepoBackend(cfg).repo_dir(spec, env)
    variants = []
    for v in req.get("variants") or []:
        if v == "pt":
            w = pt_weights(cfg, spec, req.get("weights"))
            variants.append({"label": f"PyTorch · {imgsz}", "fmt": "pt", "weights": w, "imgsz": imgsz, "half": None})
        else:
            p = Path(str(v)).expanduser()
            m = sidecar(p)
            if not p.is_file() or not m:
                raise ExportError(f"{p} is not a file converted by AllYolo.")
            variants.append({"label": f"{FORMATS[m['format']]['title']} {'FP16' if m.get('half') else 'FP32'} · {m['imgsz']}", "fmt": m["format"], "weights": str(p), "imgsz": m["imgsz"], "half": m.get("half")})
    if len(variants) < 1:
        raise ExportError("Choose at least one format to test.")
    job = {"backend": spec["backend"], "family": spec["family"], "arch": spec.get("arch"), "source": str(sp.resolve()),
           "frames": max(10, int(req.get("frames") or 200)), "warmup": max(0, int(req.get("warmup") or 30)),
           "conf": float(req.get("conf", 0.25)), "iou": float(req.get("iou", 0.7)),
           "device": str(req.get("device") if req.get("device") not in (None, "") else cfg.defaults.get("device", "0")),
           "variants": variants, "repo": str(repo) if repo else None, "pythonpath": env.get("pythonpath") or [], "model": spec["name"]}
    if spec["backend"] == "transformers":
        from allyolo.backends.hf import hf_home
        job.update(hf_home=str(hf_home(cfg)), hf=spec.get("hf"))
    return {"spec": spec, "env": env, "repo": repo, "job": job}


# ---------------------------------------------------------------------------------------------- running from the command line
def stream(cmd, cwd=None, on_event=None, env_extra=None, keep=None):
    """Run a command, echo its output, and hand every '@@kind {json}' line to on_event(kind, data). -> exit code"""
    import os
    from allyolo import envs
    env = envs.lib_env(str(cmd[0]))
    env.update({"PYTHONUNBUFFERED": "1"})
    env.update(env_extra or {})
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if line.startswith("@@"):
            kind, _, payload = line[2:].strip().partition(" ")
            try:
                d = json.loads(payload)
            except ValueError:
                d = None
            if d is not None:
                if on_event:
                    on_event(kind, d)
                continue
        sys.stdout.write(line)
        if keep is not None:
            keep.append(line.rstrip())
            del keep[:-300]
    return p.wait()


def ensure_tools(cfg, env, fmts, backend, device):
    """Installs the missing conversion packages into the model's environment (what the web app does in its first step).
    -> the environment variables the converter should run with."""
    plan = tools_plan(cfg, env, fmts, backend, device)
    if plan["uninstall"]:
        print(f"removing {', '.join(plan['uninstall'])} from {env['python']}", flush=True)
    if plan["pip"]:
        print(f"installing {', '.join(plan['pip'])} into {env['python']}", flush=True)
    for cmd, _cwd in tools_commands(env, plan):
        r = subprocess.run(cmd)
        if r.returncode and cmd[3] == "install":
            raise ExportError("pip could not install " + ", ".join(plan["pip"]))
    return pip_env(plan)


def write_job(cfg, job):
    d = cfg.root / ".allyolo"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"job-{int(time.time() * 1000)}.json"
    f.write_text(json.dumps(job))
    return f


def run_export(cfg, cat, req):
    """Converts and returns the list of files written."""
    ex = export_jobs(cfg, cat, req)
    extra = ensure_tools(cfg, ex["env"], ex["formats"], ex["spec"]["backend"], ex["job"]["device"])
    workdir = cfg.weights_dir / "ultralytics" if ex["spec"]["backend"] == "ultralytics" else ex["repo"]
    workdir.mkdir(parents=True, exist_ok=True)
    files = []
    jf = write_job(cfg, dict(ex["job"], workdir=str(workdir)))
    try:
        tail, err = [], []

        def ev(k, d):
            if k == "exported":
                files.append(d)
            elif k == "error":
                err.append(d.get("message", ""))
        rc = stream([ex["env"]["python"], EXPORT_RUNNER, jf], cwd=str(workdir), on_event=ev, env_extra=extra, keep=tail)
    finally:
        jf.unlink(missing_ok=True)
    if rc:
        hint = explain("\n".join(tail))
        raise ExportError((err[-1] + "\n" if err else "") + (hint or "the conversion failed (see the output above)"))
    return files


def run_bench(cfg, cat, req):
    b = bench_job(cfg, cat, req)
    workdir = cfg.weights_dir / "ultralytics" if b["spec"]["backend"] != "repo" else b["repo"]
    workdir.mkdir(parents=True, exist_ok=True)
    extra = {}
    if b["job"]["device"] != "cpu" and any(v["fmt"] == "onnx" for v in b["job"]["variants"]):
        extra = ensure_tools(cfg, b["env"], ["onnx"], b["spec"]["backend"], b["job"]["device"])
    out = {}
    jf = write_job(cfg, b["job"])

    def ev(k, d):
        if k == "variant_start":
            print(f"  {d['label']} ({d['index'] + 1}/{d['of']}) ...", flush=True)
        elif k == "result":
            out.update(d)
    try:
        rc = stream([b["env"]["python"], BENCH_RUNNER, jf], cwd=str(workdir), on_event=ev, env_extra=extra)
    finally:
        jf.unlink(missing_ok=True)
    if rc or not out:
        raise ExportError("the speed test failed (see the output above)")
    return out
