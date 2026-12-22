#!/usr/bin/env python3
"""
Converts one checkpoint to ONNX and/or a TensorRT engine. Executed with the model's own environment's interpreter, so it must not
import anything from allyolo. Input: a job.json (see allyolo/exporting.py). Prints '@@exported {json}' for every file it wrote.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def say(kind, **kw):
    print("@@" + kind + " " + json.dumps(kw), flush=True)


def finish(job, fmt, produced):
    dest = Path(job["dests"][fmt])
    dest.parent.mkdir(parents=True, exist_ok=True)
    produced = Path(produced)
    if not produced.is_file():
        raise FileNotFoundError(f"the exporter reported {produced}, but that file does not exist")
    if produced.resolve() != dest.resolve():
        if dest.exists():
            dest.unlink()
        shutil.move(str(produced), str(dest))
    meta = dict(job["meta"], format=fmt)
    try:
        import torch
        if torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa
        pass
    Path(str(dest) + ".json").write_text(json.dumps(meta, indent=1))
    say("exported", format=fmt, path=str(dest), mb=round(dest.stat().st_size / 1e6, 1))


def run_ultralytics(job):
    from ultralytics import YOLO
    dev = str(job["device"])
    for fmt in job["formats"]:
        say("start", format=fmt)
        t = time.time()
        m = YOLO(job["weights"])
        job["meta"]["task"] = m.task               # a segmentation or pose network keeps its task once converted
        out = m.export(format=fmt, half=job["half"], imgsz=job["imgsz"], device=dev, simplify=True, dynamic=False, batch=1)
        finish(job, fmt, out)
        say("done", format=fmt, secs=round(time.time() - t, 1))


def run_repo(job):
    repo = Path(job["repo"])
    script = job.get("script") or "export.py"
    weights = Path(job["weights"])
    env = dict(os.environ)
    if job.get("pythonpath"):
        env["PYTHONPATH"] = os.pathsep.join(job["pythonpath"] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    for fmt in job["formats"]:
        say("start", format=fmt)
        t = time.time()
        cmd = [sys.executable, script, "--weights", str(weights), "--include", fmt, "--imgsz", str(job["imgsz"]), "--device", str(job["device"])]
        if job["half"]:
            cmd.append("--half")
        r = subprocess.run(cmd, cwd=str(repo), env=env)
        if r.returncode:
            raise RuntimeError(f"{script} stopped with exit code {r.returncode}")
        finish(job, fmt, weights.with_suffix(".onnx" if fmt == "onnx" else ".engine"))
        say("done", format=fmt, secs=round(time.time() - t, 1))


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for p in reversed(job.get("pythonpath") or []):
        sys.path.insert(0, p)
    try:
        if job["backend"] == "ultralytics":
            os.chdir(job.get("workdir") or os.getcwd())
            run_ultralytics(job)
        else:
            run_repo(job)
    except Exception as e:  # noqa
        traceback.print_exc()
        say("error", message=f"{type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
