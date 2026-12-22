"""Shared pieces of the backends: the Job description, process execution with live output, result files."""
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from allyolo import console as C


@dataclass
class Job:
    task: str                      # train | val | predict | export
    spec: dict                     # model spec from the catalog
    weights: Optional[str]         # checkpoint path / pretrained name ('' = from scratch)
    run: object = None             # runs.Run
    env: dict = None               # interpreter + pythonpath
    data: Optional[str] = None     # resolved data.yaml
    data_info: dict = None
    split: str = "val"
    source: Optional[str] = None
    params: dict = field(default_factory=dict)   # imgsz, batch, device, epochs, conf, iou, workers, format, ...
    overrides: dict = field(default_factory=dict)  # --set key=value (backend-specific)
    extra_args: list = field(default_factory=list)  # passed verbatim to the backend script
    dry_run: bool = False
    runner_job: Optional[dict] = None              # job description handed to a runner script (predict)


def run_process(cmd, cwd=None, log_file=None, env_extra=None):
    """Run a command, stream its output live (progress bars included) and keep a copy in log_file."""
    from allyolo import envs as _envs  # late import: envs imports this module
    env = _envs.lib_env(str(cmd[0])) if cmd else os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.update(env_extra or {})
    chunks = []
    logf = open(log_file, "wb") if log_file else None
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError as e:
        raise SystemExit(f"cannot start {cmd[0]}: {e}")
    try:
        while True:
            b = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(4096)
            if not b:
                break
            sys.stdout.buffer.write(b)
            sys.stdout.flush()
            chunks.append(b)
            if logf:
                logf.write(b)
        rc = p.wait()
    except KeyboardInterrupt:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
        rc = 130
    finally:
        if logf:
            logf.close()
    return rc, b"".join(chunks).decode("utf-8", "replace")


def show_command(cmd, cwd=None):
    C.info(f"[dim]$ {'cd ' + C.esc(str(cwd)) + ' && ' if cwd else ''}{C.esc(shlex.join([str(c) for c in cmd]))}[/]")


def download(url, dst):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    C.info(f"downloading {C.esc(url)}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    tmp.replace(dst)
    return dst


def write_metrics(run, metrics, extra=None):
    if not metrics:
        return None
    m = dict(metrics)
    if extra:
        m.update(extra)
    (run.path / "metrics.json").write_text(json.dumps(m, indent=2))
    per = m.get("per_class") or {}
    if per:
        keys = ["precision", "recall", "mAP50", "mAP50_95", "instances"]
        lines = ["class," + ",".join(keys)]
        for k, v in per.items():
            lines.append(f"{k}," + ",".join("" if v.get(x) is None else str(v.get(x)) for x in keys))
        (run.path / "per_class.csv").write_text("\n".join(lines) + "\n")
    return m


def link_weights(run, src_dir):
    """runs/.../weights -> backend/weights (relative symlink, falls back to a small pointer file)."""
    src_dir = Path(src_dir)
    if not src_dir.is_dir():
        return
    dst = run.path / "weights"
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(os.path.relpath(src_dir, run.path), target_is_directory=True)
    except OSError:
        dst.mkdir()
        for f in src_dir.glob("*.pt"):
            (dst / (f.name + ".path")).write_text(str(f))


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
