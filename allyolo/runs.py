"""Run folders: runs/<task>/<timestamp>_<model>_<dataset>[_<name>]/ with a manifest.json for reproducibility."""
import getpass
import json
import os
import platform
import re
import socket
import sys
import time
from pathlib import Path

from allyolo import __version__

TASKS = ("train", "val", "predict", "export")


def git_commit(path):
    """Commit of a git checkout without calling git (works for detached HEAD and packed refs)."""
    p = Path(path)
    for d in [p, *p.parents]:
        g = d / ".git"
        if g.is_dir():
            try:
                head = (g / "HEAD").read_text().strip()
                if head.startswith("ref:"):
                    ref = head.split(" ", 1)[1]
                    f = g / ref
                    if f.exists():
                        return f.read_text().strip()[:12]
                    packed = g / "packed-refs"
                    if packed.exists():
                        for line in packed.read_text().splitlines():
                            if line.endswith(ref):
                                return line.split()[0][:12]
                    return None
                return head[:12]
            except OSError:
                return None
    return None


def slug(s):
    return re.sub(r"[^A-Za-z0-9.+-]+", "-", str(s)).strip("-") or "x"


class Run:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest_file = self.path / "manifest.json"

    # ------------------------------------------------------------ creation
    @classmethod
    def create(cls, cfg, task, model, dataset=None, name=None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        parts = [stamp, slug(model)] + ([slug(dataset)] if dataset else []) + ([slug(name)] if name else [])
        p = cfg.runs_dir / task / "_".join(parts)
        i = 1
        while p.exists():
            i += 1
            p = p.with_name("_".join(parts) + f"-{i}")
        p.mkdir(parents=True)
        (p / "logs").mkdir()
        r = cls(p)
        r.write({
            "id": p.name, "task": task, "model": model, "dataset": dataset, "name": name,
            "status": "created", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "allyolo": {"version": __version__, "commit": git_commit(cfg.root)},
            "host": {"hostname": socket.gethostname(), "user": getpass.getuser(), "platform": platform.platform(),
                     "python": sys.version.split()[0]},
            "command": " ".join(["allyolo"] + sys.argv[1:]),
        })
        return r

    # ------------------------------------------------------------ manifest
    def read(self):
        try:
            return json.loads(self.manifest_file.read_text())
        except (OSError, ValueError):
            return {}

    def write(self, data):
        tmp = self.manifest_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        os.replace(tmp, self.manifest_file)

    def update(self, **kw):
        m = self.read()
        m.update(kw)
        self.write(m)
        return m

    @property
    def metrics(self):
        f = self.path / "metrics.json"
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            return None

    @property
    def best_weights(self):
        for n in ("best.pt", "last.pt"):
            f = self.path / "weights" / n
            if f.exists():
                return f
        return None


def list_runs(cfg, task=None):
    out = []
    tasks = [task] if task else TASKS
    for t in tasks:
        d = cfg.runs_dir / t
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if (p / "manifest.json").exists():
                out.append(Run(p))
    out.sort(key=lambda r: r.path.name)
    return out


def resolve_run(cfg, ref, task=None):
    """'last', a run folder path, a run id or a unique prefix / substring of one."""
    if ref is None:
        return None
    p = Path(os.path.expanduser(ref))
    if p.is_dir() and (p / "manifest.json").exists():
        return Run(p)
    runs = list_runs(cfg, task)
    if ref in ("last", "latest"):
        return runs[-1] if runs else None
    exact = [r for r in runs if r.path.name == ref]
    if exact:
        return exact[-1]
    hits = [r for r in runs if r.path.name.startswith(ref)] or [r for r in runs if ref in r.path.name]
    if len(hits) > 1:
        names = ", ".join(r.path.name for r in hits[-5:])
        raise SystemExit(f"'{ref}' matches {len(hits)} runs ({names}); be more specific")
    return hits[0] if hits else None
