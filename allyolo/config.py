"""Project configuration (allyolo.yaml) and project-root discovery."""
import os
from pathlib import Path

import yaml

PKG_DIR = Path(__file__).resolve().parent

DEFAULTS = {
    "runs_dir": "runs",
    "weights_dir": "weights",
    "repos_dir": "repos",
    "envs_dir": "envs",
    "libs_dir": "libs",
    "defaults": {
        "imgsz": 640,
        "batch": 16,
        "device": "0",
        "epochs": 100,
        "workers": 8,
        "val_conf": 0.001,      # standard COCO-style mAP evaluation
        "val_iou": 0.7,
        "predict_conf": 0.25,
        "predict_iou": 0.7,
    },
    "envs": {},
    "datasets": {},
}


WINDOWS = os.name == "nt"


def venv_bin(venv, name="python"):
    """A program of a virtual environment: <venv>/bin/<name> on Linux and macOS, <venv>\\Scripts\\<name>.exe on Windows."""
    venv = Path(venv)
    return venv / "Scripts" / (name + ".exe") if WINDOWS else venv / "bin" / name


def find_root(start=None):
    """Project root = $ALLYOLO_HOME, else the first parent containing allyolo.yaml, else the repo that holds the package."""
    if os.environ.get("ALLYOLO_HOME"):
        return Path(os.environ["ALLYOLO_HOME"]).expanduser().resolve()
    p = Path(start or os.getcwd()).resolve()
    for d in [p, *p.parents]:
        if (d / "allyolo.yaml").exists():
            return d
    return PKG_DIR.parent


def _merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# An overlay environment: the Python (and PyTorch) of another environment, plus one package installed next to it with
# `pip install --target libs/<name>` and put first on the import path. For when that environment's own copy of the package
# is customised and has to stay as it is (an Ultralytics with research changes cannot load YOLO26 segmentation and pose).
OVERLAYS = {
    "ultralytics-latest": {"base": "ultralytics", "package": "ultralytics"},
    # Fast R-CNN takes its region proposals from Selective Search, which is in OpenCV's contrib build only
    "fast-rcnn": {"base": "torchvision", "package": "opencv-contrib-python-headless", "module": "cv2",
                  "spec": "opencv-contrib-python-headless<4.12",      # 4.11 runs with NumPy 1 and 2
                  "title": "Add OpenCV with Selective Search (opencv-contrib)"},
    # DETR, YOLOS, RT-DETRv2 and D-FINE run through Hugging Face transformers (timm: the DETR backbones). Their own
    # dependencies are resolved against the Ultralytics environment, and only what it lacks goes into libs/transformers.
    # transformers 5 needs a recent PyTorch (5.27: 2.6); with an older one in the base environment the 4.57 line is taken
    # (PyTorch 2.1 or newer). The stamp file marks an install made this way, so an older one is offered again.
    "transformers": {"base": "ultralytics", "package": "transformers", "packages": ["transformers>=4.52", "timm"], "resolve": True,
                     "options": {"below": "2.6", "old-torch": "transformers>=4.52,<4.58", "stamp": ".allyolo-overlay.json"},
                     "title": "Add Hugging Face Transformers and timm"},
}
def needs_own_env(family):
    """Families that cannot run in the server's own Python: the original repositories, and those with packages or a
    Python version of their own (YOLO-NAS: super-gradients on Python 3.10)."""
    return family.get("backend") == "repo" or bool(family.get("env_pip"))


# An environment that is another one under its own name, unless allyolo.yaml gives it its own: the torchvision
# detectors (Faster R-CNN, SSD, ...) need nothing beyond PyTorch and torchvision, which the Ultralytics environment has.
ALIASES = {"torchvision": "ultralytics"}


class Config:
    def __init__(self, root=None):
        self.root = Path(root) if root else find_root()
        self.file = self.root / "allyolo.yaml"
        user = {}
        if self.file.exists():
            user = yaml.safe_load(self.file.read_text()) or {}
        self.data = _merge(DEFAULTS, user)

    # ---- folders
    def _dir(self, key):
        p = Path(os.path.expanduser(str(self.data[key])))
        return p if p.is_absolute() else self.root / p

    @property
    def runs_dir(self):
        return self._dir("runs_dir")

    @property
    def weights_dir(self):
        return self._dir("weights_dir")

    @property
    def repos_dir(self):
        return self._dir("repos_dir")

    @property
    def libs_dir(self):
        return self._dir("libs_dir")

    @property
    def envs_dir(self):
        return self._dir("envs_dir")

    @property
    def defaults(self):
        return self.data["defaults"]

    # ---- environments
    def env(self, name):
        """-> dict(python=..., pythonpath=[...], source='config'|'envs_dir'|'current')"""
        import sys
        e = (self.data.get("envs") or {}).get(name)
        if isinstance(e, str):
            e = {"python": e}
        if e:
            py = os.path.expanduser(str(e.get("python", sys.executable)))
            pp = e.get("pythonpath") or []
            pp = [pp] if isinstance(pp, str) else pp
            return {"name": name, "python": py, "pythonpath": [os.path.expanduser(str(x)) for x in pp], "source": "allyolo.yaml"}
        local = venv_bin(self.envs_dir / name)
        if local.exists():
            return {"name": name, "python": str(local), "pythonpath": [], "source": f"envs/{name}"}
        if name in OVERLAYS:
            o = OVERLAYS[name]
            base = self.env(o["base"])
            d = self.libs_dir / name
            return {"name": name, "python": base["python"], "pythonpath": [str(d)] + list(base["pythonpath"]),
                    "source": f"{o['base']} environment + libs/{name}", "overlay": str(d), "overlay_package": o["package"],
                    "overlay_spec": o.get("spec") or o["package"], "overlay_title": o.get("title"),
                    "overlay_packages": o.get("packages"), "overlay_resolve": bool(o.get("resolve")), "overlay_options": o.get("options"),
                    "overlay_ok": (d / o.get("module", o["package"]) / "__init__.py").is_file()
                    and (not (o.get("options") or {}).get("stamp") or (d / o["options"]["stamp"]).is_file())}
        if name in ALIASES:
            base = self.env(ALIASES[name])
            return dict(base, name=name, source=f"{ALIASES[name]} environment" + ("" if not base["source"].startswith("current python") else " (current python)"),
                        alias=ALIASES[name])
        return {"name": name, "python": sys.executable, "pythonpath": [], "source": "current python (not configured)"}

    # ---- datasets
    def datasets(self):
        out = {}
        for k, v in (self.data.get("datasets") or {}).items():
            out[k] = v if isinstance(v, dict) else {"path": v}
        return out

    def dataset_path(self, ref):
        """Dataset name from allyolo.yaml, or a path to a data.yaml / dataset folder."""
        ds = self.datasets()
        if ref in ds:
            p = Path(os.path.expanduser(str(ds[ref]["path"])))
            name = ref
        else:
            p = Path(os.path.expanduser(ref))
            name = None
        if p.is_dir() and not (p / "data.yaml").exists() and (p / "train").is_dir():
            from allyolo.data import is_cls_root       # a classification dataset: train/<class>/ folders, no data.yaml
            if is_cls_root(p):
                p = p.resolve()
                if name is None:
                    name = next((k for k, v in ds.items() if Path(os.path.expanduser(str(v['path']))).resolve() == p), None)
                return p, name or p.name
        if p.is_dir():
            p = p / "data.yaml"
        if not p.exists():
            known = ", ".join(ds) or "none configured"
            raise SystemExit(f"dataset '{ref}' not found (known names: {known})")
        p = p.resolve()
        if name is None:
            name = next((k for k, v in ds.items() if Path(os.path.expanduser(str(v['path']))).resolve() in (p, p.parent)), None)
        return p, name or p.parent.name
