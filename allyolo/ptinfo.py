"""What a trained checkpoint (.pt) says about itself, read without PyTorch and without running any code from the file.

A .pt from Ultralytics (YOLOv8 to YOLO26, YOLOv12 and the changed versions of them) is a zip holding a pickle. Unpickling it the
normal way imports Ultralytics and builds the network; here every class it names becomes an empty stand-in that keeps the
attributes it was given, and the tensors are not read at all. What is left are the plain values: the training settings
(train_args), the epoch it was saved at, the final numbers (train_metrics), the table of every epoch (train_results, in
newer versions), the date and version, and from the model object its class names and its architecture (yaml).
"""
import io
import pickle
import zipfile
from pathlib import Path

_SAFE = {("collections", "OrderedDict"), ("collections", "defaultdict"), ("builtins", "set"), ("builtins", "frozenset"),
         ("builtins", "slice"), ("builtins", "range"), ("builtins", "complex"), ("copyreg", "_reconstructor"),
         ("builtins", "object"), ("datetime", "datetime"), ("datetime", "date"), ("datetime", "timedelta")}


class Stub:
    """Stands in for any class of the file: keeps what it is given and does nothing."""
    _name = "?"

    def __new__(cls, *a, **k):
        return object.__new__(cls)

    def __init__(self, *a, **k):
        self._args = a

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            state = {**(state[0] or {}), **state[1]} if isinstance(state[0], dict) else state[1]
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __call__(self, *a, **k):
        return None

    def get(self, k, d=None):
        return self.__dict__.get(k, d)


def _num(v):
    """numpy scalars come back as stand-ins holding raw bytes: turn the common ones into numbers."""
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
    except ImportError:
        pass
    return v


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _SAFE:
            return super().find_class(module, name)
        if module.split(".")[0] == "numpy" and name in ("scalar", "dtype", "_reconstruct", "ndarray"):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                pass
        return type(name, (Stub,), {"_name": f"{module}.{name}"})

    def persistent_load(self, pid):
        return None                                           # a tensor's storage: not read


def _plain(v, depth=0):
    """Only plain values (no stand-ins) go out, so the result is JSON."""
    v = _num(v)
    if depth > 6:
        return None
    if isinstance(v, dict):
        return {str(k): _plain(x, depth + 1) for k, x in v.items() if not isinstance(x, Stub)}
    if isinstance(v, (list, tuple)):
        return [_plain(x, depth + 1) for x in v][:5000]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)[:200]


def read(path):
    """-> {date, version, epoch, best_fitness, train_args, train_metrics, train_results, names, arch, task, kind} (missing keys
    left out). Raises ValueError when the file is not a checkpoint this can read."""
    p = Path(path)
    try:
        z = zipfile.ZipFile(p)
    except (zipfile.BadZipFile, OSError) as e:
        raise ValueError(f"{p.name} is not a PyTorch checkpoint in the zip format ({e})")
    with z:
        pk = [n for n in z.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pk:
            raise ValueError(f"{p.name} holds no data.pkl")
        raw = z.read(pk[0])
    try:
        obj = _Reader(io.BytesIO(raw)).load()
    except Exception as e:  # noqa: a pickle this reader cannot follow
        raise ValueError(f"{p.name} could not be read ({type(e).__name__}: {e})")
    if not isinstance(obj, dict):
        return {"kind": "model only"}
    out = {k: _plain(obj[k]) for k in ("date", "version", "epoch", "best_fitness", "train_args", "train_metrics", "train_results")
           if k in obj and obj[k] is not None}
    m = obj.get("ema") if isinstance(obj.get("ema"), Stub) else obj.get("model")
    if isinstance(m, Stub):
        names = m.__dict__.get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=lambda x: int(x) if str(x).isdigit() else 0)]
        if isinstance(names, (list, tuple)):
            out["names"] = [str(x) for x in names]
        y = m.__dict__.get("yaml")
        if isinstance(y, dict):
            out["arch"] = _plain(y)
        if m.__dict__.get("task"):
            out["task"] = str(m.__dict__["task"])
        out["kind"] = type(m)._name.rsplit(".", 1)[-1]
    return out


def results_rows(info):
    """train_results ({column: [value per epoch]}) -> rows like results.csv's, or []."""
    tr = info.get("train_results")
    if not isinstance(tr, dict) or not tr:
        return []
    cols = {str(k).strip(): v for k, v in tr.items() if isinstance(v, list)}
    n = max((len(v) for v in cols.values()), default=0)
    return [{k: (v[i] if i < len(v) else None) for k, v in cols.items()} for i in range(n)]
