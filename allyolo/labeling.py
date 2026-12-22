"""Labeling: a folder of images, their YOLO label files, the class list and the review state.

Nothing here needs a model. A project is whatever the person opens: a folder of images (with or without labels), a folder in
the usual Roboflow / Ultralytics layout (train/valid/test, each with images/ and labels/), or a data.yaml.

  images:  <split>/images/<name>.jpg          labels:  <split>/labels/<name>.txt      (one `class cx cy w h` line per box, 0..1)

Two ways to save (the project's workspace):
  in place   the label files are changed where they are. The original is copied once, before the first save, to
             <home>/.allyolo/label-backups/, so a change can always be undone.
  separate   the dataset is never touched. Edited labels go to <out>/labels/..., every change is logged in <out>/edits.jsonl and the
             review progress is kept in <out>/state.json. Pictures without an edit are read from the dataset.
"""
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import yaml

from allyolo.data import IMG_EXT, _find

STATE = ".allyolo"
SPLIT_NAMES = (("train", "train"), ("training", "train"), ("valid", "val"), ("val", "val"), ("validation", "val"), ("test", "test"))
YAML_NAMES = ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml")

_lock = threading.RLock()
_cache = {}                                   # label file -> (mtime_us, boxes, polys, keep)


class LabelError(Exception):
    pass


class Conflict(LabelError):
    """The label file changed on disk after it was opened."""


def mtime_us(p):
    try:
        return int(Path(p).stat().st_mtime_ns // 1000)
    except OSError:
        return None


# ------------------------------------------------------------------------------------------ project
def _has_images(d):
    try:
        for f in Path(d).rglob("*"):
            if f.suffix.lower() in IMG_EXT and not any(x.startswith(".") for x in f.relative_to(d).parts):
                return True
    except OSError:
        pass
    return False


def labels_dir_for(images_dir):
    """Ultralytics finds the labels by swapping the last `images` folder of the path for `labels`."""
    parts = list(Path(images_dir).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return Path(images_dir) / "labels"        # a plain folder of pictures: the labels go into a folder beside them


def _names_of(d):
    n = d.get("names")
    if isinstance(n, dict):
        return [str(n[k]) for k in sorted(n, key=lambda x: int(x))]
    if isinstance(n, list):
        return [str(x) for x in n]
    return []


class Split:
    def __init__(self, sid, images_dir):
        self.id = sid
        self.images = Path(images_dir)
        self.labels = labels_dir_for(self.images)
        self.layout = "yolo" if self.labels.parent != self.images else "plain"

    def files(self):
        """Image names (relative, forward slashes), sorted."""
        out = []
        skip = self.labels if self.layout == "plain" else None
        for dp, dn, fn in os.walk(self.images):
            dn[:] = [d for d in dn if not d.startswith(".") and (skip is None or Path(dp, d) != skip)]
            for f in fn:
                if Path(f).suffix.lower() in IMG_EXT:
                    out.append((Path(dp) / f).relative_to(self.images).as_posix())
        out.sort(key=lambda s: s.lower())
        return out

    def image(self, name):
        p = (self.images / name).resolve()
        if self.images.resolve() not in p.parents or p.suffix.lower() not in IMG_EXT or not p.is_file():
            raise LabelError(f"No image {name} in {self.images}")
        return p

    def label(self, name):
        return self.labels / (Path(name).with_suffix(".txt"))


class Project:
    def __init__(self, ref):
        p = Path(os.path.expanduser(str(ref))).resolve()
        if not p.exists():
            raise LabelError(f"{p} does not exist.")
        self.ref = p
        self.home = p if p.is_dir() else p.parent
        self.yaml = None
        self.names = []
        self.names_from = "none"
        self.notes = []
        self.splits = {}
        self._missing = {}
        y = p if p.is_file() else next((p / n for n in YAML_NAMES if (p / n).is_file()), None)
        if p.is_file() and p.suffix.lower() not in (".yaml", ".yml"):
            raise LabelError("Open a folder of images, or a data.yaml.")
        if y is not None:
            self._from_yaml(y)
        if p.is_dir():
            self._from_folder(p)                  # a data.yaml with paths that do not fit the folder (the Roboflow ../train/images): look beside it
        if not self.splits:
            raise LabelError(f"No pictures found in {p}.")
        self.notes += [t for k, t in self._missing.items() if k not in self.splits]      # only what the folder did not make up for
        if not self.names:
            self._from_txt()
        self.name = self.home.name
        self.ws = Workspace(self)

    # -- the layout
    def _from_yaml(self, y):
        try:
            d = yaml.safe_load(y.read_text()) or {}
        except (OSError, yaml.YAMLError) as e:
            raise LabelError(f"Cannot read {y.name}: {e}")
        if not isinstance(d, dict):
            raise LabelError(f"{y.name} is not a dataset file.")
        self.yaml = y
        self.names = _names_of(d)
        if self.names:
            self.names_from = y.name
        base = Path(d.get("path") or y.parent).expanduser()
        if not base.is_absolute():
            base = (y.parent / base).resolve()
        for key in ("train", "val", "test"):
            v = d.get(key)
            if not v:
                continue
            for x in (v if isinstance(v, list) else [v]):
                f = _find(x, base, y.parent)
                if f.is_file():
                    self.notes.append(f"'{key}' in {y.name} is a list of images ({f.name}); open the folder with the pictures instead.")
                    continue
                if not f.is_dir():
                    self._missing[key] = f"'{key}' in {y.name} points to {f}, which does not exist."
                    continue
                if (f / "images").is_dir():
                    f = f / "images"
                sid = key if key not in self.splits else f"{key}{len(self.splits)}"
                self.splits[sid] = Split(sid, f)

    def _from_folder(self, p):
        for nm, sid in SPLIT_NAMES:
            c = p / nm
            if c.is_dir() and sid not in self.splits:
                img = c / "images" if (c / "images").is_dir() else c
                if _has_images(img):
                    self.splits[sid] = Split(sid, img)
        if self.splits:
            return
        if (p / "images").is_dir() and _has_images(p / "images"):
            self.splits["all"] = Split("all", p / "images")
        elif _has_images(p):
            self.splits["all"] = Split("all", p)

    def _from_txt(self):
        for f in (self.home / "classes.txt", self.home / "names.txt", self.home / "obj.names"):
            if f.is_file():
                self.names = [l.strip() for l in f.read_text().splitlines() if l.strip()]
                if self.names:
                    self.names_from = f.name
                    return

    # -- state files
    @property
    def state_dir(self):
        return self.home / STATE

    def split(self, sid):
        if sid not in self.splits:
            raise LabelError(f"No split '{sid}' here (has: {', '.join(self.splits)}).")
        return self.splits[sid]

    def info(self):
        return {"ref": str(self.ref), "home": str(self.home), "name": self.name, "yaml": str(self.yaml) if self.yaml else None,
                "classes": self.names, "classes_from": self.names_from, "notes": self.notes, "workspace": self.ws.info(),
                "splits": [{"id": s.id, "images": str(s.images), "labels": str(s.labels), "layout": s.layout} for s in self.splits.values()]}



# ------------------------------------------------------------------------------------------ where edits are saved
class Workspace:
    """settings: {"out": folder | None, "flat": split id | None}. `flat`: that split keeps its labels directly in <out>/labels/<name>.txt
    (the layout of the stand-alone label tool); the other splits use <out>/labels/<split>/<name>.txt."""

    def __init__(self, proj):
        self.proj = proj
        self.file = proj.state_dir / "label-settings.json"
        try:
            d = json.loads(self.file.read_text())
        except (OSError, ValueError):
            d = None
        self.configured = d is not None
        d = d or {}
        self.out = Path(d["out"]) if d.get("out") else None
        self.flat = d.get("flat") if self.out else None

    @property
    def separate(self):
        return self.out is not None

    def info(self):
        return {"mode": "separate" if self.out else "inplace", "out": str(self.out) if self.out else None, "flat": self.flat,
                "configured": self.configured, "edits": str(self.edits_file), "export": str(self.export_root)}

    # -- paths
    @property
    def state_file(self):
        return self.out / "state.json" if self.out else self.proj.state_dir / "label-state.json"

    @property
    def edits_file(self):
        return (self.out or self.proj.state_dir) / "edits.jsonl"

    @property
    def export_root(self):
        return self.out or self.proj.state_dir

    def write_path(self, split, name):
        if not self.out:
            return split.label(name)
        rel = Path(name).with_suffix(".txt")
        return self.out / "labels" / rel if split.id == self.flat else self.out / "labels" / split.id / rel

    def read_path(self, split, name):
        if self.out:
            w = self.write_path(split, name)
            if w.exists():
                return w
        return split.label(name)


def _flat_candidates(proj, labels_dir):
    """The split whose pictures the .txt files directly in `labels_dir` belong to, or None."""
    try:
        stems = [Path(f.name).stem for f in os.scandir(labels_dir) if f.is_file() and f.name.endswith(".txt")][:60]
    except OSError:
        return None
    if not stems:
        return None
    best, hits = None, 0
    for sp in proj.splits.values():
        have = {Path(n).with_suffix("").as_posix() for n in sp.files()}
        n = sum(1 for t in stems if t in have)
        if n > hits:
            best, hits = sp.id, n
    return best if hits else None


def set_workspace(proj, out):
    """Chooses where edits are saved: a folder (separate, the dataset stays untouched) or None (in place)."""
    f = proj.state_dir / "label-settings.json"
    cfg = {"out": None, "flat": None}
    if out:
        o = Path(os.path.expanduser(str(out))).resolve()
        if o.exists() and not o.is_dir():
            raise LabelError(f"{o} is not a folder.")
        if o == proj.home or proj.home in o.parents and o.name in ("images", "labels"):
            raise LabelError("Choose a folder of its own for the edited labels, not the dataset or its images or labels folder.")
        flat = None
        lab = o / "labels"
        if lab.is_dir() and any(x.is_file() for x in os.scandir(lab)):
            flat = _flat_candidates(proj, lab)
            if flat is None and any(x.name.endswith(".txt") for x in os.scandir(lab)):
                raise LabelError(f"The label files in {lab} do not belong to any of the pictures of this dataset.")
        elif len(proj.splits) == 1:
            flat = next(iter(proj.splits))
        o.mkdir(parents=True, exist_ok=True)
        cfg = {"out": str(o), "flat": flat}
    f.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(f.parent))
    with os.fdopen(fd, "w") as fh:
        json.dump(cfg, fh)
    os.replace(tmp, f)
    proj.ws = Workspace(proj)
    return proj.ws


def default_workspace(proj):
    """First time a folder is opened: a dataset that already has labels is left untouched (edits go to a folder of their own),
    a folder of bare pictures is labelled in place."""
    if proj.ws.configured:
        return proj.ws
    has = False
    for sp in proj.splits.values():
        try:
            has = has or (sp.labels.is_dir() and any(f.name.endswith(".txt") for f in os.scandir(sp.labels)))
        except OSError:
            pass
    return set_workspace(proj, proj.state_dir / "edits" if has else None)


# ------------------------------------------------------------------------------------------ label files
def read_label(path):
    """-> (boxes [(c, cx, cy, w, h)], polys [{c, pts}], keep [raw lines that are not boxes], mtime_us | None)."""
    p = Path(path)
    with _lock:
        mt = mtime_us(p)
        if mt is None:
            return [], [], [], None
        hit = _cache.get(str(p))
        if hit and hit[0] == mt:
            return hit[1], hit[2], hit[3], mt
        try:
            text = p.read_text()
        except OSError:
            return [], [], [], None
        boxes, polys, keep = [], [], []
        for line in text.splitlines():
            s = line.split()
            if not s:
                continue
            try:
                nums = [float(x) for x in s]
            except ValueError:
                keep.append(line)
                continue
            if len(s) == 5 and nums[0] >= 0 and nums[0] == int(nums[0]):
                boxes.append((int(nums[0]), nums[1], nums[2], nums[3], nums[4]))
            elif len(s) >= 7 and len(s) % 2 == 1 and nums[0] >= 0:
                polys.append({"c": int(nums[0]), "pts": nums[1:]})
                keep.append(line)
            else:
                keep.append(line)
        if len(_cache) > 200_000:
            _cache.clear()
        _cache[str(p)] = (mt, boxes, polys, keep)
        return boxes, polys, keep, mt


def _clean(boxes):
    out = []
    for b in boxes:
        try:
            c, x, y, w, h = int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
        except (TypeError, ValueError, IndexError):
            continue
        x1, y1, x2, y2 = max(0.0, x - w / 2), max(0.0, y - h / 2), min(1.0, x + w / 2), min(1.0, y + h / 2)
        if c < 0 or x2 - x1 <= 1e-5 or y2 - y1 <= 1e-5:
            continue
        out.append((c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return out


def backup_path(proj, split, name):
    return proj.state_dir / "label-backups" / split.id / Path(name).with_suffix(".txt")


def _fmt(boxes):
    return [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]


def same_boxes(a, b, tol=2e-6):
    """Do two lists of (c, cx, cy, w, h) describe the same boxes, whatever their order?"""
    if len(a) != len(b):
        return False
    for p, q in zip(sorted(a), sorted(b)):
        if p[0] != q[0] or any(abs(u - v) > tol for u, v in zip(p[1:], q[1:])):
            return False
    return True


def read_current(proj, split, name):
    """The labels as the page shows them: (boxes, polys, keep, mtime of the file this picture is read from | None)."""
    return read_label(proj.ws.read_path(split, name))


def write_mtime(proj, split, name):
    """The token used to notice that the file a save would write was changed meanwhile."""
    return mtime_us(proj.ws.write_path(split, name))


def original_boxes(proj, split, name):
    """The labels before any edit made here."""
    if proj.ws.out:
        return read_label(split.label(name))[0]
    bk = backup_path(proj, split, name)
    if bk.exists():
        return read_label(bk)[0]
    if bk.with_suffix(".absent").exists():
        return []
    return read_label(split.label(name))[0]                  # no backup yet: nothing has been changed (a missing file reads as [])


def write_label(proj, split, name, boxes, expected=None, force=False):
    """Writes the boxes (polygon lines already in the file are kept), logs the change and updates the 'edited' mark. -> new mtime_us."""
    ws = proj.ws
    path = ws.write_path(split, name)
    boxes = _clean(boxes)
    with _lock:
        cur = mtime_us(path)
        if not force and cur != expected:
            raise Conflict("This label file was changed outside AllYolo after you opened it.")
        before, _, keep, _ = read_label(ws.read_path(split, name))
        orig = original_boxes(proj, split, name)
        if not ws.out:
            bk = backup_path(proj, split, name)
            if not bk.exists() and not bk.with_suffix(".absent").exists():
                bk.parent.mkdir(parents=True, exist_ok=True)
                if cur is not None:
                    shutil.copy2(path, bk)
                else:
                    bk.with_suffix(".absent").write_text("")
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = _fmt(boxes) + keep
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".txt", dir=str(path.parent))
        with os.fdopen(fd, "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        os.replace(tmp, path)
        _cache.pop(str(path), None)
        if not same_boxes(before, boxes):
            try:
                ws.edits_file.parent.mkdir(parents=True, exist_ok=True)
                with open(ws.edits_file, "a") as fo:
                    fo.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "image": name, "split": split.id,
                                         "before": _fmt(before), "after": _fmt(boxes)}) + "\n")
            except OSError:
                pass
        st = load_state(proj)
        k = key(split, name)
        if same_boxes(orig, boxes):
            st["edited"].pop(k, None)
        else:
            st["edited"][k] = int(time.time())
        save_state(proj, st)
        return mtime_us(path)


def has_backup(proj, split, name):
    if proj.ws.out:
        return proj.ws.write_path(split, name).exists()
    bk = backup_path(proj, split, name)
    return bk.exists() or bk.with_suffix(".absent").exists()


def revert_label(proj, split, name):
    """Puts the label file back as it was before the first edit. -> new mtime_us (None when the file is gone again)."""
    ws = proj.ws
    path = ws.write_path(split, name)
    with _lock:
        if ws.out:
            if not path.exists():
                raise LabelError("This label has not been changed, so there is nothing to undo.")
            path.unlink()
        else:
            bk = backup_path(proj, split, name)
            if bk.exists():
                shutil.copy2(bk, path)
            elif bk.with_suffix(".absent").exists():
                path.unlink(missing_ok=True)
            else:
                raise LabelError("This label has not been changed by AllYolo, so there is nothing to undo.")
        _cache.pop(str(path), None)
        st = load_state(proj)
        if st["edited"].pop(key(split, name), None) is not None:
            save_state(proj, st)
        return mtime_us(path)


# ------------------------------------------------------------------------------------------ classes
def write_classes(proj, names):
    """Replaces the class list. Only appending and renaming is allowed: removing or re-ordering would change what the label
    files mean. The data.yaml (copied once to data.yaml.allyolo-bak) or classes.txt is updated."""
    names = [str(n).strip() for n in names]
    if any(not n for n in names):
        raise LabelError("A class needs a name.")
    if len({n.lower() for n in names}) != len(names):
        raise LabelError("Two classes have the same name.")
    if len(names) < len(proj.names):
        raise LabelError("Classes cannot be removed, because the label files refer to them by number. Rename it instead.")
    with _lock:
        if proj.yaml is not None:
            d = yaml.safe_load(proj.yaml.read_text()) or {}
            bak = proj.yaml.with_name(proj.yaml.name + ".allyolo-bak")
            if not bak.exists():
                shutil.copy2(proj.yaml, bak)
            d["names"] = {i: n for i, n in enumerate(names)} if isinstance(d.get("names"), dict) else list(names)
            if "nc" in d or not d.get("names"):
                d["nc"] = len(names)
            tmp = proj.yaml.with_name(proj.yaml.name + ".tmp")
            tmp.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
            os.replace(tmp, proj.yaml)
            where = proj.yaml.name
        else:
            f = proj.home / "classes.txt"
            f.write_text("\n".join(names) + "\n")
            where = f.name
    proj.names, proj.names_from = names, where
    return names


# ------------------------------------------------------------------------------------------ review state
def _state_file(proj):
    return proj.ws.state_file


def load_state(proj):
    """{"reviewed": {key: time}, "edited": {key: time}, "dismissed": {...}}; keys are `split/name`."""
    try:
        d = json.loads(_state_file(proj).read_text())
    except (OSError, ValueError):
        d = {}
    if not isinstance(d, dict):
        d = {}
    for k in ("reviewed", "edited", "dismissed"):
        if not isinstance(d.get(k), dict):
            d[k] = {}
    flat = proj.ws.flat
    if flat:
        for k in ("reviewed", "edited"):
            d[k] = {(x if x.split("/", 1)[0] in proj.splits and "/" in x else f"{flat}/{x}"): v for x, v in d[k].items()}
    return d


def save_state(proj, d):
    f = _state_file(proj)
    f.parent.mkdir(parents=True, exist_ok=True)
    d = dict(d)
    flat = proj.ws.flat
    if flat:
        for k in ("reviewed", "edited"):
            d[k] = {(x[len(flat) + 1:] if x.startswith(flat + "/") else x): v for x, v in d[k].items()}
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=str(f.parent))
    with os.fdopen(fd, "w") as fh:
        json.dump(d, fh)
    os.replace(tmp, f)


def key(split, name):
    return f"{split.id}/{name}"


def set_reviewed(proj, split, name, value):
    with _lock:
        st = load_state(proj)
        if value:
            st["reviewed"][key(split, name)] = int(time.time())
        else:
            st["reviewed"].pop(key(split, name), None)
        save_state(proj, st)


def dismiss(proj, set_id, split, name, idx, undo=False):
    with _lock:
        st = load_state(proj)
        cur = set(st["dismissed"].setdefault(set_id, {}).get(key(split, name), []))
        cur = cur - set(idx) if undo else cur | set(idx)
        if cur:
            st["dismissed"][set_id][key(split, name)] = sorted(cur)
        else:
            st["dismissed"][set_id].pop(key(split, name), None)
        save_state(proj, st)
        return sorted(cur)


def listing(proj, split, suggest=None, queue=None, sort="file", include_all=False):
    """One row per image: [name, boxes (-1 = no label file), reviewed, disagreements, strongest disagreement 0..100, edited,
    priority, reasons ("a|b")]. `suggest`: a proposals.Suggestions or None. `queue`: a queues.Queue or None: only its pictures, in its
    order (`sort` = "priority": strongest first), the rest after them when `include_all`."""
    st = load_state(proj)
    reviewed, edited = st["reviewed"], st["edited"]
    rows, counts = {}, {}
    names = split.files()
    for name in names:
        boxes, _, _, mt = read_current(proj, split, name)
        for b in boxes:
            counts[b[0]] = counts.get(b[0], 0) + 1
        d = s = 0
        if suggest is not None:
            d, s = suggest.disagreements(split, name, boxes)
        k = key(split, name)
        q = queue.info.get(name) if queue else None
        rows[name] = [name, len(boxes) if mt is not None else -1, 1 if k in reviewed else 0, d, s, 1 if k in edited else 0,
                      q[0] if q else 0, "|".join(q[1]) if q else ""]
    if queue:
        order = [n for n in queue.order if n in rows]
        if sort == "priority":
            order.sort(key=lambda n: -queue.info[n][0])
        if include_all:
            order += [n for n in names if n not in queue.info]
    else:
        order = names
    return {"split": split.id, "items": [rows[n] for n in order], "class_counts": {str(k): v for k, v in sorted(counts.items())}}


# ------------------------------------------------------------------------------------------ export
def export_dataset(proj, mode="full"):
    """An upload-ready copy of the dataset with the edited labels, in the usual layout: <root>/<split>/images + labels, and a data.yaml.
    Pictures are hard-linked (no extra disk space), the dataset itself is not touched. mode: 'full' = every picture,
    'edited' = only those whose boxes were changed. -> {path, images, edited}."""
    if mode not in ("full", "edited"):
        raise LabelError("mode is 'full' or 'edited'.")
    ws = proj.ws
    root = ws.export_root / f"export_{mode}"
    if mode == "edited" and root.exists():
        shutil.rmtree(root)                                    # our own folder, rebuilt from scratch
    st = load_state(proj)
    n_img = n_edit = 0
    dirs = {}
    for sp in proj.splits.values():
        top = sp.images.parent.name if sp.layout == "yolo" else sp.id
        if top in dirs.values():
            top = sp.id
        dirs[sp.id] = top
        di, dl = root / top / "images", root / top / "labels"
        for name in sp.files():
            k = key(sp, name)
            if mode == "edited" and k not in st["edited"]:
                continue
            dst = di / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                try:
                    os.link(sp.image(name), dst)
                except OSError:
                    shutil.copy2(sp.image(name), dst)
            out = dl / Path(name).with_suffix(".txt")
            out.parent.mkdir(parents=True, exist_ok=True)
            src = ws.read_path(sp, name)
            if src.exists():
                shutil.copyfile(src, out)
            else:
                out.write_text("")
            n_img += 1
            n_edit += 1 if k in st["edited"] else 0
    if proj.yaml is not None and proj.yaml.is_file():
        shutil.copyfile(proj.yaml, root / proj.yaml.name)
    elif proj.names:
        d = {"path": ".", "names": list(proj.names), "nc": len(proj.names)}
        for sid, top in dirs.items():
            d[{"all": "train"}.get(sid, sid)] = f"{top}/images"
        (root / "data.yaml").write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    for extra in ("README.roboflow.txt", "README.dataset.txt"):
        if (proj.home / extra).is_file():
            shutil.copyfile(proj.home / extra, root / extra)
    (root / "EXPORT_INFO.txt").write_text(
        f"exported {time.strftime('%Y-%m-%d %H:%M:%S')}\nsource dataset: {proj.home}\nlabels from: {ws.out or 'the dataset (edited in place)'}\n"
        f"mode: {mode}\nimages: {n_img}\nedited images: {n_edit}\n")
    return {"path": str(root), "images": n_img, "edited": n_edit, "mode": mode}
