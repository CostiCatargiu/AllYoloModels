"""Dataset handling: every run gets its own resolved copy of data.yaml (absolute paths), the original is never edited."""
import hashlib
import re
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _find(x, base, ydir):
    x = str(x)
    p = Path(x).expanduser()
    if p.is_absolute():
        return p
    stripped = x
    while stripped.startswith("../") or stripped.startswith("./"):
        stripped = stripped.split("/", 1)[1]
    for c in (base / x, ydir / x, base / stripped, ydir / stripped):
        if c.exists():
            return c.resolve()
    # nothing there: name the folder the dataset itself would hold (Roboflow writes ../valid/images for <dataset>/valid/images)
    return (ydir / stripped).resolve() if stripped != x else (base / x).resolve()


def count_images(p):
    p = Path(p)
    if p.is_file() and p.suffix == ".txt":
        return sum(1 for l in p.read_text().splitlines() if l.strip())
    if p.is_dir():
        d = p / "images" if (p / "images").is_dir() else p
        return sum(1 for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
    return 0


BUILTIN = re.compile(r"^(coco8|coco128|coco)(-seg|-pose)?\.yaml$")
# Ultralytics' classification examples, given by name (no .yaml): downloaded by Ultralytics into its datasets folder
CLS_BUILTIN = re.compile(r"^(mnist160|mnist|imagenette160|imagenette320|imagenette|imagewoof160|imagewoof320|imagewoof|imagenet10|"
                         r"imagenet100|cifar10|cifar100|fashion-mnist|caltech101|caltech256)$")
CLS_VAL = ("val", "valid", "validation", "test")


def is_cls_root(p):
    """A classification dataset folder: train/ with one sub-folder per class (and no data.yaml)."""
    p = Path(p)
    tr = p / "train"
    return p.is_dir() and not (p / "data.yaml").exists() and tr.is_dir() and any(x.is_dir() for x in tr.iterdir())


def cls_info(root, name=None):
    """Classes and picture counts of a classification dataset folder. Its validation split is val/ (or valid/,
    validation/), else test/, as Ultralytics does."""
    root = Path(root)
    names = sorted(x.name for x in (root / "train").iterdir() if x.is_dir())
    splits = {}
    for k, cands in (("train", ("train",)), ("val", CLS_VAL), ("test", ("test",))):
        d = next((root / c for c in cands if (root / c).is_dir()), None)
        if d is not None:
            n = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
            splits[k] = {"path": str(d), "images": n, "exists": True}
    return {"name": name or root.name, "source": str(root), "sha1": hashlib.sha1(str(root).encode()).hexdigest()[:12], "nc": len(names),
            "names": names, "splits": splits, "task": "classify"}


def is_builtin(cfg, ref):
    """An Ultralytics example dataset (coco8.yaml, coco8-seg.yaml, ...) that Ultralytics downloads by itself, unless the
    name is one of the project's datasets or a file that exists."""
    ref = str(ref or "")
    return bool(BUILTIN.match(ref) or CLS_BUILTIN.match(ref)) and ref not in cfg.datasets() and not Path(ref).expanduser().exists()


def resolve(cfg, ref, out_dir=None):
    """-> (resolved_yaml_path, dataset_name, info dict). Writes <out_dir>/data.yaml when out_dir is given."""
    src, name = cfg.dataset_path(ref)
    if src.is_dir():                                  # a classification dataset: the folder itself, nothing to rewrite
        return src, name, cls_info(src, name)
    d = yaml.safe_load(src.read_text()) or {}
    base = Path(d.get("path") or src.parent).expanduser()
    if not base.is_absolute():
        base = (src.parent / base).resolve()
    out = {k: v for k, v in d.items() if k not in ("roboflow",)}
    out["path"] = str(base)
    splits = {}
    for k in ("train", "val", "test"):
        v = d.get(k)
        if not v:
            continue
        vals = v if isinstance(v, list) else [v]
        res = [_find(x, base, src.parent) for x in vals]
        out[k] = [str(r) for r in res] if isinstance(v, list) else str(res[0])
        splits[k] = {"path": out[k], "images": sum(count_images(r) for r in res), "exists": all(r.exists() for r in res)}
    names = d.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    info = {"name": name, "source": str(src), "sha1": hashlib.sha1(src.read_bytes()).hexdigest()[:12],
            "nc": d.get("nc", len(names or [])), "names": names, "splits": splits}
    path = src
    if out_dir is not None:
        path = Path(out_dir) / "data.yaml"
        path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    return path, name, info


def has_val(info):
    v = info["splits"].get("val")
    return bool(v and v["exists"] and v["images"] > 0)


def list_images(p):
    """Every picture of a split: a folder (or its images/ subfolder) or a .txt list of paths."""
    p = Path(p)
    if p.is_file() and p.suffix == ".txt":
        out = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                q = Path(line)
                out.append(q if q.is_absolute() else (p.parent / q).resolve())
        return out
    if p.is_dir():
        d = p / "images" if (p / "images").is_dir() else p
        return sorted(f for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
    return []


def holdout(data_yaml, info, frac, seed=0):
    """No validation pictures: set aside `frac` of the training pictures (a fixed random pick) as validation, through
    picture lists next to data_yaml (train.txt, val.txt). The dataset itself is not changed. -> the updated info."""
    import random
    tr = info["splits"].get("train")
    if not tr or not tr["exists"]:
        raise SystemExit(f"dataset '{info['name']}' has no training pictures ({(tr or {}).get('path', 'no train split')})")
    paths = tr["path"] if isinstance(tr["path"], list) else [tr["path"]]
    imgs = [str(f) for x in paths for f in list_images(x)]
    if len(imgs) < 2:
        raise SystemExit(f"dataset '{info['name']}' has {len(imgs)} training picture(s): too few to set some aside for validation")
    random.Random(seed).shuffle(imgs)
    k = min(len(imgs) - 1, max(1, round(len(imgs) * float(frac))))
    val, train = sorted(imgs[:k]), sorted(imgs[k:])
    out = Path(data_yaml).parent
    (out / "train.txt").write_text("\n".join(train) + "\n")
    (out / "val.txt").write_text("\n".join(val) + "\n")
    d = yaml.safe_load(Path(data_yaml).read_text()) or {}
    d["train"], d["val"] = str(out / "train.txt"), str(out / "val.txt")
    if not (info["splits"].get("test") or {}).get("exists"):
        d.pop("test", None)
    Path(data_yaml).write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    info = dict(info, holdout={"fraction": float(frac), "seed": seed, "val": len(val), "train": len(train)})
    info["splits"] = {k2: v for k2, v in info["splits"].items() if k2 != "test" or v.get("exists")}
    info["splits"]["train"] = {"path": d["train"], "images": len(train), "exists": True}
    info["splits"]["val"] = {"path": d["val"], "images": len(val), "exists": True}
    return info


def check_split(info, split):
    s = info["splits"].get(split)
    if not s:
        have = ", ".join(info["splits"]) or "none"
        raise SystemExit(f"dataset '{info['name']}' has no '{split}' split in its data.yaml (has: {have})")
    if not s["exists"]:
        raise SystemExit(f"the '{split}' split path does not exist: {s['path']}")
