"""My datasets: the scan (counts and health check), the picture browser and the export. The dataset is never changed."""
import hashlib
import json
import time
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from allyolo import dsinspect as DI  # noqa: E402
from allyolo.config import Config  # noqa: E402


def _pic(p, w=64, h=48, color=(10, 20, 30)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), color).save(p)


def _det(root):
    """train: 4 pictures (one broken line, one unknown class, one duplicate box, one without labels) + a copy of a val
    picture; val: 2 pictures; a label file without picture; a damaged picture."""
    for i in range(4):
        _pic(root / "train/images" / f"t{i}.jpg", color=(i * 40, 0, 0))
    _pic(root / "valid/images/v0.jpg", color=(0, 200, 0))
    _pic(root / "valid/images/v1.jpg", color=(0, 0, 200))
    _pic(root / "train/images/copy.jpg", color=(0, 200, 0))
    (root / "train/images/bad.jpg").write_bytes(b"not a picture")
    L = root / "train/labels"
    L.mkdir(parents=True)
    (L / "t0.txt").write_text("0 0.5 0.5 0.2 0.2\nnonsense\n")
    (L / "t1.txt").write_text("7 0.5 0.5 0.2 0.2\n")
    (L / "t2.txt").write_text("1 0.5 0.5 0.4 0.4\n1 0.5 0.5 0.4 0.4\n0 0.95 0.5 0.3 0.2\n")
    (L / "copy.txt").write_text("1 0.3 0.3 0.1 0.1\n")
    (L / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    V = root / "valid/labels"
    V.mkdir(parents=True)
    (V / "v0.txt").write_text("1 0.3 0.3 0.1 0.1\n")
    (V / "v1.txt").write_text("2 0.5 0.5 0.5 0.5\n")
    (root / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\nnames: [cat, dog, bird]\n")
    return root / "data.yaml"


def _digest(root):
    h = hashlib.sha1()
    for f in sorted(Path(root).rglob("*")):
        if f.is_file():
            h.update(str(f).encode() + f.read_bytes())
    return h.hexdigest()


@pytest.fixture()
def cfg(tmp_path):
    return Config(root=tmp_path / "home")


def test_scan_counts_and_issues(cfg, tmp_path):
    y = _det(tmp_path / "ds")
    before = _digest(tmp_path / "ds")
    out = DI.scan(cfg, str(y))
    s = out["summary"]
    assert s["task"] == "detect" and s["names"] == ["cat", "dog", "bird"]
    sp = {x["id"]: x for x in s["splits"]}
    assert sp["train"]["images"] == 6 and sp["val"]["images"] == 2 and sp["train"]["unreadable"] == 1
    codes = {i["code"]: i["count"] for i in s["issues"]}
    assert codes["unreadable"] == 1 and codes["bad-line"] == 1 and codes["bad-class"] == 1
    assert codes["dup-box"] == 1 and codes["outside"] == 1 and codes["leak"] == 2 and codes["orphan"] == 1
    assert codes["no-label"] == 2                      # t3 and the damaged picture
    assert s["issues"][0]["severity"] == "error"
    unknown = [c for c in s["classes"] if not c["known"]]
    assert unknown and unknown[0]["boxes"]["train"] == 1
    assert _digest(tmp_path / "ds") == before          # the scan only reads
    # cached until something changes
    assert DI.load_cached(cfg, DI.Source(cfg, str(y)), DI.Source(cfg, str(y)).signature()) is not None
    time.sleep(0.01)
    (tmp_path / "ds/train/labels/t3.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    assert DI.load_cached(cfg, DI.Source(cfg, str(y)), DI.Source(cfg, str(y)).signature()) is None


def test_pictures_filters(cfg, tmp_path):
    y = _det(tmp_path / "ds")
    out = DI.scan(cfg, str(y))
    assert DI.pictures(out)["total"] == 8
    assert {r["n"] for r in DI.pictures(out, issue="leak")["items"]} == {"copy.jpg", "v0.jpg"}
    assert {r["n"] for r in DI.pictures(out, cls="2")["items"]} == {"v1.jpg"}
    assert DI.pictures(out, split="val")["total"] == 2
    assert DI.pictures(out, sort="boxes")["items"][0]["n"] == "t2.jpg"
    d = DI.picture(cfg, str(y), "train", "t2.jpg")
    assert len(d["boxes"]) == 3 and "dup-box" in d["issues"]
    with pytest.raises(ValueError):
        DI.picture(cfg, str(y), "train", "../../data.yaml")
    assert DI.thumb(cfg, str(y), "train", "t0.jpg", 32)[:2] == b"\xff\xd8"


def test_export_renames_merges_drops_and_cleans(cfg, tmp_path):
    y = _det(tmp_path / "ds")
    before = _digest(tmp_path / "ds")
    info = DI.export(cfg, {"ref": str(y), "out": "pets", "classes": {"0": "pet", "1": "pet", "2": ""},
                           "skip": ["unreadable", "dup-image", "leak"], "clip": True, "dedupe": True, "drop_bad": True,
                           "backgrounds": True, "split": {"mode": "keep"}, "link": "hardlink"})
    out = DI.exports_dir(cfg) / "pets"
    assert info["names"] == ["pet"]
    assert (out / "data.yaml").exists() and "pet" in (out / "data.yaml").read_text()
    assert info["left_out"].get("unreadable") == 1 and info["left_out"].get("leak") == 1
    t0 = (out / "train/labels/t0.txt").read_text().split("\n")
    assert t0[0].startswith("0 ") and "nonsense" not in "".join(t0)
    t2 = [l for l in (out / "train/labels/t2.txt").read_text().splitlines() if l]
    assert len(t2) == 2                                   # duplicate removed, the outside box clipped
    x, w = float(t2[1].split()[1]), float(t2[1].split()[3])
    assert x + w / 2 <= 1.0 + 1e-6
    assert (out / "val/labels/v1.txt").read_text() == ""  # its only class was dropped: a background picture
    assert not (out / "val/images/v0.jpg").exists()       # the val copy of a training picture is left out
    assert _digest(tmp_path / "ds") == before
    assert DI.list_exports(cfg)[0]["title"] == "pets"
    with pytest.raises(SystemExit):
        DI.export(cfg, {"ref": str(y), "out": "pets", "classes": {}})
    DI.delete_export(cfg, "pets")
    assert not out.exists()


def test_export_resplit_is_reproducible(cfg, tmp_path):
    y = _det(tmp_path / "ds")
    spec = {"ref": str(y), "classes": {}, "skip": ["unreadable"], "drop_bad": True, "split": {"mode": "resplit", "train": 0.5, "val": 0.25, "test": 0.25, "seed": 3}}
    a = DI.export(cfg, dict(spec, out="a"))
    b = DI.export(cfg, dict(spec, out="b"))
    assert a["pictures"] == b["pictures"] and sum(a["pictures"].values()) == 7
    la = sorted(p.name for p in (DI.exports_dir(cfg) / "a/test/images").iterdir())
    lb = sorted(p.name for p in (DI.exports_dir(cfg) / "b/test/images").iterdir())
    assert la == lb


def test_classification_dataset(cfg, tmp_path):
    root = tmp_path / "cls"
    for sp in ("train", "val"):
        for c in ("ants", "bees", "wasps"):
            for i in range(3):
                _pic(root / sp / c / f"{c}{i}.png", color=(i, len(c), 9 if sp == "val" else 1))
    _pic(root / "val/moths/m.png")
    s = DI.scan(cfg, str(root))["summary"]
    assert s["task"] == "classify" and s["names"][:3] == ["ants", "bees", "wasps"]
    assert {i["code"] for i in s["issues"]} >= {"unknown-class"}
    info = DI.export(cfg, {"ref": str(root), "out": "insects", "classes": {"ants": "", "bees": "flying", "wasps": "flying", "moths": "flying"},
                           "split": {"mode": "keep"}, "link": "copy"})
    out = DI.exports_dir(cfg) / "insects"
    assert info["names"] == ["flying"]
    assert len(list((out / "train/flying").iterdir())) == 6 and not (out / "train/ants").exists()


def test_api(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from allyolo.catalog import Catalog
    from allyolo.web.app import create_app
    y = _det(tmp_path / "ds")
    (tmp_path / "allyolo.yaml").write_text(f"datasets:\n  pets: {y}\n")
    cfg = Config(root=tmp_path)
    c = TestClient(create_app(cfg, Catalog(cfg)))
    lst = c.get("/api/mydata").json()
    assert any(x["ref"] == "pets" and x["kind"] == "own" for x in lst)
    assert c.get("/api/mydata/pictures", params={"ref": "pets"}).status_code == 409      # not read yet
    c.post("/api/mydata/scan", json={"ref": "pets"})
    for _ in range(100):
        st = c.get("/api/mydata/scan", params={"ref": "pets"}).json()
        if st["state"] != "running":
            break
        time.sleep(0.05)
    assert st["state"] == "done" and st["summary"]["images"] == 8
    r = c.get("/api/mydata/pictures", params={"ref": "pets", "issue": "bad-line"}).json()
    assert r["total"] == 1 and r["items"][0]["n"] == "t0.jpg"
    assert c.get("/api/mydata/image", params={"ref": "pets", "split": "train", "name": "t0.jpg", "w": 32}).headers["content-type"] == "image/jpeg"
    assert c.get("/api/mydata/image", params={"ref": "pets", "split": "train", "name": "../labels/t0.txt"}).status_code == 404
    assert c.get("/api/mydata/picture", params={"ref": "pets", "split": "val", "name": "v1.jpg"}).json()["boxes"][0][0] == 2
    assert c.post("/api/installs", json={"kind": "dsexport", "ref": "pets", "out": ""}).status_code == 400
    lst = c.get("/api/mydata").json()
    assert next(x for x in lst if x["ref"] == "pets")["last"]["errors"] >= 3
    json.dumps(lst)


def _skew(root):
    """100 pictures: 60 cats, 30 dogs, 10 birds (one class each)."""
    k = 0
    for cl, n in ((0, 60), (1, 30), (2, 10)):
        for i in range(n):
            _pic(root / "train/images" / f"p{k}.jpg", color=(k % 250, cl * 80, 0))
            (root / "train/labels").mkdir(parents=True, exist_ok=True)
            (root / "train/labels" / f"p{k}.txt").write_text(f"{cl} 0.5 0.5 0.3 0.3\n")
            k += 1
    (root / "data.yaml").write_text("train: ../train/images\nnames: [cat, dog, bird]\n")
    return root / "data.yaml"


def _read_counts(out):
    import yaml
    res = {}
    for sp in ("train", "val", "test"):
        d = out / sp / "labels"
        res[sp] = {}
        if d.is_dir():
            for f in d.glob("*.txt"):
                c = int(f.read_text().split()[0])
                res[sp][c] = res[sp].get(c, 0) + 1
    return res


def test_export_random_sample_with_split(cfg, tmp_path):
    y = _skew(tmp_path / "ds")
    before = _digest(tmp_path / "ds")
    spec = {"ref": str(y), "out": "small", "sample": {"n": 30, "seed": 1, "balanced": True, "min_per_class": 5},
            "split": {"mode": "resplit", "train": 0.7, "val": 0.2, "test": 0.1, "seed": 1, "stratify": True}, "skip": ["unreadable"], "link": "copy"}
    info = DI.export(cfg, spec)
    assert sum(info["pictures"].values()) == 30 and info["left_out"]["not in the random sample"] == 70
    c = _read_counts(DI.exports_dir(cfg) / "small")
    tot = {k: sum(c[s].get(k, 0) for s in c) for k in (0, 1, 2)}
    assert tot[2] >= 5 and tot[1] >= 5 and tot[0] >= 5                     # every class kept in the sample
    assert info["pictures"]["train"] in range(19, 24) and info["pictures"]["val"] in range(5, 8) and info["pictures"]["test"] in range(2, 5)
    assert c["val"].get(0) and c["val"].get(1) and c["test"].get(0)       # stratified: the big classes reach val and test
    assert _digest(tmp_path / "ds") == before                              # the original is untouched
    # same seed, same sample
    spec2 = dict(spec, out="small2")
    DI.export(cfg, spec2)
    a = sorted(p.name for p in (DI.exports_dir(cfg) / "small" / "train" / "images").iterdir())
    b = sorted(p.name for p in (DI.exports_dir(cfg) / "small2" / "train" / "images").iterdir())
    assert a == b
    # a percent instead of a number; another seed picks other pictures
    info3 = DI.export(cfg, dict(spec, out="small3", sample={"percent": 10, "seed": 2, "balanced": False}))
    assert sum(info3["pictures"].values()) == 10
