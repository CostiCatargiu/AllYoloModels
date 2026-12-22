"""Datasets page > Details tab: the details worked out from a scan, and the request the page makes."""
import time

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from allyolo import dsdetails as DD  # noqa: E402
from allyolo import dsinspect as DI  # noqa: E402
from allyolo.config import Config  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    return Config(root=tmp_path / "home")


def _pic(p, w, h, color):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), color).save(p)


def _ds(root):
    """1280x640 pictures: a (cat 128x64 + dog), b (cat), c (nothing), d without a label file; val: e (dog)."""
    labels = {"train": {"a": "0 0.5 0.5 0.1 0.1\n1 0.05 0.5 0.1 0.2\n", "b": "0 0.5 0.5 0.01 0.02\n", "c": "", "d": None}, "val": {"e": "1 0.9 0.9 0.1 0.1\n"}}
    for sp, files in labels.items():
        (root / sp / "labels").mkdir(parents=True)
        for k, (n, t) in enumerate(files.items()):
            _pic(root / sp / "images" / f"{n}.{'png' if n == 'b' else 'jpg'}", 1280, 640, (k * 50, 10, 90 if sp == "val" else 0))
            if t is not None:
                (root / sp / "labels" / f"{n}.txt").write_text(t)
    (root / "data.yaml").write_text(f"path: {root}\ntrain: train/images\nval: val/images\nnames: [cat, dog, bird]\n")
    return root / "data.yaml"


def test_details_of_a_detection_dataset(cfg, tmp_path):
    y = _ds(tmp_path / "ds")
    d = DD.details(DI.Source(cfg, str(y)), DI.scan(cfg, str(y)), 640)
    cat, dog, bird = d["classes"]
    assert (cat["objects"], cat["images"], cat["by_split"]) == (2, 2, {"train": 2, "val": 0})
    assert (dog["objects"], dog["by_split"], bird["objects"]) == (2, {"train": 1, "val": 1}, 0)
    # cat: 128x64 px (side 90.5) and 12.8x12.8 px; at 640 the pictures shrink to half
    assert cat["side"][1] == pytest.approx((90.5 + 12.8) / 2, abs=0.1) and cat["fit"] == pytest.approx(25.8, abs=0.1)
    assert cat["coco"] == [1, 1, 0] and cat["fit_small"] == [1, 1, 1]
    assert dog["edge"] == 0.5                                     # only the one at x = 0 touches the border
    assert d["background"] == 2 and d["per_picture"]["most"]["n"] == "a.jpg" and d["per_picture"]["mean"] == pytest.approx(1.33)
    assert {f["ext"]: f["n"] for f in d["files"]["formats"]} == {"jpg": 4, "png": 1}
    assert d["files"]["bytes"] == sum(f.stat().st_size for f in (tmp_path / "ds").rglob("*") if f.suffix in (".jpg", ".png"))
    assert d["resolution"]["orientation"] == {"landscape": 5, "portrait": 0, "square": 0}
    assert sum(d["heat"]["all"]) == 4 and sum(d["heat"]["classes"]["0"]) == 2
    assert d["pairs"]["ids"] == [0, 1] and d["pairs"]["counts"] == [[2, 1], [1, 2]]
    text = " ".join(f["text"] for f in d["findings"])
    assert "bird" in text and "no test split" in text
    # twice the training size, twice the object
    big = DD.details(DI.Source(cfg, str(y)), DI.scan(cfg, str(y)), 1280)
    assert big["classes"][0]["fit"] == pytest.approx(2 * cat["fit"], abs=0.2) and big["classes"][0]["fit_small"] == [0, 1, 1]


def test_details_survive_broken_files_and_empty_sets(cfg, tmp_path):
    root = tmp_path / "bad"
    y = _ds(root)
    (root / "train/images/x.jpg").write_bytes(b"nope")
    (root / "train/labels/x.txt").write_text("0 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.2 0.2\n1 0.5 0.5 0 0\nnonsense\n")
    d = DD.details(DI.Source(cfg, str(y)), DI.scan(cfg, str(y)))
    assert d["findings"][0]["level"] == "error" and any(not c["known"] for c in d["classes"])
    assert d["classes"][0]["objects"] == 3 and d["classes"][0]["fit_n"] == 2      # no size for the damaged picture
    for f in root.rglob("labels/*.txt"):
        f.write_text("")
    d = DD.details(DI.Source(cfg, str(y)), DI.scan(cfg, str(y), force=True))
    assert d["objects"] == 0 and d["heat"] is None and d["fit"] is None and d["pairs"] is None


def test_details_of_a_classification_folder(cfg, tmp_path):
    for sp, n in (("train", 3), ("val", 1)):
        for c in ("ant", "bee"):
            for i in range(n):
                _pic(tmp_path / "cls" / sp / c / f"{i}.jpg", 40, 60, (i * 40, 80 if c == "ant" else 0, 200 if sp == "val" else 0))
    d = DD.details(DI.Source(cfg, str(tmp_path / "cls")), DI.scan(cfg, str(tmp_path / "cls")))
    assert [(c["name"], c["objects"], c["share"]) for c in d["classes"]] == [("ant", 4, 0.5), ("bee", 4, 0.5)]
    assert d["heat"] is None and d["resolution"]["orientation"]["portrait"] == 8


def test_web_details(cfg, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from allyolo.catalog import Catalog
    from allyolo.web.app import create_app
    y = str(_ds(tmp_path / "ds"))
    with TestClient(create_app(cfg, Catalog(cfg))) as c:
        assert c.get("/api/mydata/details", params={"ref": y}).status_code == 409      # not read yet
        c.post("/api/mydata/scan", json={"ref": y})
        for _ in range(100):
            if c.get("/api/mydata/scan", params={"ref": y}).json()["state"] == "done":
                break
            time.sleep(0.05)
        r = c.get("/api/mydata/details", params={"ref": y, "imgsz": 320}).json()
        assert r["imgsz"] == 320 and r["objects"] == 4
        assert c.get("/api/mydata/details", params={"ref": str(tmp_path / "gone")}).status_code == 404
