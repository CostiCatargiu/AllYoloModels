"""Unit tests that need no GPU and no model repositories:  pytest -q tests"""
import json
from pathlib import Path

import numpy as np
import pytest

from allyolo.backends.repo_backend import RepoBackend, render
from allyolo.catalog import Catalog
from allyolo.config import Config
from allyolo.data import resolve
from allyolo.parsers import parse_results_csv, parse_results_txt_v7, parse_val_table, yolo_txt_to_preds

V5_LOG = """val: Scanning /data/test/labels.cache... 128 images
                 Class     Images  Instances          P          R      mAP50   mAP50-95: 100%|██████████| 4/4 [00:03<00:00]\r
                 Class     Images  Instances          P          R      mAP50   mAP50-95: 100%|██████████| 4/4 [00:04<00:00]
                   all        128        929      0.709      0.634      0.713      0.475
                person        128        254      0.809      0.669      0.787      0.514
          traffic light        128         14      0.611      0.214      0.357      0.183
Speed: 0.2ms pre-process, 9.3ms inference, 1.4ms NMS per image at shape (32, 3, 640, 640)
Results saved to runs/val/exp
"""

V7_LOG = """               Class      Images      Labels           P           R      mAP@.5  mAP@.5:.95: 100%|█| 157/157
                 all        5000       36335       0.726       0.637       0.691       0.497
              knife         410         598       0.701       0.602       0.655       0.401
Speed: 8.5/1.1/9.6 ms inference/NMS/total per 640x640 image at batch-size 32
"""


def test_parse_v5_table():
    m = parse_val_table(V5_LOG)
    assert m["mAP50_95"] == pytest.approx(0.475) and m["images"] == 128
    assert set(m["per_class"]) == {"person", "traffic light"}
    assert m["per_class"]["traffic light"]["instances"] == 14
    assert m["speed_ms"] == {"preprocess": 0.2, "inference": 9.3, "postprocess": 1.4}


def test_parse_v7_table():
    m = parse_val_table(V7_LOG)
    assert m["mAP50"] == pytest.approx(0.691) and m["per_class"]["knife"]["mAP50_95"] == pytest.approx(0.401)
    assert m["speed_ms"]["total"] == 9.6


def test_parse_no_table():
    assert parse_val_table("nothing here\n") is None


def test_results_csv_best_epoch(tmp_path):
    f = tmp_path / "results.csv"
    f.write_text("               epoch,   metrics/precision,      metrics/recall,     metrics/mAP_0.5,metrics/mAP_0.5:0.95\n"
                 "                   0,        0.5,   0.4,  0.30, 0.10\n"
                 "                   1,        0.6,   0.5,  0.50, 0.30\n"
                 "                   2,        0.6,   0.5,  0.52, 0.28\n")
    m = parse_results_csv(f)
    assert m["best_epoch"] == 1 and m["mAP50_95"] == pytest.approx(0.30) and m["epochs_run"] == 3


def test_results_txt_v7(tmp_path):
    f = tmp_path / "results.txt"
    f.write_text("     0/299     10.2G   0.05   0.02   0.01   0.08   120   640   0.40   0.30   0.25   0.10   0.04   0.02   0.01\n"
                 "     1/299     10.2G   0.04   0.02   0.01   0.07   120   640   0.60   0.50   0.55   0.35   0.03   0.02   0.01\n")
    m = parse_results_txt_v7(f)
    assert m["best_epoch"] == 1 and m["mAP50"] == pytest.approx(0.55)


def test_render_drops_missing():
    t = ["{python}", "val.py", ["--data", "{data}"], ["--cfg", "{cfg}"], ["--weights", "{weights}"], "--img-size", "{imgsz}", "{imgsz}"]
    out = render(t, {"python": "py", "data": "d.yaml", "cfg": None, "weights": "", "imgsz": 640})
    assert out == ["py", "val.py", "--data", "d.yaml", "--weights", "", "--img-size", "640", "640"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    for s in ("train", "valid", "test"):
        (ds / s / "images").mkdir(parents=True)
        (ds / s / "labels").mkdir(parents=True)
        (ds / s / "images" / "a.jpg").write_bytes(b"x")
    (ds / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnc: 1\nnames: ['knife']\n")
    (tmp_path / "allyolo.yaml").write_text(f"datasets:\n  knives: {ds}\n")
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    return tmp_path


def test_dataset_resolve_roboflow_paths(project):
    cfg = Config()
    out = project / "run"
    out.mkdir()
    path, name, info = resolve(cfg, "knives", out)
    assert name == "knives" and info["splits"]["test"]["exists"] and info["splits"]["val"]["images"] == 1
    import yaml
    d = yaml.safe_load(path.read_text())
    assert Path(d["test"]).is_absolute() and Path(d["test"]).exists()
    assert (project / "ds" / "data.yaml").read_text().startswith("train: ../train")   # original untouched


def test_catalog_names(project):
    cat = Catalog(Config())
    assert cat.get("yolov12x")["name"] == "yolo12x"
    assert cat.get("YOLO11n")["family"] == "yolo11"
    assert cat.get("yolov9c")["name"] == "yolov9-c"
    assert cat.get("yolov7-w6")["train_script"] == "train_aux.py"
    assert cat.get("yolov7")["train_script"] == "train.py"
    assert cat.get("yolo12x.pt")["name"] == "yolo12x"
    assert cat.get("nonsense") is None
    with pytest.raises(SystemExit):
        cat.require("yolo27s")       # planned


def test_yolov7_foreign_cache_moved(project):
    cfg = Config()
    _, _, info = resolve(cfg, "knives")
    cache = project / "ds" / "test" / "labels.cache"
    np.save(str(cache) + ".npy", {"version": "x"})
    Path(str(cache) + ".npy").rename(cache)

    class J:
        data_info = info
    RepoBackend._move_foreign_caches(J)
    assert not cache.exists() and list(cache.parent.glob("labels.cache.moved-*"))


def test_txt_to_preds(tmp_path):
    from PIL import Image
    src = tmp_path / "imgs"
    src.mkdir()
    Image.new("RGB", (200, 100)).save(src / "a.jpg")
    Image.new("RGB", (200, 100)).save(src / "b.jpg")
    lab = tmp_path / "labels"
    lab.mkdir()
    (lab / "a.txt").write_text("0 0.5 0.5 0.2 0.4 0.9\n")
    n = yolo_txt_to_preds(lab, src, tmp_path / "p.jsonl")
    recs = [json.loads(l) for l in open(tmp_path / "p.jsonl")]
    assert n == 2 and recs[0]["preds"][0] == [0, 0.9, 80.0, 30.0, 120.0, 70.0] and recs[1]["preds"] == []


# ---------------------------------------------------------------- live view / overlay
def _ov():
    import importlib.util
    spec = importlib.util.spec_from_file_location("overlay", Path(__file__).resolve().parent.parent / "allyolo" / "runners" / "overlay.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_overlay_resolve_classes():
    ov = _ov()
    names = {0: "knife", 1: "long_gun", 2: "pistol"}
    assert ov.resolve_classes(["Knife", "2"], names) == [0, 2]
    assert ov.resolve_classes(["knife,pistol"], names) == [0, 2]
    assert ov.resolve_classes(None, names) is None
    try:
        ov.resolve_classes(["gun"], names)
        assert False
    except ValueError as e:
        assert "knife" in str(e)


def test_overlay_view_counts_and_saves(tmp_path):
    import numpy as np
    ov = _ov()
    names = {0: "a", 1: "b"}
    opts = ov.Options({"save": True, "count": ["all"]})
    v = ov.View(opts, names, "m", "CPU", "x.mp4", tmp_path, total=3)
    img = np.zeros((360, 640, 3), np.uint8)
    for _ in range(3):
        assert v.frame(img, [(0, 0.9, 10, 10, 100, 100), (1, 0.5, 50, 50, 90, 90)], 10.0)
    v.close()
    s = v.summary()
    assert s["frames"] == 3 and s["avg_fps"] == 100.0
    assert (tmp_path / "x.mp4").exists()
