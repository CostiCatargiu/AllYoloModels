"""Datasets page: the benchmark dataset catalog, the markers, the API and the benchmark summaries (nothing is downloaded)."""
import json

import pytest

from allyolo import benchmarks as B
from allyolo.catalog import Catalog
from allyolo.config import Config


@pytest.fixture()
def cfg(tmp_path):
    return Config(root=tmp_path)


def test_catalog_is_consistent():
    ids = [d["id"] for d in B.DATASETS]
    assert len(ids) == len(set(ids))
    for d in B.DATASETS:
        assert d["group"] in B.GROUPS, d["id"]
        assert d["task"] in ("detect", "segment", "pose", "classify"), d["id"]
        assert d["how"] in ("coco-val", "voc", "zip", "ultralytics", "import"), d["id"]
        assert d["gb"] > 0 and d["title"] and d["note"]
    assert {"coco-val2017", "imagenet-val", "voc", "cifar10"} <= set(ids)


def test_voc_labels_are_converted_like_the_voc_evaluation():
    xml = b"""<annotation><size><width>500</width><height>400</height><depth>3</depth></size>
      <object><name>dog</name><difficult>0</difficult><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>250</xmax><ymax>200</ymax></bndbox></object>
      <object><name>person</name><difficult>1</difficult><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>60</xmax><ymax>90</ymax></bndbox></object>
      <object><name>unicorn</name><difficult>0</difficult><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>60</xmax><ymax>90</ymax></bndbox></object>
      <object><name>car</name><bndbox><xmin>400</xmin><ymin>300</ymin><xmax>600</xmax><ymax>400</ymax></bndbox></object>
    </annotation>"""
    lines = B.voc_labels(xml)
    assert len(lines) == 2                                       # the difficult person and the unknown class are left out
    c, x, y, w, h = lines[0].split()
    assert int(c) == B.VOC20.index("dog") and abs(float(x) - 0.25) < 1e-6 and abs(float(w) - 0.5) < 1e-6 and abs(float(h) - 0.5) < 1e-6
    c, x, y, w, h = lines[1].split()
    assert int(c) == B.VOC20.index("car") and abs(float(x) + float(w) / 2 - 1.0) < 1e-6   # clipped at the right edge
    assert B.BY_ID["voc2007-test"]["group"] == "Pascal VOC" and B.BY_ID["voc2007-test"]["how"] == "voc"


def test_status_and_marker(cfg):
    s = B.status(cfg)
    assert s["groups"] == B.GROUPS and not any(d["ready"] for d in s["datasets"])
    d = B.BY_ID["mnist160"]
    f = B.folder(cfg, d)
    for split in ("train", "test"):
        (f / split / "3").mkdir(parents=True)
        (f / split / "3" / "a.png").write_bytes(b"x")
    B.write_marker(cfg, d)
    got = {x["id"]: x for x in B.status(cfg)["datasets"]}["mnist160"]
    assert got["ready"] and got["info"]["date"]
    B.delete(cfg, "mnist160")
    assert not f.exists()


def test_imagenet_delete_keeps_the_linked_original(cfg, tmp_path):
    orig = tmp_path / "mine" / "val"
    for i in range(1000):
        (orig / f"n{i:08d}").mkdir(parents=True)
    B.import_imagenet(cfg, B.BY_ID["imagenet-val"], str(tmp_path / "mine"))
    link = B.folder(cfg, B.BY_ID["imagenet-val"]) / "val"
    assert link.is_symlink() and B.marker(cfg, B.BY_ID["imagenet-val"])
    B.delete(cfg, "imagenet-val")
    assert not link.exists() and orig.is_dir() and len(list(orig.iterdir())) == 1000


def test_unknown_dataset_is_refused(cfg):
    with pytest.raises(SystemExit):
        B.get(cfg, "nope")


def test_published_figures_come_from_model_stats():
    assert B.published({"yolov8n": {"map": 37.3}}, "yolov8n", "detect") == 37.3
    assert B.published({"yolov8n-cls": {"top1": 69.0}}, "yolov8n-cls", "classify") == 69.0
    assert B.published({}, "x", "segment") is None


def test_bench_list_detail_delete(cfg):
    d = B.bench_dir(cfg) / "b1"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"id": "b1", "created": "now", "dataset": "COCO128", "task": "detect", "split": "val",
                                                "state": "running", "models": ["a", "b"], "rows": [{"model": "a", "status": "ok"}]}))
    lst = B.list_benches(cfg)
    assert lst[0]["state"] == "stopped" and lst[0]["done"] == 1 and lst[0]["ok"] == 1
    assert B.list_benches(cfg, active=("b1",))[0]["state"] == "running"
    assert B.bench_detail(cfg, "b1")["dataset"] == "COCO128"
    B.delete_benches(cfg, ["../evil", "b1"])
    assert not d.exists()


def test_api(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from allyolo.web.app import create_app
    cfg = Config(root=tmp_path)
    c = TestClient(create_app(cfg, Catalog(cfg)))
    r = c.get("/api/benchdata").json()
    assert len(r["datasets"]) == len(B.DATASETS) and r["root"].endswith("benchmarks")
    assert c.get("/api/benchmarks").json() == []
    r = c.post("/api/installs", json={"kind": "dataset", "id": "nope"})
    assert r.status_code >= 400
    r = c.post("/api/installs", json={"kind": "benchmark", "data": "", "models": []})
    assert r.status_code >= 400


def test_every_dataset_has_details_and_its_class_names_match_its_class_count():
    for d in B.DATASETS:
        m = B.details(d)
        assert m["source"], d["id"]
        if "names" in m:
            assert len(m["names"]) == d["classes"], d["id"]
        for k in m:
            assert k in {"by", "year", "site", "size", "splits", "metric", "terms", "names", "classes_note", "source"}, (d["id"], k)


def test_coco_models_meet_other_classes_by_name():
    assert B.class_plan(B.COCO80, "detect")["mode"] == "same"
    voc = B.class_plan(B.VOC20, "detect")
    assert voc["mode"] == "map" and len(set(voc["map"])) == 20
    assert B.COCO80[voc["map"][B.VOC20.index("aeroplane")]] == "airplane"
    assert B.COCO80[voc["map"][B.VOC20.index("tvmonitor")]] == "tv"
    argo = B.class_plan(["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light", "stop_sign"], "detect")
    assert argo["mode"] == "map"
    vis = B.class_plan(["pedestrian", "people", "bicycle", "car", "van"], "detect")
    assert vis["mode"] == "different" and "pedestrian" in vis["missing"]
    assert B.class_plan(B.VOC20, "classify")["mode"] == "n/a"


def test_the_coco_view_renumbers_the_labels_and_links_the_pictures(cfg, tmp_path):
    from allyolo import data as D
    f = tmp_path / "voc"
    (f / "images" / "test2007").mkdir(parents=True)
    (f / "labels" / "test2007").mkdir(parents=True)
    for i, line in enumerate(["0 0.5 0.5 0.2 0.2\n14 0.3 0.3 0.1 0.1\n", ""]):
        (f / "images" / "test2007" / f"{i:06d}.jpg").write_bytes(b"\xff\xd8 not really a jpeg")
        if line:
            (f / "labels" / "test2007" / f"{i:06d}.txt").write_text(line)
    (f / "data.yaml").write_text(f"path: {f}\ntrain: images/test2007\nval: images/test2007\nnames:\n" + "".join(f"  {k}: {n}\n" for k, n in enumerate(B.VOC20)))
    _, _, info = D.resolve(cfg, str(f / "data.yaml"))
    plan = B.class_plan(info["names"], "detect")
    y = B.coco_view(cfg, info, "val", plan["map"])
    v = y.parent
    lab = (v / "labels" / "val" / "000000.txt").read_text().split("\n")
    assert lab[0].split()[0] == str(B.COCO80.index("airplane")) and lab[1].split()[0] == str(B.COCO80.index("person"))
    assert (v / "images" / "val" / "000001.jpg").exists() and not (v / "labels" / "val" / "000001.txt").exists()
    import yaml
    assert yaml.safe_load(y.read_text())["names"][0] == "person"
    assert B.coco_view(cfg, info, "val", plan["map"]) == y            # built once
