"""The torchvision detectors: catalog, environments, model surgery, data reading and metrics (no downloads)."""
import sys
from pathlib import Path

import numpy as np
import pytest

RUNNERS = Path(__file__).resolve().parents[1] / "allyolo" / "runners"
sys.path.insert(0, str(RUNNERS))

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import tvdet as TV  # noqa: E402


def test_catalog_archs_exist():
    from allyolo.catalog import Catalog
    cat = Catalog(None)
    tv = [cat.get(n) for n in cat.names() if cat.get(n).get("backend") == "torchvision"]
    assert {s["family"] for s in tv} >= {"fast-rcnn", "faster-rcnn", "mask-rcnn", "keypoint-rcnn", "ssd", "retinanet", "fcos"}
    for s in tv:
        assert s["arch"] in TV.ARCHS or TV.is_classifier(s["arch"]), s["name"]
        assert TV.task_of(s["arch"]) == (s.get("task") or "detect"), s["name"]
    assert cat.get("rcnn-alexnet")["status"] == "planned"


def test_environments(tmp_path, monkeypatch):
    from allyolo.config import Config
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    (tmp_path / "allyolo.yaml").write_text("envs:\n  ultralytics: {python: /opt/x/bin/python}\n")
    cfg = Config()
    e = cfg.env("torchvision")
    assert e["python"] == "/opt/x/bin/python" and e["alias"] == "ultralytics"
    f = cfg.env("fast-rcnn")
    assert f["python"] == "/opt/x/bin/python" and f["overlay_ok"] is False and f["pythonpath"][0].endswith("libs/fast-rcnn")
    from allyolo import envs
    cmd = envs.overlay_step(f)["cmds"][0][0]
    assert "opencv-contrib-python-headless<4.12" in cmd and "--no-deps" in cmd


def test_coco_ids_follow_yolo_order():
    names, lab = TV.coco_names("fasterrcnn_resnet50_fpn")
    assert len(names) == 80 and names[0] == "person" and names[79] == "toothbrush"
    assert lab[0] == -1 and lab[1] == 0 and lab[90] == 79 and lab[12] == -1     # 12 is an unused ('N/A') COCO id
    kn, kl = TV.coco_names("keypointrcnn_resnet50_fpn")
    assert kn == {0: "person"} and kl == [-1, 0]


@pytest.mark.parametrize("arch,extra", [("fasterrcnn_mobilenet_v3_large_320_fpn", {}), ("ssdlite320_mobilenet_v3_large", {}),
                                        ("retinanet_resnet50_fpn", {}), ("maskrcnn_resnet50_fpn", {}),
                                        ("keypointrcnn_resnet50_fpn", {"num_keypoints": 17})])
def test_new_heads_train_step(arch, extra):
    """An official model (here with random weights) gets class layers for 3 classes and trains one step."""
    import torchvision.models.detection as TD
    n0 = len(getattr(TD, TV.ARCHS[arch][1]).DEFAULT.meta["categories"])
    m = getattr(TD, arch)(weights=None, weights_backbone=None, num_classes=n0, **extra)
    task = TV.task_of(arch)
    nc = 1 if task == "pose" else 3
    names = TV.new_heads(m, arch, nc + 1, 5 if task == "pose" else 17)
    assert names
    img = torch.rand(3, 128, 160)
    t = {"boxes": torch.tensor([[10.0, 20.0, 90.0, 100.0]]), "labels": torch.tensor([nc])}
    if task == "segment":
        mk = torch.zeros(1, 128, 160, dtype=torch.uint8)
        mk[0, 20:100, 10:90] = 1
        t["masks"] = mk
    if task == "pose":
        t["keypoints"] = torch.tensor([[[20.0, 30.0, 1.0]] * 5])
    TV.set_size(m, 160)
    m.train()
    losses = m([img, img], [t, t])                      # 2 pictures: SSDlite trains its batch norm
    sum(losses.values()).backward()
    m.eval()
    with torch.no_grad():
        out = m([img])[0]
    assert set(out) >= {"boxes", "scores", "labels"}


def test_fast_rcnn_forward():
    m = TV.FastRCNN(3, pretrained=False)
    TV.set_size(m, 160)
    img = torch.rand(3, 120, 160)
    props = torch.tensor([[0.0, 0.0, 50.0, 50.0], [10.0, 10.0, 100.0, 90.0], [40.0, 30.0, 150.0, 110.0]])
    t = {"boxes": torch.tensor([[12.0, 12.0, 98.0, 88.0]]), "labels": torch.tensor([2])}
    m.train()
    losses = m([img], [t], proposals=[props])
    assert set(losses) == {"loss_classifier", "loss_box_reg"}
    m.eval()
    with torch.no_grad():
        out = m([img], proposals=[props])[0]
    assert out["boxes"].shape[1] == 4
    # backbone frozen up to conv2, as in the paper
    assert not any(p.requires_grad for p in m.backbone[:10].parameters()) and all(p.requires_grad for p in m.backbone[10:].parameters())


def test_checkpoint_roundtrip(tmp_path):
    m = TV.FastRCNN(3, pretrained=False)
    f = tmp_path / "best.pt"
    TV.save_ckpt(f, m, {"arch": "fast_rcnn_vgg16", "nc": 2, "names": ["gun", "knife"], "task": "detect", "imgsz": 640})
    assert TV.is_ckpt(f)
    m2, names, lab, meta = TV.load_for_inference(str(f), "fast_rcnn_vgg16")
    assert names == {0: "gun", 1: "knife"} and lab == [-1, 0, 1] and meta["task"] == "detect"


def _write(tmp_path, name, lines):
    img = tmp_path / "images" / name
    img.parent.mkdir(parents=True, exist_ok=True)
    import cv2
    cv2.imwrite(str(img), np.zeros((100, 200, 3), np.uint8))
    lab = tmp_path / "labels" / (Path(name).stem + ".txt")
    lab.parent.mkdir(parents=True, exist_ok=True)
    lab.write_text("\n".join(lines))
    return str(img)


def test_read_labels(tmp_path):
    f = _write(tmp_path, "a.jpg", ["0 0.5 0.5 0.2 0.4", "1 0.1 0.1 0.3 0.1 0.3 0.5", "2 0.5 0.5 0 0"])
    c, b, p, k = TV.read_labels(f, 200, 100, "segment")
    assert c.tolist() == [0, 1]                              # the zero-size box is dropped
    assert np.allclose(b[0], [80, 30, 120, 70]) and np.allclose(b[1], [20, 10, 60, 50])
    assert p[1].shape == (3, 2)
    f2 = _write(tmp_path, "b.jpg", ["0 0.5 0.5 0.5 0.5 0.4 0.4 2 0.6 0.6 0"])
    c, b, p, k = TV.read_labels(f2, 200, 100, "pose", nkpt=2, ndim=3)
    assert k.shape == (1, 2, 3) and np.allclose(k[0, 0], [80, 40, 1]) and k[0, 1, 2] == 0
    ds = TV.YoloDataset([f], "segment", 3)
    img, tgt, props, _ = ds[0]
    assert img.shape == (3, 100, 200) and tgt["labels"].tolist() == [1, 2] and tgt["masks"].shape == (2, 100, 200)


def test_perfect_predictions_score_one():
    ev = TV.Evaluator("segment")
    boxes = np.array([[10, 10, 50, 60], [70, 20, 120, 90]], np.float32)
    masks = np.zeros((2, 100, 130), np.uint8)
    masks[0, 10:60, 10:50] = 1
    masks[1, 20:90, 70:120] = 1
    tgt = {"boxes": torch.from_numpy(boxes), "labels": torch.tensor([1, 2]), "masks": torch.from_numpy(masks)}
    ev.add({"boxes": boxes, "scores": np.array([0.9, 0.8]), "cls": np.array([0, 1]), "masks": masks.astype(np.float32)}, tgt)
    s = ev.summary({0: "a", 1: "b"})
    for k in ("B", "M"):
        assert s[k]["map"] == pytest.approx(1.0, abs=1e-3) and s[k]["mp"] == pytest.approx(1.0, abs=1e-3)
    ev = TV.Evaluator("pose", 17)
    kp = np.random.default_rng(0).uniform(10, 50, (1, 17, 3)).astype(np.float32)
    kp[..., 2] = 1
    tgt = {"boxes": torch.tensor([[5.0, 5.0, 60.0, 60.0]]), "labels": torch.tensor([1]), "keypoints": torch.from_numpy(kp)}
    ev.add({"boxes": tgt["boxes"].numpy(), "scores": np.array([0.9]), "cls": np.array([0]), "keypoints": kp}, tgt)
    s = ev.summary({0: "person"})
    assert s["P"]["map"] == pytest.approx(1.0, abs=1e-3)


def test_metrics_match_ultralytics():
    pytest.importorskip("ultralytics")
    from ultralytics.utils.metrics import ap_per_class
    rng = np.random.default_rng(1)
    n = 400
    tp = (rng.uniform(size=(n, 10)) < np.linspace(0.8, 0.2, 10)).astype(float)
    cf, pc, tc = rng.uniform(size=n), rng.integers(0, 5, n), rng.integers(0, 5, 600)
    r = ap_per_class(tp, cf, pc, tc)
    m = TV.ap_per_class(tp, cf, pc, tc)
    assert m["mp"] == pytest.approx(r[2].mean()) and m["mr"] == pytest.approx(r[3].mean())
    assert m["map50"] == pytest.approx(r[5][:, 0].mean()) and m["map"] == pytest.approx(r[5].mean())


def test_train_plan_accepts_examples(tmp_path, monkeypatch):
    from allyolo.catalog import Catalog
    from allyolo.config import Config
    from allyolo.web import training
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    (tmp_path / "allyolo.yaml").write_text(f"envs:\n  ultralytics: {{python: {sys.executable}}}\n")
    cfg = Config()
    steps, _, fam, tag = training.plan(cfg, Catalog(cfg), {"model": "mask-rcnn-r50", "data": "coco8-seg.yaml", "epochs": 1})
    cmd = steps[0]["cmds"][0][0]
    assert fam == "mask-rcnn" and "mask-rcnn-r50" in cmd and "coco8-seg.yaml" in cmd
    from allyolo.web.installer import PlanError
    with pytest.raises(PlanError, match="one more install step"):
        training.plan(cfg, Catalog(cfg), {"model": "fast-rcnn-vgg16", "data": "coco8.yaml", "epochs": 1})


# ------------------------------------------------------------------------------------------------ classification
def test_classifier_catalog_and_stats():
    from allyolo.catalog import Catalog
    from allyolo.web import system
    cat = Catalog(None)
    cls = [cat.get(n) for n in cat.names() if cat.get(n).get("task") == "classify"]
    assert {s["family"] for s in cls} >= {"alexnet", "vgg", "googlenet", "inception-v3", "resnet", "densenet", "mobilenet-v2", "mobilenet-v3",
                                          "efficientnet", "efficientnet-v2", "regnet", "vit", "swin", "convnext", "yolov8-cls", "yolo11-cls"}
    for s in cls:
        if s["backend"] == "torchvision":
            assert TV.is_classifier(s["arch"]), s["name"]
    stats = system.model_stats()
    assert stats["resnet50"]["top1"] == pytest.approx(80.9, abs=0.1) and stats["yolo11n"]["map"] == 39.5
    missing = [n for n in cat.names() if cat.get(n).get("status") != "planned" and n not in stats
               and cat.get(n)["family"] not in ("yolov2", "yolov3", "yolov4", "yolov3u", "yolov7-pose", "fast-rcnn", "yolo12-seg", "gelan")
               and n != "yolov7-tiny"]
    assert not missing, missing
    for f in cat.families.values():
        assert f.get("group"), f.get("title")


def test_replace_classifier_heads():
    import torchvision.models as TM
    for arch in ("resnet18", "vgg11", "mobilenet_v3_small", "densenet121", "convnext_tiny", "vit_b_32", "swin_t", "efficientnet_b0", "regnet_y_400mf"):
        m = TM.get_model(arch, weights=None)
        names = TV.replace_classifier(m, 7)
        assert len(names) == 1, (arch, names)
        m.eval()
        with torch.no_grad():
            assert m(torch.rand(1, 3, 224, 224)).shape == (1, 7), arch
    g = TM.get_model("googlenet", weights=None, aux_logits=True, init_weights=False)
    assert len(TV.replace_classifier(g, 3)) == 3                  # main + two auxiliary classifiers
    g.train()
    out = g(torch.rand(2, 3, 224, 224))
    loss = TV.cls_loss(out, torch.tensor([0, 2]), torch.nn.CrossEntropyLoss())
    assert loss.item() > 0 and TV.logits_of(out).shape == (2, 3)


def test_classification_dataset(tmp_path):
    import cv2
    for split in ("train", "val"):
        for c in ("cat", "dog"):
            d = tmp_path / "ds" / split / c
            d.mkdir(parents=True)
            for i in range(3):
                cv2.imwrite(str(d / f"{i}.jpg"), np.full((40, 60, 3), 30 * i, np.uint8))
    ds = TV.cls_dataset_dirs(tmp_path / "ds")
    assert ds["names"] == ["cat", "dog"] and ds["val"].endswith("val")
    sm = TV.cls_samples(ds["train"], ds["names"])
    assert len(sm) == 6 and {y for _, y in sm} == {0, 1}
    x, y = TV.ClsDataset(sm, TV.prep_for(64), train=True)[0]
    assert x.shape == (3, 64, 64)
    x, y = TV.ClsDataset(sm, TV.prep_for(64))[0]
    assert x.shape == (3, 64, 64)
    from allyolo import data as D
    assert D.is_cls_root(tmp_path / "ds")
    info = D.cls_info(tmp_path / "ds")
    assert info["names"] == ["cat", "dog"] and info["splits"]["val"]["images"] == 6 and D.has_val(info)


def test_top_classes():
    import engines as EN
    p = np.array([0.05, 0.6, 0.3, 0.02, 0.03])
    d = EN.top_classes(p, (100, 200, 3), conf=0.1)
    assert [x[0] for x in d] == [1, 2, 0, 4, 3] and d[0][4:] == (200.0, 100.0)        # all five are kept for the run
    import overlay as OV
    img = np.zeros((100, 200, 3), np.uint8)
    OV.draw_topk(img, d, {}, conf=0.9)                                                 # only the best one is drawn
    assert img.any()
    assert [x[0] for x in EN.top_classes(p, (100, 200, 3), classes=[0, 3])] == [0, 3]


def test_yolonas_environment_and_no_training(tmp_path, monkeypatch):
    from allyolo import envs
    from allyolo.catalog import Catalog
    from allyolo.config import Config
    from allyolo.web import training
    from allyolo.web.installer import PlanError
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    (tmp_path / "allyolo.yaml").write_text(f"envs:\n  ultralytics: {{python: {sys.executable}}}\n")
    cfg = Config()
    cat = Catalog(cfg)
    s = cat.get("yolo-nas-s")
    assert s["name"] == "yolo_nas_s" and s["arch"] == "nas" and s["weights_url"].endswith("/yolo_nas_s.pt")
    steps = envs.build_steps(cfg, cat, "yolonas")
    venv = " ".join(steps[0]["cmds"][-1][0])
    assert "venv --seed --python 3.10" in venv or "-m venv" in venv
    assert "super-gradients==3.7.1" in steps[-1]["cmds"][0][0]
    (tmp_path / "envs" / "yolonas" / "bin").mkdir(parents=True)
    (tmp_path / "envs" / "yolonas" / "bin" / "python").write_text("")
    with pytest.raises(PlanError, match="cannot train"):
        training.plan(cfg, cat, {"model": "yolo_nas_s", "data": "coco8.yaml", "epochs": 1})
