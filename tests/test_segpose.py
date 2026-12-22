"""Segmentation and pose on the Live page: catalog, repositories, what the worker sends and what the overlay draws."""
import json
import sys
from pathlib import Path

import numpy as np

from allyolo.backends.repo_backend import RepoBackend
from allyolo.catalog import Catalog
from allyolo.config import Config
from allyolo import envs as ENVS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "allyolo" / "runners"))
import live_worker as LW          # noqa: E402
import overlay as OV              # noqa: E402
import engines as EN              # noqa: E402


def test_catalog_has_segmentation_and_pose_for_every_family():
    cat = Catalog(Config())
    want = {"yolov8n-seg": ("yolov8-seg", "segment"), "yolov8n-pose": ("yolov8-pose", "pose"), "yolo11s-seg": ("yolo11-seg", "segment"),
            "yolov11n-pose": ("yolo11-pose", "pose"), "yolo26n-seg": ("yolo26-seg", "segment"), "yolo26m-pose": ("yolo26-pose", "pose"),
            "yolov5s-seg": ("yolov5-seg", "segment"), "gelan-c-seg": ("yolov9-seg", "segment"), "yolov9-c-seg": ("yolov9-seg", "segment"),
            "yolov7-seg": ("yolov7-seg", "segment"), "yolov7-w6-pose": ("yolov7-pose", "pose")}
    for name, (fam, task) in want.items():
        s = cat.get(name)
        assert s is not None and (s["family"], s.get("task")) == (fam, task), name
    assert cat.get("yolov9-c-seg")["weights_url"].endswith("yolov9-c-seg-converted.pt")      # the runnable one, not the training one
    assert cat.get("yolov8n").get("task") is None


def test_repo_folder_for_another_branch(tmp_path):
    (tmp_path / "allyolo.yaml").write_text("envs:\n  yolov7: {python: /usr/bin/python3, repo: /somewhere/yolov7}\n")
    cfg, cat = Config(root=tmp_path), Catalog(Config(root=tmp_path))
    rb = RepoBackend(cfg)
    assert rb.repo_dir(cat.get("yolov7-w6-pose"), cfg.env("yolov7")) == Path("/somewhere/yolov7")        # same code as YOLOv7
    assert rb.repo_dir(cat.get("yolov7-seg"), cfg.env("yolov7")) == cfg.repos_dir / "yolov7-u7" / "seg"   # its own branch, own folder
    steps = ENVS.build_steps(cfg, cat, "yolov7", python="/usr/bin/python3", family="yolov7-seg")
    clone = next(s for s in steps if s["key"] == "repo")["cmds"]
    assert clone[0][0][-1] == str(cfg.repos_dir / "yolov7-u7") and clone[1][0][-1] == "u7"
    deps = next(s for s in steps if s["key"] == "deps")["cmds"][0][0]
    assert any(a.endswith("yolov7-u7/seg/requirements.txt") for a in deps)


def test_worker_sends_outlines_and_keypoints_as_fractions():
    seg = (2, 0.9, 10.0, 20.0, 110.0, 70.0, {"s": [10.0, 20.0, 110.0, 20.0, 60.0, 70.0]})
    pose = (0, 0.8, 0.0, 0.0, 50.0, 50.0, {"k": [20.0, 10.0, 0.95, 40.0, 30.0, 0.2]})
    a = LW.norm(seg, 200, 100)
    assert a[:6] == [2, 0.9, 0.05, 0.2, 0.55, 0.7] and a[6]["s"] == [0.05, 0.2, 0.55, 0.2, 0.3, 0.7]
    assert LW.norm(pose, 200, 100)[6]["k"] == [0.1, 0.1, 0.95, 0.2, 0.3, 0.2]
    assert len(LW.norm(seg[:6], 200, 100)) == 6
    assert LW.pix(seg)[6] == {"s": seg[6]["s"]} and len(LW.pix(seg[:6])) == 6


def test_outline_is_thinned_and_overlay_draws_shapes():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.stack([100 + 50 * np.cos(t), 100 + 50 * np.sin(t)], 1)
    o = EN.outline(circle)
    assert 6 <= len(o) // 2 <= EN.MAX_POINTS and EN.outline([[0, 0], [1, 1]]) is None
    img = np.zeros((200, 200, 3), np.uint8)
    kp = [v for i in range(17) for v in (20 + i * 9, 30 + i * 8, 0.9)]
    OV.draw_boxes(img, [(0, 0.9, 50, 50, 150, 150, {"s": o}), (1, 0.8, 10, 10, 190, 190, {"k": kp}), (2, 0.7, 5, 5, 20, 20)], {0: "a", 1: "b", 2: "c"})
    assert img[100, 100].sum() > 0                                   # the mask is filled
    m = EN.mask_outlines(np.pad(np.ones((1, 20, 30)), ((0, 0), (5, 5), (5, 5))))
    assert m[0] is not None and m[0][:, 0].min() == 5 and m[0][:, 0].max() == 34
    back = EN.unletterbox([[320, 320]], (640, 640), (480, 640))       # the middle stays the middle
    assert np.allclose(back, [[320, 240]])


def test_ultralytics_seg_pose_weights_have_their_own_download_link(tmp_path):
    from allyolo.web.installer import weight_entries
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    s = cat.get("yolo26x-seg")
    assert s["weights_url"] == "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-seg.pt"
    v12 = cat.get("yolov12s-seg")
    assert (v12["family"], v12["env"], v12["weights"]) == ("yolo12-seg", "yolov12", "yolov12s-seg.pt")
    assert v12["weights_url"].endswith("/seg/yolov12s-seg.pt")
    e = {w["model"]: w for w in weight_entries(cfg, cat, "yolo26-pose")}
    assert e["yolo26n-pose"]["url"].endswith("v8.4.0/yolo26n-pose.pt") and e["yolo26n-pose"]["path"].endswith("ultralytics/yolo26n-pose.pt")


def test_yolov12_attention_from_another_code_version_is_adapted():
    import torch
    import torch.nn as nn

    class AAttn(nn.Module):                      # the installed code: V1.0, one qkv convolution
        def __init__(self, dim=64, heads=2, area=4):
            super().__init__()
            self.area, self.num_heads, self.head_dim = area, heads, dim // heads
            self.qkv, self.proj, self.pe = nn.Conv2d(dim, dim * 3, 1), nn.Conv2d(dim, dim, 1), nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)

        def forward(self, x):
            return self.proj(self.qkv(x)[:, :x.shape[1]])

    same = nn.Sequential(AAttn())
    assert EN.match_area_attention(same) == 0                       # matching code: left alone
    other = nn.Sequential(AAttn())                                  # weights saved by the later code: qk + v
    m = other[0]
    del m.qkv
    m.qk, m.v, m.pe = nn.Conv2d(64, 128, 1), nn.Conv2d(64, 64, 1), nn.Conv2d(64, 64, 5, 1, 2, groups=64)
    assert EN.match_area_attention(other) == 1
    assert other(torch.randn(1, 64, 16, 16)).shape == (1, 64, 16, 16)


def test_yolo26_seg_pose_use_a_current_ultralytics_next_to_the_users_own(tmp_path):
    (tmp_path / "allyolo.yaml").write_text("envs:\n  ultralytics: {python: /usr/bin/python3, pythonpath: [/my/patched/ultralytics]}\n")
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    assert cat.get("yolo26x-seg")["env"] == "ultralytics-latest" and cat.get("yolo26n")["env"] == "ultralytics"
    e = cfg.env("ultralytics-latest")
    d = tmp_path / "libs" / "ultralytics-latest"
    assert e["python"] == "/usr/bin/python3" and e["pythonpath"] == [str(d), "/my/patched/ultralytics"] and not e["overlay_ok"]
    steps = ENVS.build_steps(cfg, cat, "ultralytics-latest")
    assert [s["key"] for s in steps] == ["overlay"]
    assert steps[0]["cmds"][0][0][-4:] == ["--no-deps", "--target", str(d), "ultralytics"]
    (d / "ultralytics").mkdir(parents=True)
    (d / "ultralytics" / "__init__.py").write_text("")
    assert cfg.env("ultralytics-latest")["overlay_ok"]


def test_train_plan_checks_the_model_and_the_dataset(tmp_path):
    import pytest
    from allyolo.web import training as TR
    from allyolo.web.installer import PlanError
    from allyolo import data as D
    (tmp_path / "allyolo.yaml").write_text(f"envs:\n  ultralytics: {{python: {sys.executable}}}\n")
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    assert D.is_builtin(cfg, "coco8-seg.yaml") and not D.is_builtin(cfg, "mine.yaml")
    steps, _, fam, tag = TR.plan(cfg, cat, {"model": "yolov8n-seg", "data": "coco8-seg.yaml", "epochs": 3, "imgsz": 320, "device": "cpu"})
    cmd = steps[0]["cmds"][0][0]
    assert fam == "yolov8-seg" and tag.startswith("web-") and steps[0]["epochs"] == 3
    assert cmd[1:5] == ["-m", "allyolo.cli", "train", "yolov8n-seg"] and cmd[cmd.index("--name") + 1] == tag and "--imgsz" in cmd
    with pytest.raises(PlanError):
        TR.plan(cfg, cat, {"model": "yolov4", "data": "coco8.yaml"})             # Darknet: cannot be trained
    with pytest.raises(PlanError):
        TR.plan(cfg, cat, {"model": "yolov8n", "data": "nowhere/data.yaml"})
    assert {d["ref"] for d in TR.datasets(cfg) if d["example"]} == {"coco8.yaml", "coco8-seg.yaml", "coco8-pose.yaml", "mnist160", "imagenette160"}


def test_dataset_without_validation_pictures_gets_a_holdout(tmp_path):
    from allyolo import data as D
    ds = tmp_path / "Roboflow.v13"
    (ds / "train" / "images").mkdir(parents=True)
    (ds / "train" / "labels").mkdir(parents=True)
    for i in range(20):
        (ds / "train" / "images" / f"p{i}.jpg").write_bytes(b"x")
    (ds / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnc: 1\nnames: [gun]\n")
    cfg = Config(root=tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    path, _, info = D.resolve(cfg, str(ds / "data.yaml"), run)
    assert info["splits"]["train"]["images"] == 20 and info["splits"]["val"]["path"] == str(ds / "valid" / "images")
    assert not D.has_val(info)
    info2 = D.holdout(path, info, 0.1)
    assert info2["holdout"]["val"] == 2 and info2["splits"]["train"]["images"] == 18 and "test" not in info2["splits"]
    val = (run / "val.txt").read_text().split()
    assert len(val) == 2 and not set(val) & set((run / "train.txt").read_text().split())
    assert D.holdout(path, info, 0.1)["holdout"]["val"] == 2 and (run / "val.txt").read_text().split() == val     # same pick every time


def test_delete_trainings_keeps_running_ones(tmp_path):
    from allyolo.web import training as TR
    cfg = Config(root=tmp_path)
    d = cfg.runs_dir / "train"
    for name, status, tag in (("a", "ok", "t1"), ("b", "running", "t2"), ("c", "error", "t3")):
        (d / name).mkdir(parents=True)
        (d / name / "manifest.json").write_text(json.dumps({"status": status, "name": tag, "params": {}}))
    r = TR.delete_runs(cfg, ["a", "b", "c", "../../etc"], active_tags={"t2"})
    assert sorted(r["deleted"]) == ["a", "c"] and not (d / "a").exists() and (d / "b").exists()
    assert {x["id"] for x in r["skipped"]} == {"b", "../../etc"}
