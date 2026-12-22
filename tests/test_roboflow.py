import json
import zipfile
from types import SimpleNamespace

import pytest

from allyolo import roboflow as RF
from allyolo import benchmarks as B


def cfg(tmp_path):
    return SimpleNamespace(root=tmp_path)


def test_parse_ref():
    assert RF.parse_ref("https://universe.roboflow.com/my-team/cats/dataset/3") == ("my-team", "cats", 3)
    assert RF.parse_ref("https://universe.roboflow.com/my-team/cats") == ("my-team", "cats", None)
    assert RF.parse_ref("https://app.roboflow.com/ws/proj/12?x=1") == ("ws", "proj", 12)
    assert RF.parse_ref("ws/proj/7") == ("ws", "proj", 7)
    with pytest.raises(RF.RoboflowError):
        RF.parse_ref("https://universe.roboflow.com/browse/object-detection")
    with pytest.raises(RF.RoboflowError):
        RF.parse_ref("justone")
    with pytest.raises(RF.RoboflowError):
        RF.parse_ref("ws/pro j")


def test_resolve_task():
    assert RF.resolve_task("object-detection", "auto") == "detect"
    assert RF.resolve_task("instance-segmentation", "segment") == "segment"
    assert RF.resolve_task("classification", None) == "classify"
    with pytest.raises(RF.RoboflowError, match="object detection"):
        RF.resolve_task("object-detection", "segment")
    with pytest.raises(RF.RoboflowError):
        RF.resolve_task("keypoint-detection", "auto")


def test_clean_hides_key():
    assert "SECRET" not in RF.clean("https://x/y?api_key=SECRET&z=1 failed", "SECRET")
    assert "SECRET" not in RF.clean("boom SECRET boom", "SECRET")


def test_key_roundtrip(tmp_path):
    c = cfg(tmp_path)
    assert RF.key_info(c) == {"saved": False, "hint": ""}
    RF.save_key(c, " abcd1234efgh ")
    assert RF.saved_key(c) == "abcd1234efgh" and RF.key_info(c)["hint"] == "efgh"
    RF.forget_key(c)
    assert not RF.key_info(c)["saved"]


def _fake_zip(path, task):
    with zipfile.ZipFile(path, "w") as z:
        if task == "classify":
            for sp in ("train", "valid"):
                for cl in ("cat", "dog"):
                    z.writestr(f"{sp}/{cl}/a.jpg", b"x")
        else:
            z.writestr("data.yaml", "train: ../train/images\nval: ../valid/images\nnc: 2\nnames: ['a', 'b']\n")
            for sp in ("train", "valid"):
                z.writestr(f"{sp}/images/a.jpg", b"x")
                z.writestr(f"{sp}/labels/a.txt", "0 0.5 0.5 0.2 0.2\n")


@pytest.mark.parametrize("ptype,task", [("object-detection", "detect"), ("instance-segmentation", "segment"), ("classification", "classify")])
def test_get(tmp_path, monkeypatch, ptype, task):
    c = cfg(tmp_path)
    seen = {}

    def get_json(url, key=""):
        seen.setdefault("urls", []).append(url)
        if url.split("?")[0].count("/") == 4:     # https://api.roboflow.com/ws/proj
            return {"project": {"name": "Cats", "type": ptype}, "versions": [{"id": "ws/cats/1", "created": 1}, {"id": "ws/cats/2", "created": 5}]}
        return {"export": {"link": "https://files.example/export.zip"}}

    monkeypatch.setattr(RF, "_get_json", get_json)
    monkeypatch.setattr(B, "fetch", lambda url, dest, label=None: _fake_zip(dest, task) or dest)
    dest, meta = RF.get(c, "https://universe.roboflow.com/ws/cats", task="auto", key="K")
    assert dest.name == "ws-cats-v2" and meta["task"] == task and meta["version"] == 2
    assert any(("/2/folder" if task == "classify" else "/2/yolov8") in u for u in seen["urls"])
    assert (dest / RF.MARKER).exists() and meta["images"] == (4 if task == "classify" else 2)
    if task == "classify":
        assert (dest / "val" / "cat").is_dir() and not (dest / "valid").exists()
    else:
        import yaml
        y = yaml.safe_load((dest / "data.yaml").read_text())
        assert y["train"] == "train/images" and y["val"] == "valid/images" and y["nc"] == 2 and y["path"] == str(dest)
    assert RF.list_downloads(c)[0]["task"] == task
    with pytest.raises(RF.RoboflowError, match="already"):
        RF.get(c, "ws/cats/2", key="K")
    RF.delete(c, dest.name)
    assert RF.list_downloads(c) == []


def test_get_wrong_type(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "_get_json", lambda url, key="": {"project": {"type": "object-detection"}, "versions": [{"id": "a/b/1"}]})
    with pytest.raises(RF.RoboflowError, match="detection"):
        RF.get(cfg(tmp_path), "a/b", task="segment", key="K")


def test_plan_roboflow(tmp_path):
    from allyolo.web import benchdata as BD
    c = cfg(tmp_path)
    steps, warns, title, result = BD.plan_roboflow(c, None, {"ref": "https://universe.roboflow.com/ws/proj/4", "task": "detect", "key": "SECRETKEY1", "remember": True})
    cmd = steps[0]["cmds"][0][0]
    assert "SECRETKEY1" not in " ".join(cmd) and steps[0]["env_extra"]["ROBOFLOW_API_KEY"] == "SECRETKEY1"
    assert cmd[-3:] == ["ws/proj/4", "--task", "detect"] or "ws/proj/4" in cmd
    assert RF.saved_key(c) == "" and steps[0]["env_extra"]["ROBOFLOW_REMEMBER"] == "1" and result["roboflow"]      # saved by the job, after Roboflow accepts it
    with pytest.raises(BD.PlanError):
        BD.plan_roboflow(cfg(tmp_path / "other"), None, {"ref": "ws/proj"})      # no key anywhere


def test_mine(tmp_path):
    c = cfg(tmp_path)
    rows = RF.mine_list(c)
    assert [r["id"] for r in rows][:2] == ["luggage-v6", "weapon-v13"] and not any(r["ready"] or r["user"] for r in rows)
    mid = RF.mine_add(c, "Fire and smoke", "https://universe.roboflow.com/me/fire-smoke/dataset/2", "detect")
    rows = RF.mine_list(c)
    assert rows[-1]["title"] == "Fire and smoke" and rows[-1]["user"] and rows[-1]["version"] == 2
    with pytest.raises(RF.RoboflowError, match="already"):
        RF.mine_add(c, "again", "me/fire-smoke/2")
    with pytest.raises(RF.RoboflowError, match="already"):
        RF.mine_add(c, "x", "guns-detection-cvwjs/luggagedataset-24pgo/6")
    # a downloaded one is marked ready
    d = RF.root(c) / RF.folder_name("me", "fire-smoke", 2)
    d.mkdir(parents=True)
    (d / RF.MARKER).write_text(json.dumps({"workspace": "me", "project": "fire-smoke", "version": 2, "task": "detect", "images": 9}))
    assert RF.mine_list(c)[-1]["ready"] and RF.mine_list(c)[-1]["images"] == 9
    with pytest.raises(RF.RoboflowError):
        RF.mine_delete(c, "luggage-v6")
    RF.mine_delete(c, mid)
    assert len(RF.mine_list(c)) == 2
