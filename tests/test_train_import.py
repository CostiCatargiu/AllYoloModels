"""Importing trainings made outside AllYolo: the checkpoint is read without PyTorch, the weights are linked, not copied,
and deleting the imported training leaves the original files."""
import pickle
import sys
import types
import zipfile

from allyolo import ptinfo as PT
from allyolo.catalog import Catalog
from allyolo.config import Config
from allyolo.web import training as TR


def _fake_ckpt(path, with_table=True):
    """A .pt laid out like Ultralytics': a zip with data.pkl naming classes of a package that is not installed here."""
    mod = types.ModuleType("ultralytics_fake_tasks")

    class DetectionModel:
        pass
    DetectionModel.__module__ = mod.__name__
    DetectionModel.__qualname__ = "DetectionModel"
    mod.DetectionModel = DetectionModel
    sys.modules[mod.__name__] = mod
    try:
        m = DetectionModel()
        m.names = {0: "suitcase", 1: "backpack"}
        m.yaml = {"nc": 2, "yaml_file": "yolo12s.yaml"}
        m.task = "detect"
        ck = {"date": "2026-03-01T10:00:00", "version": "8.3.0", "epoch": -1, "model": None, "ema": m,
              "train_args": {"model": "yolo12s.yaml", "data": "/data/luggage/data.yaml", "epochs": 3, "imgsz": 640, "batch": 16},
              "train_metrics": {"metrics/precision(B)": 0.8, "metrics/recall(B)": 0.7, "metrics/mAP50(B)": 0.75, "metrics/mAP50-95(B)": 0.5}}
        if with_table:
            ck["train_results"] = {"epoch": [1, 2, 3], "train/box_loss": [2.0, 1.5, 1.2], "metrics/mAP50(B)": [0.3, 0.6, 0.75],
                                   "metrics/mAP50-95(B)": [0.2, 0.4, 0.5]}
        raw = pickle.dumps(ck, protocol=2)
    finally:
        del sys.modules[mod.__name__]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("best/data.pkl", raw)
        z.writestr("best/version", "3")


def test_reads_a_checkpoint_without_its_code(tmp_path):
    f = tmp_path / "Yolov12s_Arch+loss.pt"
    _fake_ckpt(f)
    i = PT.read(f)
    assert i["names"] == ["suitcase", "backpack"] and i["task"] == "detect" and i["train_args"]["epochs"] == 3
    assert i["train_metrics"]["metrics/mAP50(B)"] == 0.75
    rows = PT.results_rows(i)
    assert len(rows) == 3 and rows[-1]["metrics/mAP50(B)"] == 0.75


def test_not_a_checkpoint(tmp_path):
    f = tmp_path / "x.pt"
    f.write_bytes(b"not a zip")
    try:
        PT.read(f)
        raise AssertionError("should fail")
    except ValueError as e:
        assert "not a PyTorch checkpoint" in str(e)


def test_import_a_bare_pt_and_delete_it(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    cfg = Config(home)
    cat = Catalog(cfg)
    src = tmp_path / "TrainedWeights"
    src.mkdir()
    _fake_ckpt(src / "Yolov12s_Arch+loss.pt")
    _fake_ckpt(src / "Yolo26x_Arch+loss.pt", with_table=False)
    look = TR.import_look(cfg, cat, src)
    by = {x["name"]: x for x in look["items"]}
    assert set(by) == {"Yolov12s_Arch+loss", "Yolo26x_Arch+loss"}
    assert by["Yolov12s_Arch+loss"]["model"] == "yolo12s"       # from train_args
    assert by["Yolov12s_Arch+loss"]["dataset"] == "luggage" and by["Yolov12s_Arch+loss"]["table"] == "inside the .pt"
    assert by["Yolo26x_Arch+loss"]["table"] is None
    r = TR.import_runs(cfg, cat, {"items": [{"weights": x["weights"], "folder": x["folder"], "model": x["model"], "title": x["name"]} for x in look["items"]]})
    assert len(r["imported"]) == 2 and not r["skipped"]
    runs = {x["title"]: x for x in TR.list_runs(cfg)}
    one = runs["Yolov12s_Arch+loss"]
    assert one["status"] == "ok" and one["done"] == 3 and one["metrics"]["mAP50"] == 0.75 and one["imported"]
    assert len(TR.detail(cfg, one["id"])["rows"]) == 3
    assert TR.run_file(cfg, one["id"], "weights/best.pt") == (src / "Yolov12s_Arch+loss.pt").resolve()
    # the same file again: skipped
    again = TR.import_runs(cfg, cat, {"items": [{"weights": str(src / "Yolov12s_Arch+loss.pt")}]})
    assert not again["imported"] and "imported already" in again["skipped"][0]["reason"]
    TR.delete_runs(cfg, r["imported"])
    assert TR.list_runs(cfg) == [] and (src / "Yolov12s_Arch+loss.pt").is_file() and (src / "Yolo26x_Arch+loss.pt").is_file()


def test_import_an_ultralytics_training_folder(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    cfg = Config(home)
    cat = Catalog(cfg)
    run = tmp_path / "runs" / "detect" / "lug"
    (run / "weights").mkdir(parents=True)
    _fake_ckpt(run / "weights" / "best.pt")
    (run / "weights" / "last.pt").write_bytes((run / "weights" / "best.pt").read_bytes())
    (run / "results.csv").write_text("epoch,train/box_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n1,2.0,0.3,0.2\n2,1.5,0.6,0.4\n")
    (run / "args.yaml").write_text("model: yolo12s.yaml\nepochs: 2\n")
    (run / "results.png").write_bytes(b"\x89PNG")
    for p in (run, run / "weights" / "best.pt"):                       # the folder, or its best.pt: the same training
        look = TR.import_look(cfg, cat, p)
        assert len(look["items"]) == 1 and look["items"][0]["folder"] == str(run) and look["items"][0]["table"] == "results.csv"
    r = TR.import_runs(cfg, cat, {"items": [{"weights": look["items"][0]["weights"], "folder": str(run), "model": "yolo12s"}]})
    rid = r["imported"][0]
    files = {f["path"] for f in TR.run_files(cfg, rid)}
    assert {"backend/results.csv", "backend/args.yaml", "backend/results.png", "weights/best.pt", "weights/last.pt"} <= files
    assert TR.list_runs(cfg)[0]["done"] == 2
