"""Labeling: opening folders in every layout, label files, classes, backups, review state, suggestions and their comparison."""
import json

import pytest
from fastapi.testclient import TestClient

from allyolo import labeling as LB
from allyolo import proposals as PR
from allyolo.catalog import Catalog
from allyolo.config import Config
from allyolo.web.app import create_app

PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc0000003010100c9fe92ef0000000049454e44ae426082")


def pics(d, *names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).parent.mkdir(parents=True, exist_ok=True)
        (d / n).write_bytes(PNG)


@pytest.fixture()
def roboflow(tmp_path):
    root = tmp_path / "ds"
    pics(root / "train" / "images", "a.png", "b.png", "c.png")
    pics(root / "valid" / "images", "d.png")
    (root / "train" / "labels").mkdir()
    (root / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.25 0.25 0.1 0.1\n")
    (root / "train" / "labels" / "b.txt").write_text("")
    (root / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\nnc: 2\nnames: ['gun', 'knife']\n")
    return root


def test_open_a_roboflow_dataset(roboflow):
    p = LB.Project(roboflow)
    assert p.names == ["gun", "knife"] and p.names_from == "data.yaml"
    assert set(p.splits) == {"train", "val"}
    assert p.splits["train"].files() == ["a.png", "b.png", "c.png"]
    assert p.splits["train"].labels == roboflow / "train" / "labels"
    assert p.splits["train"].layout == "yolo"


def test_open_the_yaml_itself_or_a_folder_without_one(roboflow, tmp_path):
    assert set(LB.Project(roboflow / "data.yaml").splits) == {"train", "val"}
    (roboflow / "data.yaml").unlink()
    p = LB.Project(roboflow)
    assert set(p.splits) == {"train", "val"} and p.names == [] and p.names_from == "none"


def test_a_plain_folder_of_pictures_with_no_labels_and_no_classes(tmp_path):
    pics(tmp_path / "photos", "x.jpg", "sub/y.png")
    (tmp_path / "photos" / "notes.txt").write_text("hello")
    p = LB.Project(tmp_path / "photos")
    sp = p.splits["all"]
    assert sp.layout == "plain" and sp.files() == ["sub/y.png", "x.jpg"]
    assert sp.label("sub/y.png") == tmp_path / "photos" / "labels" / "sub" / "y.txt"
    assert p.names == []
    rows = LB.listing(p, sp)["items"]
    assert [r[1] for r in rows] == [-1, -1]                     # no label file yet


def test_images_folder_without_splits(tmp_path):
    pics(tmp_path / "set" / "images", "a.png")
    p = LB.Project(tmp_path / "set")
    assert list(p.splits) == ["all"] and p.splits["all"].labels == tmp_path / "set" / "labels"


def test_classes_txt_is_read(tmp_path):
    pics(tmp_path / "images", "a.png")
    (tmp_path / "classes.txt").write_text("cat\ndog\n")
    assert LB.Project(tmp_path).names == ["cat", "dog"]


def test_nothing_to_label(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(LB.LabelError):
        LB.Project(tmp_path / "empty")
    with pytest.raises(LB.LabelError):
        LB.Project(tmp_path / "nope")


def test_read_label_boxes_polygons_and_odd_lines(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("0 0.5 0.5 0.2 0.2\n3 0.1 0.1 0.2 0.1 0.2 0.3\nnot a label\n1 0.5 0.5 0.1 0.1 0.9\n\n")
    boxes, polys, keep, mt = LB.read_label(f)
    assert boxes == [(0, 0.5, 0.5, 0.2, 0.2)]
    assert polys == [{"c": 3, "pts": [0.1, 0.1, 0.2, 0.1, 0.2, 0.3]}]
    assert len(keep) == 3 and mt is not None
    assert LB.read_label(tmp_path / "missing.txt") == ([], [], [], None)


def test_save_keeps_polygons_clamps_and_backs_up_the_original_once(roboflow):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    f = sp.label("a.png")
    f.write_text("0 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.2 0.1 0.2 0.3\n")
    _, _, _, mt = LB.read_label(f)
    mt2 = LB.write_label(p, sp, "a.png", [(1, 0.9, 0.9, 0.5, 0.5), (0, 0.5, 0.5, 0.0, 0.3)], mt)
    boxes, polys, keep, _ = LB.read_label(f)
    assert boxes == [(1, pytest.approx(0.825), pytest.approx(0.825), pytest.approx(0.35), pytest.approx(0.35))]      # clamped to the picture, the empty one dropped
    assert len(polys) == 1                                                                                          # the polygon survived
    bk = LB.backup_path(p, sp, "a.png")
    assert bk.read_text().startswith("0 0.5 0.5 0.2 0.2")
    LB.write_label(p, sp, "a.png", [], mt2)                                                                          # a second save does not replace the backup
    assert bk.read_text().startswith("0 0.5 0.5 0.2 0.2")
    assert not list(f.parent.glob(".tmp-*"))


def test_save_refuses_when_the_file_changed_on_disk(roboflow):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    _, _, _, mt = LB.read_label(sp.label("a.png"))
    sp.label("a.png").write_text("0 0.1 0.1 0.1 0.1\n")
    import os
    os.utime(sp.label("a.png"), ns=(1, 1))
    with pytest.raises(LB.Conflict):
        LB.write_label(p, sp, "a.png", [], mt)
    LB.write_label(p, sp, "a.png", [], mt, force=True)


def test_new_label_file_and_revert(roboflow):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    assert not sp.label("c.png").exists()
    LB.write_label(p, sp, "c.png", [(0, 0.5, 0.5, 0.3, 0.3)], None)
    assert sp.label("c.png").exists() and LB.has_backup(p, sp, "c.png")
    LB.revert_label(p, sp, "c.png")
    assert not sp.label("c.png").exists()                       # it had no label file before
    LB.write_label(p, sp, "a.png", [], LB.read_label(sp.label("a.png"))[3])
    LB.revert_label(p, sp, "a.png")
    assert len(LB.read_label(sp.label("a.png"))[0]) == 2
    with pytest.raises(LB.LabelError):
        LB.revert_label(p, sp, "d.png") if False else LB.revert_label(p, p.splits["val"], "d.png")


def test_an_empty_label_file_means_background(roboflow):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    rows = {r[0]: r[1] for r in LB.listing(p, sp)["items"]}
    assert rows == {"a.png": 2, "b.png": 0, "c.png": -1}


def test_classes_can_be_added_and_renamed_but_not_removed(roboflow):
    p = LB.Project(roboflow)
    LB.write_classes(p, ["pistol", "knife", "rifle"])
    import yaml
    d = yaml.safe_load((roboflow / "data.yaml").read_text())
    assert d["names"] == ["pistol", "knife", "rifle"] and d["nc"] == 3
    assert (roboflow / "data.yaml.allyolo-bak").exists()
    assert LB.Project(roboflow).names == ["pistol", "knife", "rifle"]
    with pytest.raises(LB.LabelError):
        LB.write_classes(p, ["pistol"])
    with pytest.raises(LB.LabelError):
        LB.write_classes(p, ["a", "A", "c"])
    with pytest.raises(LB.LabelError):
        LB.write_classes(p, ["a", "", "c"])


def test_classes_without_a_yaml_go_to_classes_txt(tmp_path):
    pics(tmp_path / "images", "a.png")
    p = LB.Project(tmp_path)
    LB.write_classes(p, ["cat"])
    assert (tmp_path / "classes.txt").read_text() == "cat\n"
    assert LB.Project(tmp_path).names == ["cat"]


def test_dict_names_keep_their_shape(tmp_path):
    pics(tmp_path / "images", "a.png")
    (tmp_path / "data.yaml").write_text("train: images\nnames:\n  0: a\n  1: b\n")
    p = LB.Project(tmp_path)
    assert p.names == ["a", "b"]
    LB.write_classes(p, ["a", "b", "c"])
    import yaml
    assert yaml.safe_load((tmp_path / "data.yaml").read_text())["names"] == {0: "a", 1: "b", 2: "c"}


def test_reviewed_state(roboflow):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    LB.set_reviewed(p, sp, "a.png", True)
    assert {r[0]: r[2] for r in LB.listing(p, sp)["items"]}["a.png"] == 1
    LB.set_reviewed(p, sp, "a.png", False)
    assert {r[0]: r[2] for r in LB.listing(p, sp)["items"]}["a.png"] == 0


# ------------------------------------------------------------------------------------------ suggestions
def test_tagging_match_swap_new():
    labels = [(0, 0.5, 0.5, 0.2, 0.2), (1, 0.2, 0.2, 0.1, 0.1)]
    props = [(0, 0.9, 0.5, 0.5, 0.2, 0.2), (0, 0.8, 0.2, 0.2, 0.1, 0.1), (1, 0.7, 0.8, 0.8, 0.1, 0.1)]
    assert PR.tag(labels, props) == [("match", 0), ("swap", 1), ("new", None)]
    assert PR.tag([], props) == [("new", None)] * 3


def _set(p, sid, data, **meta):
    d = PR.sets_dir(p) / sid
    d.mkdir(parents=True)
    (d / "preds.jsonl").write_text("".join(json.dumps({"i": k, "d": v}) + "\n" for k, v in data.items()))
    (d / "meta.json").write_text(json.dumps(dict({"id": sid, "status": "done", "title": sid, "images": len(data), "boxes": 0}, **meta)))


def test_listing_counts_disagreements_and_respects_confidence_and_dismissals(roboflow):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    _set(p, "s1", {"train/a.png": [[0, 0.9, 0.5, 0.5, 0.2, 0.2], [1, 0.6, 0.8, 0.8, 0.1, 0.1]], "train/c.png": [[0, 0.3, 0.5, 0.5, 0.2, 0.2]]})
    rows = {r[0]: r for r in LB.listing(p, sp, PR.Suggestions(p, "s1", 0.5))["items"]}
    assert rows["a.png"][3:5] == [1, 60] and rows["b.png"][3] == 0 and rows["c.png"][3] == 0       # c.png's suggestion is below 0.5
    rows = {r[0]: r for r in LB.listing(p, sp, PR.Suggestions(p, "s1", 0.1))["items"]}
    assert rows["c.png"][3] == 1
    LB.dismiss(p, "s1", sp, "a.png", [1])
    rows = {r[0]: r for r in LB.listing(p, sp, PR.Suggestions(p, "s1", 0.1))["items"]}
    assert rows["a.png"][3] == 0
    item = PR.Suggestions(p, "s1", 0.1).for_image(sp, "a.png", LB.read_label(sp.label("a.png"))[0])
    assert [(x["kind"], x["gone"]) for x in item] == [("match", False), ("new", True)]
    LB.dismiss(p, "s1", sp, "a.png", [1], undo=True)
    assert not PR.Suggestions(p, "s1").for_image(sp, "a.png", [])[1]["gone"]


def test_import_a_folder_of_txt_files(roboflow, tmp_path):
    p = LB.Project(roboflow)
    pred = tmp_path / "pred"
    (pred / "train").mkdir(parents=True)
    (pred / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2 0.91\n1 0.8 0.8 0.1 0.1\nbad line\n")
    meta = PR.import_folder(p, pred)
    assert meta["images"] == 1 and meta["boxes"] == 2 and PR.list_sets(p)[0]["id"] == meta["id"]
    got = PR.Suggestions(p, meta["id"]).props(p.splits["train"], "a.png")
    assert got[0][:2] == (0, 0.91) and got[1][1] == 1.0
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(LB.LabelError):
        PR.import_folder(p, empty)
    assert len(PR.list_sets(p)) == 1                                  # the failed import left nothing behind
    PR.delete_set(p, meta["id"])
    assert PR.list_sets(p) == []


def test_class_map_by_name_and_by_number():
    m, note = PR.class_map({0: "Gun", 1: "person", 2: "knife"}, ["gun", "knife"], False)
    assert m == {0: 0, 2: 1} and "1 of the model" in note
    m, note = PR.class_map({0: "a", 1: "b"}, ["x", "y"], False)
    assert m == {0: 0, 1: 1} and "numbers" in note
    m, note = PR.class_map({0: "a", 1: "b", 2: "c"}, ["x", "y"], False)
    assert m == {} and "None" in note


def test_finish_maps_classes_and_can_adopt_the_models(tmp_path):
    pics(tmp_path / "images", "a.png", "b.png")
    p = LB.Project(tmp_path)

    def raw(sid, names):
        d = PR.sets_dir(p) / sid
        d.mkdir(parents=True)
        (d / "raw.jsonl").write_text(json.dumps({"i": "all/a.png", "d": [[2, 0.9, 0.5, 0.5, 0.2, 0.2], [5, 0.5, 0.1, 0.1, 0.1, 0.1]]}) + "\n" + json.dumps({"i": "all/b.png", "d": []}) + "\n")
        (d / "names.json").write_text(json.dumps(names))
        (d / "list.tsv").write_text("")
    raw("m1", {"2": "bag", "5": "cat"})
    meta = PR.finish(p, "m1", adopt=True, title="m")
    assert p.names == ["bag", "cat"] and meta["boxes"] == 2 and meta["images"] == 2
    assert PR.Suggestions(p, "m1").props(p.splits["all"], "a.png")[0][0] == 0 and PR.Suggestions(p, "m1").props(p.splits["all"], "a.png")[1][0] == 1
    assert not (PR.sets_dir(p) / "m1" / "raw.jsonl").exists()
    raw("m2", {"2": "cat", "5": "dog"})                                 # now the project has classes: matched by name, the rest is left out
    meta = PR.finish(p, "m2", adopt=True)
    assert meta["boxes"] == 1 and meta["skipped"] == 1 and "not among yours" in meta["note"]
    raw("m3", {"2": "zzz", "5": "yyy", "7": "xxx"})
    with pytest.raises(LB.LabelError):
        PR.finish(p, "m3")
    assert not (PR.sets_dir(p) / "m3").exists()


# ------------------------------------------------------------------------------------------ the web API
@pytest.fixture()
def client(tmp_path, roboflow):
    (tmp_path / "allyolo.yaml").write_text(f"web:\n  roots: ['{tmp_path}']\n")
    cfg = Config(root=tmp_path)
    return TestClient(create_app(cfg, Catalog(cfg))), roboflow


def test_api_open_list_edit_save(client):
    c, root = client
    r = c.post("/api/label/open", json={"path": str(root)}).json()
    assert r["classes"] == ["gun", "knife"] and [s["id"] for s in r["splits"]] == ["train", "val"] and r["suggestions"] == []
    q = {"project": str(root), "split": "train"}
    rows = c.get("/api/label/images", params=q).json()
    assert [x[0] for x in rows["items"]] == ["a.png", "b.png", "c.png"] and rows["class_counts"] == {"0": 1, "1": 1}
    it = c.get("/api/label/item", params=dict(q, name="a.png")).json()
    assert len(it["boxes"]) == 2 and it["boxes"][0] == {"c": 0, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2} and it["path"].endswith("a.png")
    assert c.get("/api/media", params={"path": it["path"]}).status_code == 200
    body = dict(q, name="a.png", mtime=it["mtime"], boxes=it["boxes"] + [{"c": 1, "x": 0.7, "y": 0.7, "w": 0.1, "h": 0.1}])
    saved = c.put("/api/label/item", json=body).json()
    assert saved["n"] == 3 and saved["mtime"] != it["mtime"]
    stale = c.put("/api/label/item", json=body)
    assert stale.status_code == 409
    assert c.put("/api/label/item", json=dict(body, force=True)).status_code == 200
    assert c.post("/api/label/reviewed", json=dict(q, name="a.png", value=True)).json() == {"ok": True}
    assert c.get("/api/label/images", params=q).json()["items"][0][2] == 1
    assert c.post("/api/label/revert", json=dict(q, name="a.png")).status_code == 200
    assert len(c.get("/api/label/item", params=dict(q, name="a.png")).json()["boxes"]) == 2
    assert c.put("/api/label/classes", json={"project": str(root), "names": ["gun", "knife", "bag"]}).json()["classes"] == ["gun", "knife", "bag"]
    assert c.put("/api/label/classes", json={"project": str(root), "names": ["gun"]}).status_code == 400


def test_api_is_confined_to_the_web_roots_and_checks_names(client, tmp_path_factory):
    c, root = client
    out = tmp_path_factory.mktemp("elsewhere")
    pics(out, "z.png")
    assert c.post("/api/label/open", json={"path": str(out)}).status_code == 403
    assert c.post("/api/label/open", json={"path": ""}).status_code == 400
    assert c.get("/api/label/item", params={"project": str(root), "split": "train", "name": "../../valid/images/d.png"}).status_code == 400
    assert c.get("/api/label/item", params={"project": str(root), "split": "train", "name": "nope.png"}).status_code == 400
    assert c.get("/api/label/images", params={"project": str(root), "split": "nope"}).status_code == 400


def test_api_suggestions(client, tmp_path):
    c, root = client
    p = LB.Project(root)
    _set(p, "s1", {"train/a.png": [[0, 0.9, 0.5, 0.5, 0.2, 0.2], [1, 0.9, 0.8, 0.8, 0.1, 0.1]]}, title="Set one")
    q = {"project": str(root), "split": "train", "suggest": "s1", "conf": 0.5}
    rows = c.get("/api/label/images", params=q).json()["items"]
    assert rows[0][3] == 1 and rows[0][4] == 90
    it = c.get("/api/label/item", params=q).json() if False else c.get("/api/label/item", params=dict(q, name="a.png")).json()
    assert [(s["kind"], s["ref"]) for s in it["suggestions"]] == [("match", 0), ("new", None)]
    assert c.post("/api/label/dismiss", json={"project": str(root), "suggest": "s1", "split": "train", "name": "a.png", "idx": [1]}).json() == {"dismissed": [1]}
    assert c.get("/api/label/images", params=q).json()["items"][0][3] == 0
    saved = c.put("/api/label/item", json={"project": str(root), "split": "train", "name": "a.png", "mtime": it["mtime"], "boxes": it["boxes"], "suggest": "s1", "conf": 0.5}).json()
    assert saved["d"] == 0
    assert [s["title"] for s in c.get("/api/label/suggestions", params={"project": str(root)}).json()] == ["Set one"]
    pred = tmp_path / "preds"
    (pred / "train").mkdir(parents=True)
    (pred / "train" / "b.txt").write_text("0 0.5 0.5 0.2 0.2 0.8\n")
    assert c.post("/api/label/suggestions/import", json={"project": str(root), "path": str(pred)}).json()["boxes"] == 1
    assert c.delete("/api/label/suggestions", params={"project": str(root), "id": "s1"}).status_code == 200
    assert len(c.get("/api/label/suggestions", params={"project": str(root)}).json()) == 1


# ------------------------------------------------------------------------------------------ asking a model
def test_propose_job_picks_the_pictures_and_writes_the_list(roboflow, tmp_path):
    (tmp_path / "allyolo.yaml").write_text(f"web:\n  roots: ['{tmp_path}']\n")
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    p = LB.Project(roboflow)
    b = PR.propose_job(cfg, cat, p, {"model": "yolov8n", "split": "train", "scope": "unlabeled", "conf": 0.2, "device": "cpu"})
    assert b["count"] == 2                                             # a.png has boxes; b.png (empty file) and c.png (no file) have none
    lines = (b["out"] / "list.tsv").read_text().splitlines()
    assert [l.split("\t")[0] for l in lines] == ["train/b.png", "train/c.png"]
    assert b["job"]["list"].endswith("list.tsv") and b["job"]["conf"] == 0.2 and b["job"]["weights"].endswith("yolov8n.pt")
    LB.set_reviewed(p, p.splits["train"], "c.png", True)
    assert PR.propose_job(cfg, cat, p, {"model": "yolov8n", "split": "train", "scope": "unreviewed", "device": "cpu"})["count"] == 2
    assert PR.propose_job(cfg, cat, p, {"model": "yolov8n", "split": "train", "scope": "all", "device": "cpu"})["count"] == 3
    with pytest.raises(LB.LabelError):
        PR.propose_job(cfg, cat, p, {"model": "yolov8n", "split": "train", "scope": "all", "device": "cpu", "weights": str(tmp_path / "missing.pt")})
    with pytest.raises(LB.LabelError):
        PR.propose_job(cfg, cat, p, {"model": "nope", "split": "train"})


def test_propose_plan_refuses_folders_outside_the_web_roots(roboflow, tmp_path):
    from allyolo.web import installer
    (tmp_path / "allyolo.yaml").write_text("web:\n  roots: ['" + str(tmp_path / "ds") + "']\n")
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    with pytest.raises(installer.PlanError):
        installer.plan(cfg, cat, {"kind": "propose", "project": "/etc", "model": "yolov8n"})


# ------------------------------------------------------------------------------------------ edits in a separate folder, queue, export
def test_separate_workspace_never_touches_the_dataset(roboflow, tmp_path):
    p = LB.Project(roboflow)
    sp = p.splits["train"]
    before = (roboflow / "train" / "labels" / "a.txt").read_text()
    LB.set_workspace(p, tmp_path / "out")
    assert p.ws.separate and p.ws.flat is None                                    # two splits: <out>/labels/<split>/...
    boxes, _, _, mt = LB.read_current(p, sp, "a.png")
    assert len(boxes) == 2 and LB.write_mtime(p, sp, "a.png") is None             # read from the dataset, nothing written yet
    LB.write_label(p, sp, "a.png", boxes[:1], None)
    assert (roboflow / "train" / "labels" / "a.txt").read_text() == before
    assert (tmp_path / "out" / "labels" / "train" / "a.txt").exists()
    assert len(LB.read_current(p, sp, "a.png")[0]) == 1
    assert len(LB.original_boxes(p, sp, "a.png")) == 2
    st = LB.load_state(p)
    assert list(st["edited"]) == ["train/a.png"]
    log = [json.loads(l) for l in (tmp_path / "out" / "edits.jsonl").read_text().splitlines()]
    assert len(log[0]["before"]) == 2 and len(log[0]["after"]) == 1
    rows = {r[0]: r for r in LB.listing(p, sp)["items"]}
    assert rows["a.png"][1] == 1 and rows["a.png"][5] == 1 and rows["b.png"][5] == 0
    LB.write_label(p, sp, "a.png", LB.original_boxes(p, sp, "a.png"), LB.write_mtime(p, sp, "a.png"))      # back to the original: no longer 'edited'
    assert LB.load_state(p)["edited"] == {}
    LB.write_label(p, sp, "c.png", [(0, 0.5, 0.5, 0.3, 0.3)], None)               # a picture that had no label file
    assert LB.load_state(p)["edited"] == {"train/c.png": pytest.approx(LB.load_state(p)["edited"]["train/c.png"])}
    LB.revert_label(p, sp, "c.png")
    assert LB.load_state(p)["edited"] == {} and LB.read_current(p, sp, "c.png")[3] is None
    with pytest.raises(LB.LabelError):
        LB.revert_label(p, sp, "b.png")
    with pytest.raises(LB.LabelError):
        LB.set_workspace(p, roboflow)                                              # not the dataset itself


def test_the_label_tools_own_folder_is_continued(tmp_path):
    pics(tmp_path / "ds" / "train" / "images", "a.jpg", "b.jpg")
    pics(tmp_path / "ds" / "valid" / "images", "v.jpg")
    (tmp_path / "ds" / "train" / "labels").mkdir()
    (tmp_path / "ds" / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (tmp_path / "ds" / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\nnames: ['x', 'y']\n")
    out = tmp_path / "tool"
    (out / "labels").mkdir(parents=True)
    (out / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n")
    (out / "labels" / "b.txt").write_text("")
    (out / "state.json").write_text(json.dumps({"reviewed": {"a.jpg": 1.5}, "edited": {"a.jpg": 1.5}}))
    p = LB.Project(tmp_path / "ds")
    LB.set_workspace(p, out)
    assert p.ws.flat == "train"
    sp = p.splits["train"]
    assert len(LB.read_current(p, sp, "a.jpg")[0]) == 2
    st = LB.load_state(p)
    assert "train/a.jpg" in st["reviewed"] and "train/a.jpg" in st["edited"]
    LB.set_reviewed(p, sp, "b.jpg", True)
    LB.set_reviewed(p, p.splits["val"], "v.jpg", True)
    raw = json.loads((out / "state.json").read_text())
    assert set(raw["reviewed"]) == {"a.jpg", "b.jpg", "val/v.jpg"}               # the flat split keeps the plain names the tool wrote
    LB.write_label(p, sp, "b.jpg", [(1, 0.5, 0.5, 0.2, 0.2)], LB.write_mtime(p, sp, "b.jpg"))
    assert (out / "labels" / "b.txt").read_text().startswith("1 0.5")
    LB.write_label(p, p.splits["val"], "v.jpg", [(0, 0.5, 0.5, 0.2, 0.2)], None)
    assert (out / "labels" / "val" / "v.txt").exists()
    bad = tmp_path / "bad"
    (bad / "labels").mkdir(parents=True)
    (bad / "labels" / "zzz.txt").write_text("")
    with pytest.raises(LB.LabelError):
        LB.set_workspace(p, bad)


def test_default_workspace_protects_datasets_that_already_have_labels(roboflow, tmp_path):
    p = LB.Project(roboflow)
    assert not p.ws.configured
    LB.default_workspace(p)
    assert p.ws.separate and p.ws.out == roboflow / ".allyolo" / "edits"
    assert LB.Project(roboflow).ws.out == p.ws.out                                 # it is remembered
    pics(tmp_path / "bare", "x.png")
    q = LB.Project(tmp_path / "bare")
    LB.default_workspace(q)
    assert q.ws.configured and not q.ws.separate                                    # bare pictures are labelled in place
    LB.set_workspace(q, None)
    assert not LB.Project(tmp_path / "bare").ws.separate


def test_queue_from_csv_orders_and_describes(roboflow, tmp_path):
    from allyolo import queues as QU
    p = LB.Project(roboflow)
    csv_ = tmp_path / "proposals.csv"
    csv_.write_text("id,type,image,cls_old,cls_new,conf,note\nP1,add,c.png,,knife,0.930,\nP2,relabel,a.png,gun,knife,0.7,looks off\nP3,add,c.png,,gun,0.8,image has no labels\nP4,add,gone.png,,gun,0.9,\n")
    meta = QU.import_csv(p, "train", csv_)
    assert meta["images"] == 2 and meta["missing"] == 1 and meta["reasons"] == {"add": 1, "relabel": 1}
    q = QU.load(p, meta["id"])
    assert q.order == ["c.png", "a.png"] and q.info["c.png"][0] == pytest.approx(0.93)
    assert q.info["c.png"][2] == ["add knife conf 0.930", "add gun conf 0.8 image has no labels"] and q.info["a.png"][2] == ["relabel gun->knife conf 0.7 looks off"]
    items = LB.listing(p, p.splits["train"], queue=q)["items"]
    assert [r[0] for r in items] == ["c.png", "a.png"] and items[0][6] == pytest.approx(0.93) and items[1][7] == "relabel"
    assert [r[0] for r in LB.listing(p, p.splits["train"], queue=q, sort="priority")["items"]] == ["c.png", "a.png"]
    assert [r[0] for r in LB.listing(p, p.splits["train"], queue=q, include_all=True)["items"]] == ["c.png", "a.png", "b.png"]
    bad = tmp_path / "bad.csv"
    bad.write_text("name,x\na.png,1\n")
    with pytest.raises(LB.LabelError):
        QU.import_csv(p, "train", bad)
    assert QU.list_queues(p)[0]["id"] == meta["id"]
    QU.delete_queue(p, meta["id"])
    assert QU.list_queues(p) == []


def test_import_predictions_jsonl_in_pixels(roboflow, tmp_path):
    p = LB.Project(roboflow)
    f = tmp_path / "preds.jsonl"
    f.write_text(json.dumps({"img": "a.png", "w": 100, "h": 50, "preds": [[1, 0.88, 10, 5, 50, 25], [0, 0.4, -5, 0, 200, 60]]}) + "\n"
                 + json.dumps({"img": "nope.png", "w": 10, "h": 10, "preds": []}) + "\nnot json\n")
    meta = PR.import_jsonl(p, "train", f)
    assert meta["images"] == 1 and meta["boxes"] == 2 and meta["skipped"] == 1
    got = PR.Suggestions(p, meta["id"]).props(p.splits["train"], "a.png")
    assert got[0] == (1, 0.88, 0.3, 0.3, 0.4, 0.4) and got[1][2:] == (0.5, 0.5, 1.0, 1.0)
    f.write_text("nonsense\n")
    with pytest.raises(LB.LabelError):
        PR.import_jsonl(p, "train", f)


def test_export_full_and_edited_with_hard_links(roboflow, tmp_path):
    p = LB.Project(roboflow)
    LB.set_workspace(p, tmp_path / "out")
    sp = p.splits["train"]
    LB.write_label(p, sp, "a.png", [(1, 0.5, 0.5, 0.4, 0.4)], None)
    r = LB.export_dataset(p, "full")
    root = tmp_path / "out" / "export_full"
    assert r["images"] == 4 and r["edited"] == 1 and r["path"] == str(root)
    assert (root / "train" / "labels" / "a.txt").read_text().startswith("1 0.5")
    assert (root / "train" / "labels" / "c.txt").read_text() == "" and (root / "valid" / "images" / "d.png").exists()
    assert (root / "data.yaml").exists() and (root / "train" / "images" / "a.png").stat().st_ino == (roboflow / "train" / "images" / "a.png").stat().st_ino
    e = LB.export_dataset(p, "edited")
    assert e["images"] == 1 and sorted(x.name for x in (tmp_path / "out" / "export_edited" / "train" / "images").iterdir()) == ["a.png"]
    with pytest.raises(LB.LabelError):
        LB.export_dataset(p, "weird")


def test_api_workspace_queue_and_export(client, tmp_path):
    c, root = client
    r = c.post("/api/label/open", json={"path": str(root)}).json()
    assert r["workspace"]["mode"] == "separate" and r["queues"] == []                 # a dataset with labels is protected by default
    q = {"project": str(root), "split": "train"}
    it = c.get("/api/label/item", params=dict(q, name="a.png")).json()
    assert it["orig"] == it["boxes"] and it["edited"] is False and it["backup"] is False
    saved = c.put("/api/label/item", json=dict(q, name="a.png", mtime=it["mtime"], boxes=it["boxes"][:1])).json()
    assert saved["edited"] is True
    assert (root / "train" / "labels" / "a.txt").read_text().count("\n") == 2          # the dataset is untouched
    it = c.get("/api/label/item", params=dict(q, name="a.png")).json()
    assert len(it["orig"]) == 2 and len(it["boxes"]) == 1 and it["edited"] and it["backup"]
    csv_ = tmp_path / "q.csv"
    csv_.write_text("image,type,cls_new,conf\na.png,add,knife,0.9\n")
    m = c.post("/api/label/queue/import", json={"project": str(root), "split": "train", "path": str(csv_)}).json()
    rows = c.get("/api/label/images", params=dict(q, queue=m["id"])).json()["items"]
    assert [r[0] for r in rows] == ["a.png"] and rows[0][7] == "add"
    assert c.get("/api/label/item", params=dict(q, name="a.png", queue=m["id"])).json()["detail"] == ["add knife conf 0.9"]
    assert c.delete("/api/label/queue", params={"project": str(root), "id": m["id"]}).status_code == 200
    ex = c.post("/api/label/export", json={"project": str(root), "mode": "edited"}).json()
    assert ex["images"] == 1
    assert c.put("/api/label/workspace", json={"project": str(root), "out": None}).json()["mode"] == "inplace"
    assert c.put("/api/label/workspace", json={"project": str(root), "out": "/etc/x"}).status_code == 403
    assert c.post("/api/label/queue/import", json={"project": str(root), "path": "/etc/passwd"}).status_code == 403


def test_discover_finds_review_files_that_match_the_dataset(client, tmp_path):
    c, root = client
    work = tmp_path / "Weapons" / "relabel_compare" / "review_v13"
    work.mkdir(parents=True)
    (work / "proposals.csv").write_text("type,image,conf\nadd,a.png,0.9\nadd,c.png,0.8\nadd,other.png,0.5\n")
    (work / "elsewhere.csv").write_text("image\nnot-here.png\n")                      # names nothing in this dataset
    (work / "table.csv").write_text("a,b\n1,2\n")                                     # no image column
    (work / "preds.jsonl").write_text(json.dumps({"img": "b.png", "w": 10, "h": 10, "preds": []}) + "\n")
    (work / "log.jsonl").write_text(json.dumps({"event": "x"}) + "\n")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "skipped.csv").write_text("image\na.png\n")
    r = c.post("/api/label/discover", json={"project": str(root), "split": "train"}).json()
    got = {(f["kind"], f["name"]): f for f in r["found"]}
    assert set(got) == {("queue", "proposals.csv"), ("preds", "preds.jsonl")} and r["complete"]
    assert got[("queue", "proposals.csv")]["rows"] == 3 and got[("queue", "proposals.csv")]["matches"] == 2
    assert got[("queue", "proposals.csv")]["folder"] == "Weapons/relabel_compare/review_v13"
    assert r["total"] == 3 and r["found"][0]["name"] == "proposals.csv"                                    # best match first
