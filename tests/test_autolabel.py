"""Auto-label: class words, the run (with a stand-in model), thresholds, and the dataset / suggestions made from it."""
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PIL")
np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

from allyolo import autolabel as AL  # noqa: E402
from allyolo import dsinspect as DI  # noqa: E402
from allyolo import labeling as LB  # noqa: E402
from allyolo.config import Config  # noqa: E402

sys.path.insert(0, str(Path(AL.RUNNER).parent))
import zeroshot_runner as Z  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home/allyolo.yaml").write_text(f"web: {{roots: ['{tmp_path}']}}\n")
    return Config(root=tmp_path / "home")


def _pics(d, n, start=0):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (200, 100), (i * 9 % 255, start, 40)).save(d / f"p{i:02d}.jpg")


def _run(cfg, src, preds, classes=("bag", "person"), **meta):
    """A finished run, without a model: preds = {key: [[class, conf, cx, cy, w, h], ...]}."""
    proj = AL.project(cfg, str(src))
    d = AL.root(cfg) / "20260101-000000-test"
    d.mkdir(parents=True)
    (d / "list.tsv").write_text("".join(f"{LB.key(sp, n)}\t{sp.images / n}\n" for sp in proj.splits.values() for n in sp.files()))
    (d / "meta.json").write_text(json.dumps(dict({"id": d.name, "status": "running", "model": "yoloe-l", "title": "YOLOE-26 l", "source": str(proj.ref), "name": proj.name,
                                                  "classes": [{"name": c, "prompts": [c]} for c in classes], "start": 0.3, "floor": 0.05, "masks": False, "images": len(preds)}, **meta)))
    (d / "preds.jsonl").write_text("".join(json.dumps(dict({"i": k, "w": 200, "h": 100}, **(v if isinstance(v, dict) else {"d": v}))) + "\n" for k, v in preds.items()))
    AL.finish(d, True)
    return d.name


def test_class_words():
    c = AL.parse_classes([{"name": "trolley", "prompts": "suitcase,  rolling   bag, suitcase"}, {"name": "hand_bag"}, {"name": "", "prompts": ""}, {"prompts": "gun"}])
    assert c == [{"name": "trolley", "prompts": ["suitcase", "rolling bag"]}, {"name": "hand_bag", "prompts": ["hand bag"]}, {"name": "gun", "prompts": ["gun"]}]
    assert Z.prompts_of(c) == (["suitcase", "rolling bag", "hand bag", "gun"], [0, 0, 1, 2])
    for bad in ([], [{"name": " "}], [{"name": "a"}, {"name": "A"}]):
        with pytest.raises(AL.AutoError):
            AL.parse_classes(bad)


def test_one_object_is_kept_once():
    a = (0, 0.9, 10, 10, 60, 60)
    twin, other, far = (0, 0.5, 11, 11, 61, 61), (1, 0.7, 10, 10, 61, 60), (0, 0.4, 100, 10, 150, 60)
    assert Z.clean([twin, far, a, other]) == [a, far]
    assert Z.clean([twin, far, a, other], exclusive=False) == [a, other, far]


def test_line_is_clipped_and_normalised():
    r = Z.line("all/a.jpg", 200, 100, [(0, 0.5, -20, 0, 100, 50, {"s": [-20, 0, 100, 0, 100, 50]}), (1, 0.4, 5, 5, 5.2, 50)])
    assert r["d"] == [[0, 0.5, 0.25, 0.25, 0.5, 0.5]] and r["s"] == {"0": [0.0, 0.0, 0.5, 0.0, 0.5, 0.5]}


def test_every_model_has_a_runner_engine():
    assert {f["engine"] for f in AL.FAMILIES} == set(Z.ENGINES)
    assert all((f"{f['id']}-{f['default']}" if f["default"] else f["id"]) in AL.MODELS for f in AL.FAMILIES)
    assert all(f["floor"] < f["start"] for f in AL.FAMILIES)


def test_save_a_folder_as_a_new_dataset(cfg, tmp_path):
    _pics(tmp_path / "shots", 10)
    preds = {f"all/p{i:02d}.jpg": [[0, 0.8, 0.5, 0.5, 0.2, 0.4], [1, 0.35, 0.2, 0.2, 0.1, 0.1]] if i < 8 else [] for i in range(10)}
    rid = _run(cfg, tmp_path / "shots", preds)
    r = AL.result(cfg, rid)
    assert r["hist"][0][80] == 8 and r["hist"][1][35] == 8
    out = AL.save(cfg, rid, {"name": "my shots!", "thresholds": {"0": 0.5, "1": 0.4}, "val": 20})
    assert out["name"] == "my-shots" and out["boxes"] == 8 and out["pictures"] == {"train": 8, "val": 2}
    s = DI.scan(cfg, out["ref"])["summary"]
    assert s["names"] == ["bag", "person"] and s["boxes"] == 8 and not [i for i in s["issues"] if i["severity"] == "error"]
    assert sorted(x.name for x in (tmp_path / "shots").iterdir()) == [f"p{i:02d}.jpg" for i in range(10)]      # nothing beside the pictures
    assert [e["title"] for e in DI.list_exports(cfg)] == ["my-shots"] and AL.runs(cfg)[0]["saved"] == "my-shots"
    with pytest.raises(AL.AutoError):
        AL.save(cfg, rid, {"name": "my-shots"})
    only = AL.save(cfg, rid, {"name": "person", "thresholds": {"0": None, "1": 0.1}, "empty": False, "val": 0})
    assert only["names"] == ["person"] and only["pictures"] == {"train": 8}
    assert next((DI.exports_dir(cfg) / "person/train/labels").glob("*.txt")).read_text().startswith("0 0.2")
    with pytest.raises(AL.AutoError):
        AL.save(cfg, rid, {"name": "nothing", "thresholds": {"0": 0.99, "1": 0.99}})
    assert not (DI.exports_dir(cfg) / "nothing").exists()


def test_splits_and_outlines_are_kept(cfg, tmp_path):
    for sp in ("train", "valid", "test"):
        _pics(tmp_path / "ds" / sp / "images", 2, start=len(sp))
    tri = [0.1, 0.1, 0.5, 0.1, 0.5, 0.5]
    preds = {f"{s}/p0{i}.jpg": {"d": [[0, 0.8, 0.3, 0.3, 0.4, 0.4], [0, 0.7, 0.8, 0.8, 0.2, 0.2]], "s": {"0": tri}} for s in ("train", "val", "test") for i in range(2)}
    rid = _run(cfg, tmp_path / "ds", preds, classes=("bag",), masks=True)
    out = AL.save(cfg, rid, {"name": "seg", "outlines": True})
    assert out["pictures"] == {"train": 2, "val": 2, "test": 2}
    lines = (DI.exports_dir(cfg) / "seg/train/labels/p00.txt").read_text().splitlines()
    assert len(lines[0].split()) == 7 and len(lines[1].split()) == 9                        # the second had no outline: its box, as one
    assert DI.scan(cfg, out["ref"])["summary"]["task"] == "segment"


def test_suggestions_for_the_label_page(cfg, tmp_path):
    from allyolo import proposals as PR
    _pics(tmp_path / "ds/train/images", 2)
    (tmp_path / "ds/data.yaml").write_text("train: train/images\nnames: [Person, Bag]\n")
    rid = _run(cfg, tmp_path / "ds", {"train/p00.jpg": [[0, 0.8, 0.5, 0.5, 0.2, 0.2], [2, 0.9, 0.5, 0.5, 0.2, 0.2]], "train/p01.jpg": [[1, 0.2, 0.5, 0.5, 0.2, 0.2]]}, classes=("bag", "person", "gun"))
    r = AL.suggest(cfg, rid, {"thresholds": {"0": 0.3, "1": 0.3, "2": 0.3}})
    assert r["boxes"] == 1 and "gun" in r["note"]
    proj = LB.Project(tmp_path / "ds")
    assert PR.Suggestions(proj, r["set"]).props(proj.split("train"), "p00.jpg")[0][0] == 1              # "bag" is number 1 there
    assert proj.names == ["Person", "Bag"]


def test_picture_order_and_filter(cfg, tmp_path):
    _pics(tmp_path / "shots", 3)
    rid = _run(cfg, tmp_path / "shots", {"all/p00.jpg": [[0, 0.9, 0.5, 0.5, 0.2, 0.2]], "all/p01.jpg": [[0, 0.31, 0.5, 0.5, 0.2, 0.2], [1, 0.9, 0.5, 0.5, 0.2, 0.2]], "all/p02.jpg": [[0, 0.1, 0.5, 0.5, 0.2, 0.2]]})
    names = lambda **k: [x["i"][-7:-4] for x in AL.pictures(cfg, rid, {"0": 0.3, "1": 0.3}, **k)["items"]]  # noqa: E731
    assert names(sort="unsure") == ["p01", "p00", "p02"] and names(sort="many")[0] == "p01"
    assert names(cls="1") == ["p01"] and names(cls="none") == ["p02"]
    with pytest.raises(AL.AutoError):
        AL.picture_path(cfg, rid, "../../etc/passwd")
    for bad in ("..", "", "x/../.."):
        with pytest.raises(AL.AutoError):
            AL.delete(cfg, bad)


def test_the_web_app_runs_it(cfg, tmp_path, monkeypatch):
    """The whole way through the server, with a stand-in for the runner."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from allyolo.catalog import Catalog
    from allyolo.web.app import create_app
    _pics(tmp_path / "shots", 6)
    fake = tmp_path / "fake.py"
    fake.write_text("import json,sys\nj=json.load(open(sys.argv[1]))\nks=[l.split('\\t')[0] for l in open(j['list'])]\n"
                    "if j['classes'][0]['name']=='boom':\n    print('@@error '+json.dumps({'message':'the model said no'})); sys.exit(1)\n"
                    "open(j['out']+'/preds.jsonl','w').write(''.join(json.dumps({'i':k,'w':200,'h':100,'d':[[0,.6,.5,.5,.2,.2]]})+'\\n' for k in ks))\n"
                    "print('@@progress '+json.dumps({'done':len(ks),'of':len(ks),'boxes':len(ks)}))\n")
    with TestClient(create_app(cfg, Catalog(cfg))) as c:
        st = c.get("/api/autolabel").json()
        assert not st["env"]["ready"] and len(st["families"]) == len(AL.FAMILIES)
        body = {"kind": "autolabel", "source": str(tmp_path / "shots"), "model": "yoloe-s", "classes": [{"name": "bag"}], "sample": 4}
        assert "Install" in c.post("/api/installs", json=body).json()["detail"]
        monkeypatch.setattr(AL, "RUNNER", fake)
        monkeypatch.setattr(AL, "env_of", lambda cfg: {"python": sys.executable, "pythonpath": [], "source": "envs/zeroshot", "ready": True})
        monkeypatch.setattr(AL, "has_weights", lambda cfg, m: True)
        wd = AL.weights_dir(cfg)
        wd.mkdir(parents=True)
        for f in ("yoloe-26s-seg.pt", "mobileclip2_b.ts"):
            (wd / f).write_text("x")

        def go(b):
            i = c.post("/api/installs", json=b).json()
            for _ in range(100):
                i = c.get(f"/api/installs/{i['id']}").json()
                if i["state"] != "running":
                    return i
                time.sleep(0.05)
        assert c.get("/api/autolabel/look", params={"ref": str(tmp_path / "shots")}).json()["splits"][0]["images"] == 6
        assert c.get("/api/autolabel/look", params={"ref": "/etc"}).status_code == 400
        j = go(body)
        assert j["state"] == "done", j
        rid = j["result"]["run"]
        r = c.get(f"/api/autolabel/runs/{rid}").json()
        assert r["done"] == 4 and r["trial"] and r["total"] == 6
        p = c.post(f"/api/autolabel/runs/{rid}/pictures", json={"thresholds": {"0": 0.5}}).json()
        assert p["total"] == 4 and c.get(f"/api/autolabel/runs/{rid}/image", params={"key": p["items"][0]["i"], "w": 100}).headers["content-type"] == "image/jpeg"
        assert c.post(f"/api/autolabel/runs/{rid}/save", json={"name": "x", "thresholds": {"0": 0.5}}).json()["boxes"] == 4
        bad = go(dict(body, classes=[{"name": "boom"}]))
        assert bad["state"] == "error" and "said no" in bad["error"] and len(c.get("/api/autolabel").json()["runs"]) == 1
        assert c.post(f"/api/autolabel/runs/{rid}/delete").json() == {"ok": True}


def test_a_cancelled_run_keeps_what_it_has(cfg, tmp_path):
    _pics(tmp_path / "shots", 3)
    rid = _run(cfg, tmp_path / "shots", {"all/p00.jpg": [[0, 0.9, 0.5, 0.5, 0.2, 0.2]]}, images=3)
    d = AL.root(cfg) / rid
    with open(d / "preds.jsonl", "a") as fh:
        fh.write('{"i": "all/p01.jpg", "w": 20')                 # stopped in the middle of a line
    m = AL.finish(d, False, "stopped")
    assert m["status"] == "partial" and m["done"] == 1 and AL.result(cfg, rid)["hist"][0][90] == 1
    (d / "preds.jsonl").unlink()
    assert AL.finish(d, False) is None and not d.exists()         # nothing at all: no empty run is left behind


def test_install_plan_leaves_other_environments_alone(cfg, monkeypatch):
    monkeypatch.setattr(AL.ENVS, "torch_index_for_driver", lambda: "https://download.pytorch.org/whl/cu130")
    steps = AL.plan_install(cfg)
    cmds = [c for s in steps for c, _ in s["cmds"]]
    py = str(cfg.envs_dir / "zeroshot/bin/python")
    assert cmds[0][1:] == ["-m", "venv", str(cfg.envs_dir / "zeroshot")] and all(c[0] == py for c in cmds[1:])
    assert "https://download.pytorch.org/whl/cu130" in cmds[2] and not AL.env_of(cfg)["ready"]


# ------------------------------------------------------------------------------------------ numbers and comparisons
from allyolo import autometrics as AM  # noqa: E402


def test_ap_and_matching_by_hand():
    assert AM.ap([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx((51 * 1.0 + 50 * (2 / 3)) / 101)
    assert AM.ap([], 3) == 0 and AM.ap([(0.5, True)], 0) is None
    g = [(0, 0.1, 0.1, 0.3, 0.3), (0, 0.5, 0.5, 0.7, 0.7)]
    p = [(0, 0.9, (0.1, 0.1, 0.3, 0.3)), (0, 0.8, (0.11, 0.1, 0.3, 0.3)), (1, 0.7, (0.5, 0.5, 0.7, 0.7)), (0, 0.6, (0.52, 0.5, 0.7, 0.7))]
    assert AM.match(p, g) == [True, False, False, True]             # a second box on one object, and a wrong class, are mistakes


def _labelled(tmp_path):
    """Two pictures with labels (person, bag), one with an empty label file, one without any."""
    root = tmp_path / "ds"
    _pics(root / "train/images", 4)
    (root / "train/labels").mkdir()
    (root / "train/labels/p00.txt").write_text("0 0.3 0.3 0.2 0.2\n1 0.7 0.7 0.2 0.2\n")
    (root / "train/labels/p01.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    (root / "train/labels/p02.txt").write_text("")
    (root / "data.yaml").write_text("train: train/images\nnames: [Person, bag]\n")
    return root


def test_stats_and_accuracy_against_the_labels(cfg, tmp_path):
    root = _labelled(tmp_path)
    preds = {"train/p00.jpg": [[0, 0.9, 0.3, 0.3, 0.2, 0.2], [1, 0.4, 0.7, 0.7, 0.2, 0.2], [0, 0.35, 0.8, 0.2, 0.1, 0.1]],
             "train/p01.jpg": [[0, 0.8, 0.5, 0.5, 0.4, 0.4]], "train/p02.jpg": [[2, 0.9, 0.5, 0.5, 0.1, 0.1]], "train/p03.jpg": [[0, 0.9, 0.5, 0.5, 0.1, 0.1]]}
    rid = _run(cfg, root, preds, classes=("person", "bag", "gun"))
    s = AM.stats(cfg, rid, {"0": 0.3, "1": 0.3, "2": 0.3})
    assert s["objects"] == 6 and s["with_objects"] == 4 and s["distribution"][:4] == [0, 3, 0, 1]
    assert s["classes"][0]["objects"] == 4 and s["classes"][0]["review"] == 1 and s["classes"][0]["median_side"] == pytest.approx((800 ** 0.5 + 200 ** 0.5) / 2)    # sides 14, 14, 28, 57 px
    e = s["eval"]
    assert e["pictures"] == 3 and e["evaluated"] == [0, 1]                     # p03 has no label file; "gun" is not among the labels
    person = s["classes"][0]["eval"]
    assert (person["gt"], person["tp"], person["fp"], person["fn"]) == (2, 2, 1, 0) and person["r"] == 1.0
    assert s["classes"][1]["eval"]["tp"] == 1 and s["classes"][2]["eval"] is None
    assert e["total"]["tp"] == 3 and e["total"]["fp"] == 1 and e["total"]["map50"] == pytest.approx(1.0)
    hi = AM.stats(cfg, rid, {"0": 0.3, "1": 0.5, "2": 0.3})["eval"]["total"]
    assert hi["fn"] == 1 and hi["r"] == pytest.approx(2 / 3) and hi["map50"] == pytest.approx(1.0)      # AP50 does not depend on the slider
    assert AM.stats(cfg, rid, {"0": 0.3, "1": None, "2": 0.3})["eval"]["total"]["gt"] == 2              # a class switched off is not counted


def _member(cfg, src, rid, preds, gid, n, timing=None, **kw):
    proj = AL.project(cfg, str(src))
    d = AL.root(cfg) / rid
    d.mkdir(parents=True)
    (d / "list.tsv").write_text("".join(f"{LB.key(sp, x)}\t{sp.images / x}\n" for sp in proj.splits.values() for x in sp.files()))
    (d / "meta.json").write_text(json.dumps(dict({"id": rid, "status": "running", "model": f"m{n}", "title": f"Model {n}", "source": str(proj.ref), "name": proj.name,
                                                  "classes": [{"name": "person", "prompts": ["person"]}, {"name": "bag", "prompts": ["bag"]}], "start": 0.3, "floor": 0.05,
                                                  "masks": False, "images": len(preds), "total": len(preds), "trial": False, "created": "today", "group": gid, "group_index": n}, **kw)))
    (d / "preds.jsonl").write_text("".join(json.dumps({"i": k, "w": 200, "h": 100, "d": v}) + "\n" for k, v in preds.items()))
    if timing:
        (d / "stats.json").write_text(json.dumps(timing))
    AL.finish(d, True, keep=True)


def test_compare_two_models(cfg, tmp_path):
    root = _labelled(tmp_path)
    good = {"train/p00.jpg": [[0, 0.9, 0.3, 0.3, 0.2, 0.2], [1, 0.8, 0.7, 0.7, 0.2, 0.2]], "train/p01.jpg": [[0, 0.8, 0.5, 0.5, 0.4, 0.4]], "train/p02.jpg": [], "train/p03.jpg": []}
    poor = {"train/p00.jpg": [[0, 0.6, 0.3, 0.3, 0.2, 0.2]], "train/p01.jpg": [], "train/p02.jpg": [[1, 0.9, 0.5, 0.5, 0.3, 0.3]], "train/p03.jpg": [[0, 0.2, 0.5, 0.5, 0.3, 0.3]]}
    _member(cfg, root, "20260101-000000-aaaa", good, "g1", 0, {"run_s": 2.0, "images": 4, "device": "GPU"})
    _member(cfg, root, "20260101-000000-bbbb", poor, "g1", 1)
    gs = AL.groups(cfg)
    assert [g["id"] for g in gs] == ["g1"] and [r["title"] for r in gs[0]["runs"]] == ["Model 0", "Model 1"] and AL.runs(cfg) == []
    assert gs[0]["runs"][0]["classes"] == ["person", "bag"]                    # the result picker lists the members too
    c = AM.compare(cfg, ["20260101-000000-aaaa", "20260101-000000-bbbb"])
    a, b = c["models"]
    assert c["pictures"] == 4 and c["classes"] == ["person", "bag"] and c["evaluated"]["objects"] == 3
    assert a["objects"] == 3 and b["objects"] == 2 and a["per_image_s"] == 0.5 and b["per_image_s"] is None
    assert a["eval"]["total"]["f1"] == pytest.approx(1.0) and b["eval"]["total"]["tp"] == 1 and b["eval"]["total"]["fp"] == 1
    assert c["agreement"][0][1] == pytest.approx(2 * 1 / 5) and a["confirmed"] == pytest.approx(1 / 3)
    low = AM.compare(cfg, ["20260101-000000-aaaa", "20260101-000000-bbbb"], {"20260101-000000-bbbb": 0.1})
    assert low["models"][1]["objects"] == 3 and low["models"][1]["threshold"] == 0.1
    p = AM.compare_pictures(cfg, ["20260101-000000-aaaa", "20260101-000000-bbbb"], sort="disagree")
    assert p["items"][0]["i"] in ("train/p00.jpg", "train/p01.jpg", "train/p02.jpg") and p["items"][0]["disagree"] >= 1
    assert set(p["items"][0]["m"]) == {"20260101-000000-aaaa", "20260101-000000-bbbb"} and p["items"][0]["gt"] is not None
    miss = AM.compare_pictures(cfg, ["20260101-000000-aaaa", "20260101-000000-bbbb"], sort="missed")
    assert miss["total"] == 3 and miss["items"][0]["i"] != "train/p03.jpg"
    with pytest.raises(AL.AutoError):
        AM.compare(cfg, ["20260101-000000-aaaa"])
    AL.delete_group(cfg, "g1")
    assert AL.groups(cfg) == []


def test_compare_results_that_were_run_separately(cfg, tmp_path):
    root = _labelled(tmp_path)
    # the same model twice with other words, and a model that only looked for people, on part of the pictures
    a = {"train/p00.jpg": [[0, 0.9, 0.3, 0.3, 0.2, 0.2], [1, 0.4, 0.7, 0.7, 0.2, 0.2]], "train/p01.jpg": [[0, 0.8, 0.5, 0.5, 0.4, 0.4]], "train/p02.jpg": [], "train/p03.jpg": []}
    b = {"train/p00.jpg": [[0, 0.7, 0.3, 0.3, 0.2, 0.2], [0, 0.6, 0.8, 0.2, 0.1, 0.1]], "train/p01.jpg": [], "train/p02.jpg": []}
    _member(cfg, root, "20260101-000000-aaaa", a, None, 0)
    _member(cfg, root, "20260101-000000-bbbb", a, None, 0, created="2026-01-01 09:30")
    _member(cfg, root, "20260101-000000-cccc", b, None, 2, classes=[{"name": "Person", "prompts": ["man", "woman"]}])
    assert len(AL.runs(cfg)) == 3 and AL.groups(cfg) == []
    c = AM.compare(cfg, ["20260101-000000-aaaa", "20260101-000000-bbbb", "20260101-000000-cccc"])
    m0, m1, m2 = c["models"]
    assert c["pictures"] == 3 and c["classes"] == ["person", "bag"]                    # the shared pictures; "Person" is "person"
    assert m0["title"] != m1["title"] and m1["title"].endswith("09:30")                 # the same model twice is told apart
    assert m2["settings"]["words"] == {"Person": "man, woman"} and m2["settings"]["pictures"] == 3
    assert m2["eval"]["own"] == [0] and set(m2["eval"]["classes"]) == {"0"}            # not asked for bags: not counted against it
    assert m2["eval"]["total"]["gt"] == 2 and m2["eval"]["total"]["tp"] == 1 and m2["eval"]["total"]["fp"] == 1
    assert m0["eval"]["own"] == [0, 1] and m0["eval"]["total"]["gt"] == 3
    best = m0["eval"]["best"]                                                           # every box right: F1 1.0 up to the weakest one
    assert best["f1"] == pytest.approx(1.0) and best["t"] <= 0.4 and m0["eval"]["curve"][-1][2] < 1.0
    s = AM.stats(cfg, "20260101-000000-aaaa", {"0": 0.3, "1": 0.3})
    assert s["classes"][1]["eval"]["best"]["t"] <= 0.4 and s["classes"][1]["eval"]["best"]["f1"] == pytest.approx(1.0)
    _member(cfg, root, "20260101-000000-dddd", {"train/p03.jpg": []}, None, 3)
    with pytest.raises(AL.AutoError, match="no picture in common"):
        AM.compare(cfg, ["20260101-000000-cccc", "20260101-000000-dddd"])


def test_combine_results_keeps_what_enough_of_them_found(cfg, tmp_path):
    root = _labelled(tmp_path)
    person = [0, 0.3, 0.3, 0.2, 0.2]
    a = {"train/p00.jpg": [[0, 0.9, 0.3, 0.3, 0.2, 0.2], [1, 0.8, 0.7, 0.7, 0.2, 0.2], [0, 0.9, 0.9, 0.9, 0.05, 0.05]], "train/p01.jpg": [[0, 0.6, 0.5, 0.5, 0.4, 0.4]], "train/p02.jpg": []}
    b = {"train/p00.jpg": [[0, 0.6, 0.31, 0.3, 0.2, 0.2], [1, 0.1, 0.7, 0.7, 0.2, 0.2]], "train/p01.jpg": [[0, 0.5, 0.5, 0.52, 0.4, 0.4]], "train/p02.jpg": [[0, 0.7, 0.5, 0.5, 0.1, 0.1]]}
    c = {"train/p00.jpg": [], "train/p01.jpg": [[0, 0.4, 0.5, 0.5, 0.4, 0.4]], "train/p02.jpg": []}
    _member(cfg, root, "20260101-000000-aaaa", a, None, 0)
    _member(cfg, root, "20260101-000000-bbbb", b, None, 1)
    _member(cfg, root, "20260101-000000-cccc", c, None, 2, classes=[{"name": "person", "prompts": ["person"]}])
    ids = ["20260101-000000-aaaa", "20260101-000000-bbbb", "20260101-000000-cccc"]
    rid = AM.combine(cfg, ids, votes=2)
    _, meta, recs, paths = AL._load(cfg, rid)
    got = {r["i"]: r["d"] for r in recs}
    assert meta["model"] == "combined" and meta["title"] == "Combined: 2 of 3" and meta["combined"]["of"] == ids and len(paths) == 3
    # p00: the person A and B both found (fused, (0.9 + 0.6) / 3); A's lone small person is dropped; B's bag is under its 0.3
    assert [x[0] for x in got["train/p00.jpg"]] == [0] and got["train/p00.jpg"][0][1] == pytest.approx(0.5)
    assert got["train/p00.jpg"][0][2] == pytest.approx((0.9 * 0.3 + 0.6 * 0.31) / 1.5, abs=1e-5)
    assert len(got["train/p01.jpg"]) == 1 and got["train/p01.jpg"][0][1] == pytest.approx(0.5)      # all three: (0.6+0.5+0.4)/3
    assert got["train/p02.jpg"] == []                                                               # only B
    low = AM.combine(cfg, ids, {"20260101-000000-bbbb": 0.05}, votes=2)                            # B's weak bag now counts: A and B agree
    assert sorted(x[0] for x in {r["i"]: r["d"] for r in AL._load(cfg, low)[2]}["train/p00.jpg"]) == [0, 1]
    one = AM.combine(cfg, ids, votes=1)                                                             # 1 of 3: everything, overlaps merged
    assert len({r["i"]: r["d"] for r in AL._load(cfg, one)[2]}["train/p00.jpg"]) == 3
    assert AM.compare(cfg, ids[:2] + [rid])["models"][2]["eval"]["total"]["fp"] == 0                # it is a result like the others


def test_label_check_finds_what_the_labels_probably_miss(cfg, tmp_path):
    root = _labelled(tmp_path)
    preds = {"train/p00.jpg": [[0, 0.9, 0.3, 0.3, 0.2, 0.2],            # the labelled person: fine
                               [0, 0.85, 0.3, 0.31, 0.2, 0.2],          # a second box on it: the model's mistake, not shown
                               [0, 0.95, 0.7, 0.7, 0.2, 0.2],           # a "person" on the labelled bag: another class
                               [1, 0.8, 0.1, 0.9, 0.1, 0.1],            # a sure bag where nothing is labelled: missing
                               [1, 0.3, 0.9, 0.1, 0.1, 0.1]],           # missing too, but not sure enough
             "train/p01.jpg": [[0, 0.7, 0.67, 0.5, 0.4, 0.4]],          # the person, shifted: overlaps its label 0.4
             "train/p02.jpg": [[0, 0.9, 0.5, 0.5, 0.2, 0.2]],           # empty label file: missing
             "train/p03.jpg": [[0, 0.99, 0.5, 0.5, 0.2, 0.2]]}          # no label file: not checked
    rid = _run(cfg, root, preds, classes=("person", "bag"))
    c = AM.label_check(cfg, rid, {"0": 0.2, "1": 0.2}, sure=0.5)
    assert c["counts"] == {"missing": 2, "class": 1, "box": 1} and c["pictures"] == 3 and c["checked"] == 3
    first = c["items"][0]                                                   # surest first: p00 (0.95)
    assert first["i"] == "train/p00.jpg" and sorted(it["kind"] for it in first["items"]) == ["class", "missing"]
    cls = next(it for it in first["items"] if it["kind"] == "class")
    assert cls["label"] == "bag" and cls["box"][:2] == [0, 0.95] and len(first["labels"]) == 2
    box = next(p for p in c["items"] if p["i"] == "train/p01.jpg")["items"][0]
    assert box["kind"] == "box" and 0.3 <= box["overlap"] < 0.5
    only = AM.label_check(cfg, rid, {"0": 0.2, "1": 0.2}, sure=0.5, kind="missing")
    assert only["total"] == 2 and all(it["kind"] == "missing" for p in only["items"] for it in p["items"])
    assert AM.label_check(cfg, rid, {"0": 0.2, "1": 0.2}, sure=0.96)["pictures"] == 0


def test_a_comparison_goes_on_when_one_model_fails(cfg, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from allyolo.catalog import Catalog
    from allyolo.web.app import create_app
    _pics(tmp_path / "shots", 5)
    fake = tmp_path / "fake.py"
    fake.write_text("import json,sys,pathlib\nj=json.load(open(sys.argv[1]))\nks=[l.split('\\t')[0] for l in open(j['list'])]\n"
                    "if j['engine']=='owl':\n    print('@@error '+json.dumps({'message':'needs approval'})); sys.exit(1)\n"
                    "pathlib.Path(j['out'],'stats.json').write_text(json.dumps({'run_s':1.0,'images':len(ks),'device':'CPU','load_s':0.5}))\n"
                    "open(j['out']+'/preds.jsonl','w').write(''.join(json.dumps({'i':k,'w':200,'h':100,'d':[[0,.6,.5,.5,.2,.2]]})+'\\n' for k in ks))\n")
    monkeypatch.setattr(AL, "RUNNER", fake)
    monkeypatch.setattr(AL, "env_of", lambda cfg: {"python": sys.executable, "pythonpath": [], "source": "envs/zeroshot", "ready": True})
    wd = AL.weights_dir(cfg)
    wd.mkdir(parents=True)
    for f in ("yoloe-26s-seg.pt", "mobileclip2_b.ts", "yolov8s-worldv2.pt"):
        (wd / f).write_text("x")
    with TestClient(create_app(cfg, Catalog(cfg))) as c:
        body = {"kind": "autolabel", "source": str(tmp_path / "shots"), "models": ["yoloe-s", "owl-base", "world-s"], "classes": [{"name": "bag"}], "sample": 3}
        i = c.post("/api/installs", json=body).json()
        for _ in range(100):
            i = c.get(f"/api/installs/{i['id']}").json()
            if i["state"] != "running":
                break
            time.sleep(0.05)
        assert i["state"] == "done", i
        assert [s["state"] for s in i["steps"]] == ["done", "error", "done"] and "needs approval" in i["steps"][1]["detail"]
        g = c.get("/api/autolabel").json()["groups"]
        assert len(g) == 1 and [r["status"] for r in g[0]["runs"]] == ["done", "failed", "done"] and g[0]["images"] == 3
        ok = [r["id"] for r in g[0]["runs"] if r["status"] == "done"]
        cmp = c.post("/api/autolabel/compare", json={"runs": ok}).json()
        assert cmp["agreement"][0][1] == 1.0 and cmp["models"][0]["per_image_s"] == pytest.approx(1 / 3) and cmp["evaluated"] is None
        pics = c.post("/api/autolabel/compare/pictures", json={"runs": ok, "limit": 2}).json()
        assert pics["total"] == 3 and len(pics["items"]) == 2
        st = c.post(f"/api/autolabel/runs/{ok[0]}/stats", json={"thresholds": {"0": 0.5}}).json()
        assert st["objects"] == 3 and st["per_image_s"] == pytest.approx(1 / 3) and st["eval"] is None
        assert not list((AL.root(cfg) / ".lists").iterdir())
        assert c.post(f"/api/autolabel/groups/{g[0]['id']}/delete").json() == {"ok": True}
        assert c.get("/api/autolabel").json()["groups"] == []
