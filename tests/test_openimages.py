"""Open Images: chosen classes as a YOLO dataset, and OIDv4 ToolKit folders (nothing is downloaded: Google's lists and the
pictures are served by a fake)."""
import io
import json

import pytest

from allyolo import data as D
from allyolo import openimages as OI
from allyolo.config import Config

CAT, DOG, CAR = "/m/01yrx", "/m/0bt9lr", "/m/0k4j"
CLASSES = f"LabelName,DisplayName\n{CAT},Cat\n{DOG},Dog\n{CAR},Car\n/m/0dzct,Human face\n"
HEAD = "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside,XClick1X,XClick2X,XClick3X,XClick4X,XClick1Y,XClick2Y,XClick3Y,XClick4Y\n"


def box(i, m, x1=0.1, x2=0.5, y1=0.2, y2=0.6, group="0", dep="0"):
    return f"{i},xclick,{m},1,{x1},{x2},{y1},{y2},0,0,{group},{dep},0,-1,-1,-1,-1,-1,-1,-1,-1\n"


VAL = HEAD + box("a1", CAT) + box("a1", DOG, 0.6, 0.9) + box("b2", CAT) + box("c3", CAT, group="1") + box("d4", DOG) + box("e5", CAR) + box("gone", DOG)
LABELS = "ImageID,Source,LabelName,Confidence\na1,verification,/m/01yrx,1\nb2,verification,/m/01yrx,1\nb2,verification,/m/0bt9lr,1\nd4,verification,/m/0bt9lr,1\nf6,verification,/m/0bt9lr,0\n"
JPEG = b"\xff\xd8\xff\xe0fake jpeg"


class Resp(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture()
def net(monkeypatch):
    calls = []

    def fake(url, timeout=60):
        calls.append(url)
        if url == OI.CLASS_LISTS["boxes"] or url == OI.CLASS_LISTS["labels"]:
            return Resp(CLASSES.encode())
        if url in (OI.LISTS["boxes"]["validation"], OI.LISTS["boxes"]["train"]):
            return Resp(VAL.encode())
        if url in (OI.LISTS["labels"]["validation"], OI.LISTS["labels"]["train"]):
            return Resp(LABELS.encode())
        if "open-images-dataset" in url:
            if "/gone.jpg" in url:
                e = OSError("404")
                e.code = 404
                raise e
            return Resp(JPEG)
        raise AssertionError(url)
    monkeypatch.setattr(OI, "_get", fake)
    return calls


@pytest.fixture()
def cfg(tmp_path):
    return Config(root=tmp_path)


def test_class_names_are_found_in_any_case_and_wrong_ones_get_suggestions(cfg, net):
    assert [c["id"] for c in OI.find(cfg, ["cat", "Dog", CAR])] == [CAT, DOG, CAR]
    with pytest.raises(OI.OpenImagesError, match="did you mean Human face"):
        OI.find(cfg, ["face"])


def test_choose_takes_the_rarest_class_first_and_counts_shared_pictures():
    per = {"a": {"1", "2", "3", "4"}, "b": {"1", "9"}}
    got = OI.choose(per, 2)
    assert {"1", "9"} <= set(got) and len(set(got) & per["a"]) == 2
    assert OI.choose(per, None) == sorted(per["a"] | per["b"])


def test_boxes_become_a_yolo_dataset_and_the_lists_are_read_once(cfg, net):
    dest, meta = OI.get(cfg, ["Cat", "Dog"], splits=["validation"], limit=None, name="pets")
    assert meta["splits"] == {"val": 4} and meta["missing"] == {"val": 1}       # a1 b2 c3 d4; "gone" is not in the bucket
    lab = (dest / "labels" / "val" / "a1.txt").read_text().split("\n")
    assert lab[0] == "0 0.300000 0.400000 0.400000 0.400000" and lab[1].startswith("1 0.750000")
    assert not (dest / "labels" / "val" / "e5.txt").exists()                     # only a car: not chosen
    _, _, info = D.resolve(cfg, str(dest / "data.yaml"))
    assert info["names"] == ["Cat", "Dog"] and info["splits"]["val"]["images"] == 4
    n = sum(1 for u in net if u == OI.LISTS["boxes"]["validation"])
    OI.get(cfg, ["Cat", "Dog"], splits=["validation"], limit=None, name="pets", group_of=False)
    assert sum(1 for u in net if u == OI.LISTS["boxes"]["validation"]) == n      # the kept rows were used
    assert not (dest / "images" / "val" / "c3.jpg").exists()                     # its cat is a group-of box
    assert OI.list_downloads(cfg)[0]["name"] == "pets"
    with pytest.raises(OI.OpenImagesError, match="other classes"):
        OI.get(cfg, ["Car"], splits=["validation"], name="pets")


def test_image_labels_become_class_folders_without_pictures_of_two_classes(cfg, net):
    dest, meta = OI.get(cfg, ["Cat", "Dog"], kind="labels", splits=["train"], limit=10, name="pets-cls")
    assert sorted(p.name for p in (dest / "train" / "Cat").iterdir()) == ["a1.jpg"]
    assert sorted(p.name for p in (dest / "train" / "Dog").iterdir()) == ["d4.jpg"]       # b2 shows both, f6 is a "no"
    assert meta["left_out"] == {"train": 1} and meta["task"] == "classify"
    assert D.is_cls_root(dest)


def test_an_oidv4_toolkit_folder_is_converted(cfg, tmp_path):
    from PIL import Image
    oid = tmp_path / "OID" / "Dataset"
    for split, cls, stem, line in [("train", "Cat", "x1", "Cat 10 20 50 60"), ("train", "Human face", "x1", "Human face 0 0 20 20"),
                                   ("validation", "Cat", "y2", "Cat 0 0 100 100")]:
        d = oid / split / cls / "Label"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 80)).save(d.parent / f"{stem}.jpg")
        (d / f"{stem}.txt").write_text(line + "\n")
    dest, meta = OI.import_oid(cfg, tmp_path / "OID", name="oid-test")
    assert meta["classes"] == ["Cat", "Human face"] and meta["splits"] == {"train": 1, "val": 1}
    lab = sorted((dest / "labels" / "train" / "x1.txt").read_text().split())
    assert len((dest / "labels" / "train" / "x1.txt").read_text().splitlines()) == 2
    y2 = (dest / "labels" / "val" / "y2.txt").read_text().split()
    assert y2 == ["0", "0.500000", "0.500000", "1.000000", "1.000000"]           # clipped to the 100 x 80 picture
    assert json.loads((dest / OI.MARKER).read_text())["source"] == "OIDv4 ToolKit folder"
    assert lab


def test_the_web_job_runs_get_openimages_with_the_choices(cfg, net):
    from allyolo.web import benchdata as BD
    steps, warnings, title, result = BD.plan_openimages(cfg, None, {"classes": ["Cat", DOG], "splits": ["validation"], "limit": 50, "group_of": False})
    cmd = steps[0]["cmds"][0][0]
    assert cmd[3:6] == ["get-openimages", CAT, DOG] and "--no-group-of" in cmd and cmd[cmd.index("--limit") + 1] == "50"
    assert result == {"id": "oi:cat-dog-boxes", "name": "cat-dog-boxes", "openimages": True} and "validation" in warnings[0]
    with pytest.raises(Exception, match="train split"):
        BD.plan_openimages(cfg, None, {"classes": ["Cat"], "splits": ["validation"], "kind": "labels"})


def test_the_cli_lists_and_downloads(net, monkeypatch, capsys, tmp_path):
    from allyolo import cli
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    for argv in (["get-openimages", "--list", "ca"], ["get-openimages", "Cat,Dog", "--split", "validation", "--limit", "0", "--name", "pets"]):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 0
    assert "/m/0k4j" in capsys.readouterr().out
    assert (tmp_path / "datasets" / "openimages" / "pets" / "labels" / "val" / "a1.txt").exists()
