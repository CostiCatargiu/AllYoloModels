import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "allyolo" / "runners"))
import slicing as S  # noqa: E402


class Fake:
    """Finds the bright 10x10 squares in whatever picture it gets, like a detector that only sees small things."""
    task = "detect"

    def __init__(self):
        self.calls = []

    def predict(self, img, conf, iou, classes, imgsz):
        self.calls.append(img.shape[:2])
        out = []
        ys, xs = np.nonzero(img[:, :, 0] > 200)
        # report each square from its own pixels (cut ones come out smaller, as with a real tile border)
        lab = {}
        for y, x in zip(ys, xs):
            lab.setdefault(0, []).append((y, x))              # one object per picture is enough here
        for pts in lab.values():
            a = np.array(pts)
            out.append((0, 0.9, float(a[:, 1].min()), float(a[:, 0].min()), float(a[:, 1].max() + 1), float(a[:, 0].max() + 1)))
        return out, {"pre": 1.0, "inf": 2.0, "post": 0.5}


def test_tiles_cover_the_picture_and_end_on_the_border():
    t = S.tiles(1000, 700, 400, 0.25)
    assert min(a for a, *_ in t) == 0 and max(c for _, _, c, _ in t) == 1000
    assert min(b for _, b, *_ in t) == 0 and max(d for *_, d in t) == 700
    assert all(c - a <= 400 and d - b <= 400 for a, b, c, d in t)
    for x in range(1000):                                       # no column is left out
        assert any(a <= x < c for a, _, c, _ in t)
    assert S.tiles(300, 200, 640, 0.2) == [(0, 0, 300, 200)]


def test_object_cut_by_a_tile_border_comes_back_as_one_box():
    img = np.zeros((200, 400, 3), np.uint8)
    img[95:105, 195:205] = 255                                  # sits exactly on the border of two tiles
    cfg = S.config({"size": 200, "overlap": 0.25})
    d, t = S.predict(Fake(), img, 0.25, 0.7, None, 640, cfg)
    assert len(d) == 1 and d[0][2:6] == (195.0, 95.0, 205.0, 105.0)
    assert t["inf"] > 2.0                                       # the time of every tile is added up


def test_coordinates_are_in_the_picture_not_in_the_tile():
    img = np.zeros((400, 800, 3), np.uint8)
    img[300:310, 700:710] = 255
    d, _ = S.predict(Fake(), img, 0.25, 0.7, None, 640, S.config({"size": 400, "overlap": 0.0}))
    assert len(d) == 1 and d[0][2:6] == (700.0, 300.0, 710.0, 310.0)


def test_merge_modes():
    a = (0, 0.9, 0, 0, 10, 10)
    b = (0, 0.6, 5, 5, 15, 15)
    c = (1, 0.8, 0, 0, 10, 10)
    assert len(S.merge([a, b, c], "nms", "iou", 0.1)) == 2
    m = S.merge([a, b], "nmm", "iou", 0.1)
    assert m == [(0, 0.9, 0, 0, 15, 15)]
    g = S.merge([a, b], "greedy_nmm", "ios", 0.2)
    assert g == [(0, 0.9, 0, 0, 15, 15)]
    assert len(S.merge([a, b], "greedy_nmm", "iou", 0.9)) == 2   # too little overlap: both stay


def test_extras_are_moved_and_a_merged_box_drops_them():
    d = (0, 0.9, 1, 1, 5, 5, {"s": [1, 1, 5, 1, 5, 5], "k": [2, 2, 0.9]})
    s = S._shift(d, 100, 10)
    assert s[6]["s"] == [101, 11, 105, 11, 105, 15] and s[6]["k"] == [102, 12, 0.9]
    assert len(S.merge([d, (0, 0.5, 2, 2, 6, 6)], "nmm", "iou", 0.1)[0]) == 6


def test_wrapper_passes_through_when_off_and_for_classifiers():
    f = Fake()
    img = np.zeros((100, 100, 3), np.uint8)
    S.Sliced(f, None).predict(img, 0.25, 0.7, None, 640)
    assert f.calls == [(100, 100)]
    f2 = Fake()
    f2.task = "classify"
    S.Sliced(f2, S.config({"size": 64})).predict(img, 0.25, 0.7, None, 640)
    assert f2.calls == [(100, 100)]


def test_too_many_tiles_is_refused_with_advice():
    import pytest
    with pytest.raises(ValueError, match="too many"):
        S.predict(Fake(), np.zeros((4000, 4000, 3), np.uint8), 0.25, 0.7, None, 640, S.config({"size": 128, "overlap": 0.5}))


def test_config():
    assert S.config(None) is None and S.config({"on": False}) is None
    c = S.config({"size": 10, "overlap": 5, "merge": "x"})
    assert c["size"] == 64 and c["overlap"] == 0.9 and c["merge"] == "greedy_nmm"


class StubLink:
    def __init__(self, params):
        self.params, self.stop, self.seek, self.dirty = params, False, None, False
        self.frames, self.events = [], []

    def send(self, kind, header, payload=b""):
        self.frames.append(header)

    def event(self, **kw):
        self.events.append(kw)


def _worker(tmp_path, monkeypatch, sl):
    import cv2
    import engines as EN
    import live_worker as LW
    img = np.zeros((400, 800, 3), np.uint8)
    img[195:205, 395:405] = 255                                  # on the border between two tiles
    d = tmp_path / "imgs"
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), img)
    fake = Fake()
    fake.names, fake.device_name = {0: "thing"}, "CPU"
    monkeypatch.setattr(EN, "load", lambda job: fake)
    link = StubLink({"slice": sl})
    job = {"source": str(d), "params": {"conf": 0.25, "iou": 0.7, "imgsz": 640, "loop": False, "realtime": False, "save_preds": False}}
    LW.run(job, link)
    return fake, link


def test_live_worker_slices_when_asked_and_sends_the_grid(tmp_path, monkeypatch):
    fake, link = _worker(tmp_path, monkeypatch, {"on": True, "size": 400, "overlap": 0.25})
    assert len(fake.calls) == 3 and all(c == (400, 400) for c in fake.calls)
    h = link.frames[0]
    assert len(h["grid"]) == 3 and len(h["dets"]) == 1
    assert abs(h["dets"][0][2] - 395 / 800) < 1e-3 and abs(h["dets"][0][4] - 405 / 800) < 1e-3


def test_live_worker_without_slicing_is_unchanged(tmp_path, monkeypatch):
    fake, link = _worker(tmp_path, monkeypatch, None)
    assert fake.calls == [(400, 800)] and "grid" not in link.frames[0]
