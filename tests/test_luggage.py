import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parent.parent

STUB = '''
import numpy as np


class _A:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class _Boxes:
    def __init__(self, rows):
        r = np.array(rows, dtype=float).reshape(-1, 6)
        self.xyxy, self.conf, self.cls = _A(r[:, :4]), _A(r[:, 4]), _A(r[:, 5])

    def __len__(self):
        return len(self.xyxy)


class _Res:
    def __init__(self, rows):
        self.boxes = _Boxes(rows) if rows else None


class YOLO:
    """Person model: a person stands by the bag for 6 s of video, walks off and is never seen again. Luggage model: a bag that stays."""
    def __init__(self, path):
        self.path = str(path)
        self.n = 0
        self.names = {0: "person"} if "person" in self.path else {0: "backpack", 1: "bag", 2: "trolley"}

    def predict(self, source=None, **kw):
        i, self.n = self.n, self.n + 1
        if "person" in self.path:
            if i < 60:
                x = 100 + i * 0.3
            elif i < 100:
                x = 118 + (i - 60) * 5
            else:
                return [_Res([])]
            return [_Res([[x, 60, x + 40, 200, 0.9, 0]])]
        return [_Res([[140, 170, 180, 200, 0.9, 1]])]
'''


@pytest.mark.parametrize("tracker,improve", [("ours", []), ("bytetrack", []), ("sort", []), ("ours", ["spawn", "unseen", "owner", "guard", "anchor"])])
def test_runner_runs_the_pipeline_headless_and_writes_everything(tmp_path, tracker, improve):
    stub = tmp_path / "stub" / "ultralytics"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text(STUB)
    vid = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    for i in range(300):
        f = np.full((240, 320, 3), 90, np.uint8)
        cv2.putText(f, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(f)
    w.release()
    run = tmp_path / "run"
    (tmp_path / "person.pt").write_text("")
    (tmp_path / "bag.pt").write_text("")
    job = {"video": str(vid), "luggage": str(tmp_path / "bag.pt"), "person": str(tmp_path / "person.pt"), "label": "test", "device": "cpu",
           "params": {"unattended_seconds": 5, "only_owners": 1, "clean_view": 1, "hide_labels": 1}, "tracker": tracker, "improve": improve, "dedupe": "on", "run_dir": str(run), "pythonpath": [str(tmp_path / "stub")],
           "reid_weights": str(tmp_path / "reid" / "none.pt")}
    jf = tmp_path / "job.json"
    jf.write_text(json.dumps(job))
    r = subprocess.run([sys.executable, str(ROOT / "allyolo" / "runners" / "luggage_runner.py"), str(jf)], capture_output=True, text=True, timeout=240)
    s = json.loads((run / "summary.json").read_text())
    assert r.returncode == 0 and s["status"] == "ok", r.stdout[-1500:] + r.stderr[-1500:]
    assert s["frames"] == 300 and s["tracker"] == tracker
    assert (run / "preview.jpg").is_file() and (run / "annotated.mp4").is_file() and (run / "events.json").is_file()
    assert "@@progress" in r.stdout
    assert len(s["alarms"]) == 1 and s["alarms"][0]["class"] in ("bag", "handbag", "backpack", "trolley")
    sys.path.insert(0, str(ROOT))
    from allyolo.web import luggage_stats
    stats = luggage_stats.compute(run)
    assert stats["frames"] == 300 and stats["pairs"]["alarmed"] == 1 and stats["bags"][0]["owner"] == 1
    assert stats["tracking"]["person"]["created"] >= 1 and len(stats["series"]["persons"]) == 30
    st = json.loads((run / "stories.json").read_text())
    kinds = [n["kind"] for n in st[0]["snaps"]]
    assert kinds == ["owner", "left", "alarm"] and all((run / n["file"]).is_file() for n in st[0]["snaps"])


def test_runner_names_the_missing_package(tmp_path):
    job = {"video": "x.avi", "luggage": "a.pt", "person": "b.pt", "run_dir": str(tmp_path / "r"), "pythonpath": []}
    jf = tmp_path / "job.json"
    jf.write_text(json.dumps(job))
    runner = str(ROOT / "allyolo" / "runners" / "luggage_runner.py")
    code = f"import sys, runpy; sys.modules['ultralytics'] = None; sys.argv = ['r', {str(jf)!r}]; runpy.run_path({runner!r}, run_name='__main__')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    s = json.loads((tmp_path / "r" / "summary.json").read_text())
    assert r.returncode == 1 and s["status"] == "error" and "ultralytics" in s["error"]


def test_patched_ultralytics_is_laid_over_the_installed_package(tmp_path, monkeypatch):
    import importlib
    import sys
    from allyolo.runners import luggage_runner as R
    base = tmp_path / "site" / "ultralytics"
    (base / "nn").mkdir(parents=True)
    (base / "__init__.py").write_text("")
    (base / "nn" / "block.py").write_text("OLD = 1\n")
    (base / "other.py").write_text("KEEP = 1\n")
    patch = tmp_path / "patch" / "ultralytics"
    (patch / "nn").mkdir(parents=True)
    (patch / "nn" / "block.py").write_text("OLD = 1\nclass DySample: pass\n")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    R.patched_ultralytics(patch, tmp_path / "cache")
    m = importlib.import_module("ultralytics.nn.block")
    assert hasattr(m, "DySample") and (tmp_path / "cache").glob("*/ultralytics/other.py")
    assert importlib.import_module("ultralytics.other").KEEP == 1
    for k in [k for k in sys.modules if k.startswith("ultralytics")]:
        del sys.modules[k]


def test_sort_and_bytetrack_keep_identities():
    import sys
    sys.path.insert(0, str(ROOT / "allyolo" / "pipeline"))
    import simple_trackers as T
    for kind in ("sort", "bytetrack"):
        t = T.Tracker(kind, max_age=10)
        ids = set()
        for i in range(30):
            a = [10 + i * 3, 20, 50 + i * 3, 120]        # two people walking in opposite directions
            b = [300 - i * 3, 20, 340 - i * 3, 120]
            hi, _ = t.update([a, b])
            ids.update(x for x in hi if x is not None)
        assert len(ids) == 2, (kind, ids)
    t = T.Tracker("bytetrack", max_age=10)
    box = [10, 10, 60, 110]
    for _ in range(5):
        hi, _ = t.update([box])
    tid = hi[0]
    _, lo = t.update([], [box])                          # weak detection only: ByteTrack keeps the id
    assert lo == [tid]
    t = T.Tracker("sort", max_age=10)
    for _ in range(5):
        hi, _ = t.update([box])
    _, lo = t.update([], [box])
    assert lo == []


def test_live_tracking_numbers_objects_per_class():
    import sys
    sys.path.insert(0, str(ROOT / "allyolo" / "runners"))
    sys.path.insert(0, str(ROOT / "allyolo" / "pipeline"))
    import live_worker as W
    for kind in ("sort", "bytetrack"):
        t = W.Tracking()
        t.reset(kind)
        seen = set()
        for i in range(12):
            dets = [(0, 0.9, 10 + 3 * i, 20, 60 + 3 * i, 120), (2, 0.8, 200, 50 - i, 260, 110 - i)]
            out = t.apply(dets, 0.5, i)
            seen |= {(d[0], d[6]["id"]) for d in out}
        assert len(seen) == 2, (kind, seen)
        again = t.apply(dets, 0.5, 11)               # the same frame again keeps the numbers
        assert {(d[0], d[6]["id"]) for d in again} == seen
        assert W.norm(again[0], 640, 480)[-1]["id"] >= 1


def test_dedupe_removes_duplicate_and_nested_boxes(monkeypatch):
    import sys
    import types
    stub = types.ModuleType("ultralytics")
    stub.YOLO = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "ultralytics", stub)
    monkeypatch.syspath_prepend(str(ROOT / "allyolo" / "pipeline"))
    sys.modules.pop("unattended_luggage", None)
    import unattended_luggage as U
    d = lambda b, c: {"bbox": np.array(b, float), "conf": c, "cls": 0}
    hi = [d([0, 0, 100, 200], 0.9), d([2, 2, 98, 198], 0.8), d([30, 40, 60, 80], 0.7), d([300, 0, 360, 100], 0.6)]
    lo = [d([1, 1, 99, 199], 0.2), d([310, 10, 350, 90], 0.15)]
    h, l = U.dedupe_dets(hi, lo, (0.5, 0.85))
    assert len(h) == 2 and len(l) == 0         # the twin, the box inside, and both weak copies are gone
    assert U.dedupe_dets(hi, lo, None) == (hi, lo)
    sys.modules.pop("unattended_luggage", None)


def test_improved_mode_confirms_new_ids_and_sees_occlusion(monkeypatch):
    U = pytest.importorskip("allyolo.pipeline.unattended_luggage")
    d = {"bbox": [10, 10, 50, 90], "conf": 0.5}
    monkeypatch.setattr(U, "IMPROVE", frozenset())
    assert U.spawn_confirmed("luggage", d, 0.0)  # paper behaviour: spawn at once
    monkeypatch.setattr(U, "IMPROVE", frozenset({"spawn"}))
    got = [U.spawn_confirmed("luggage", d, 1.0 + i * 0.02) for i in range(4)]
    assert got == [False, False, True, False]  # third sighting confirms; the next one starts over
    weak = {"bbox": [300, 10, 340, 90], "conf": 0.2}
    assert not any(U.spawn_confirmed("luggage", weak, 2.0 + i * 0.02) for i in range(6))  # never confident enough
    assert U.box_covered_by_people([0, 0, 10, 10], [{"bbox": [0, 0, 10, 5]}]) == 0.5
    assert U.box_covered_by_people([0, 0, 10, 10], []) == 0.0
    # only people in FRONT of a bag can hide it
    bag = [100, 100, 140, 160]
    assert U.box_blocked_by_front_people(bag, [{"bbox": [95, 20, 150, 150]}]) == 0.0  # standing behind it
    assert U.box_blocked_by_front_people(bag, [{"bbox": [95, 60, 150, 230]}]) > 0.9  # standing in front of it


def test_anchor_keeps_a_standing_bag_where_it_is():
    from allyolo.pipeline import unattended_luggage as U
    st = {"bbox": [100, 100, 140, 160], "last_seen_t": 10.0, "static_since": 2.0, "static_anchor": (120, 160)}
    far = {"bbox": [260, 100, 300, 160]}
    near = {"bbox": [108, 102, 146, 162]}
    old = U.IMPROVE
    try:
        U.IMPROVE = frozenset()
        assert U.reclaim_plausible("luggage", st, far, 14.0)  # paper: up to 3 diagonals
        U.IMPROVE = frozenset({"anchor"})
        assert not U.reclaim_plausible("luggage", st, far, 14.0)
        assert U.reclaim_plausible("luggage", st, near, 14.0)
    finally:
        U.IMPROVE = old
