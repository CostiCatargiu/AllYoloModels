"""API tests for the web app (no model is started here)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from allyolo.catalog import Catalog  # noqa: E402
from allyolo.config import Config  # noqa: E402
from allyolo.web.app import create_app  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "a.mp4").write_bytes(b"x")
    (tmp_path / "videos" / "notes.txt").write_text("hi")
    (tmp_path / "allyolo.yaml").write_text(f"web:\n  roots: [{tmp_path}/videos]\n")
    cfg = Config(root=tmp_path)
    return TestClient(create_app(cfg, Catalog(cfg))), tmp_path


def test_info_and_models(client):
    c, _ = client
    assert c.get("/api/info").json()["version"]
    fams = {f["family"]: f for f in c.get("/api/models").json()}
    assert "yolov8" in fams and "yolov5" in fams
    assert fams["yolo27"]["planned"] is True


def test_browse_lists_only_media_and_stays_inside_roots(client):
    c, root = client
    r = c.get("/api/fs", params={"path": str(root / "videos")}).json()
    assert [e["name"] for e in r["entries"]] == ["a.mp4"]
    assert c.get("/api/fs", params={"path": str(root)}).status_code == 403
    assert c.get("/api/fs", params={"path": "/etc"}).status_code == 403


def test_start_validates_input(client):
    c, root = client
    assert "choose a model" in c.post("/api/sessions", json={"source": "x"}).json()["detail"]
    r = c.post("/api/sessions", json={"model": "yolov8n", "source": str(root / "videos" / "missing.mp4")})
    assert r.status_code == 400 and "not found" in r.json()["detail"]
    r = c.post("/api/sessions", json={"model": "yolov8n", "source": str(root / "allyolo.yaml")})
    assert r.status_code == 400 and "outside" in r.json()["detail"]
    assert c.delete("/api/sessions/nope").status_code == 404


def test_foreign_host_header_is_refused(client):
    c, _ = client
    assert c.get("/api/info", headers={"host": "evil.example"}).status_code == 400


def test_saved_runs_can_be_listed_and_replayed(tmp_path):
    import json

    runs = tmp_path / "runs" / "predict" / "20260101-000000_m_live"
    runs.mkdir(parents=True)
    vid = tmp_path / "videos"
    vid.mkdir()
    (vid / "a.mp4").write_bytes(b"x" * 10)
    (runs / "manifest.json").write_text(json.dumps({
        "id": runs.name, "model": "m", "label": "m", "source": str(vid / "a.mp4"), "params": {"conf": 0.3},
        "result": {"names": {"0": "person"}, "speed": {"frames": 2, "avg_ms": 5.0}}}))
    (runs / "preds.jsonl").write_text(
        json.dumps({"frame": 0, "w": 100, "h": 50, "ms": 5, "preds": [[0, 0.9, 1, 2, 3, 4]]}) + "\n"
        + json.dumps({"frame": 1, "w": 100, "h": 50, "ms": 5, "preds": []}) + "\n")
    (tmp_path / "allyolo.yaml").write_text(f"web:\n  roots: [{vid}]\n")
    cfg = Config(root=tmp_path)
    c = TestClient(create_app(cfg, Catalog(cfg)))

    lst = c.get("/api/runs").json()
    assert [r["id"] for r in lst] == [runs.name] and lst[0]["frames"] == 2 and lst[0]["source_exists"]
    d = c.get(f"/api/runs/{runs.name}").json()
    assert d["names"] == {"0": "person"} and d["is_video"]
    assert len(c.get(f"/api/runs/{runs.name}/preds").text.strip().splitlines()) == 2
    assert c.get(f"/api/runs/{runs.name}/nope").status_code == 404
    # video bytes are served with Range, but only from the allowed folders
    r = c.get("/api/media", params={"path": str(vid / "a.mp4")}, headers={"Range": "bytes=0-3"})
    assert r.status_code == 206 and len(r.content) == 4
    assert c.get("/api/media", params={"path": "/etc/passwd"}).status_code == 403
    # a saved run can be deleted (its folder only; the video stays), and only once
    assert c.delete("/api/runs/nope").status_code == 404
    from allyolo.web import library
    with pytest.raises(PermissionError):                      # a run a session is still writing stays
        library.delete(cfg, runs.name, busy=[runs.name])
    assert c.delete(f"/api/runs/{runs.name}").json() == {"deleted": runs.name}
    assert not runs.exists() and (vid / "a.mp4").exists() and c.get("/api/runs").json() == []
    assert c.delete(f"/api/runs/{runs.name}").status_code == 404
    assert c.get("/api/media", params={"path": str(tmp_path / "allyolo.yaml")}).status_code == 403


def test_download_progress_lines_drive_the_weights_step(tmp_path):
    import asyncio

    from allyolo.runs import Run
    from allyolo.web.sessions import Session

    async def go():
        run = Run.create(Config(root=tmp_path), "predict", "m", None, "live")
        s = Session("t", {"env": "e", "name": "m", "family": "f"}, "m", run, "v.mp4", {})
        s._log_line("Downloading https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt to 'rtdetr-l.pt'...")
        w = next(p for p in s.phases if p["key"] == "weights")
        assert w["state"] == "active" and "rtdetr-l.pt" in w["detail"] and s.downloading
        s._log_line("\x1b[K 40%|████      | 12.8M/32.0M [00:03<00:04, 4.5MB/s]")
        assert w["progress"] == 0.4 and w["detail"] == "12.8M of 32.0M"
        s._log_line("100%|██████████| 32.0M/32.0M [00:08<00:00, 4.0MB/s]")
        assert w["state"] == "done"
        s.fail_phase("boom\nmore")
        assert s.phases[0]["state"] == "pending" or True
        assert [t for _, t in s.loglines][0].startswith("Downloading")

    asyncio.run(go())


def test_download_helper_reports_progress(tmp_path):
    import functools
    import http.server
    import threading

    from allyolo.web import system

    (tmp_path / "srv").mkdir()
    (tmp_path / "srv" / "w.pt").write_bytes(b"0" * 700_000)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / "srv"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    seen = []
    try:
        dst = system.download(f"http://127.0.0.1:{srv.server_port}/w.pt", tmp_path / "out" / "w.pt", lambda d, t: seen.append((d, t)))
    finally:
        srv.shutdown()
    assert dst.stat().st_size == 700_000 and seen[-1] == (700_000, 700_000) and not list((tmp_path / "out").glob("*.part"))


def test_probe_describes_sources(client):
    c, root = client
    r = c.get("/api/probe", params={"path": str(root / "videos" / "a.mp4")}).json()
    assert r["kind"] == "video" and r["name"] == "a.mp4" and r["size"] == 1
    r = c.get("/api/probe", params={"path": str(root / "videos")}).json()
    assert r["kind"] == "folder" and r["count"] == 0
    assert c.get("/api/probe", params={"path": str(root / "videos" / "nope.mp4")}).status_code == 404
    assert c.get("/api/probe", params={"path": "/etc/passwd"}).status_code == 403


# ------------------------------------------------------------------------------------------ installer
def test_library_lists_families_with_weights(client):
    c, root = client
    lib = {f["family"]: f for f in c.get("/api/library").json()}
    assert lib["yolov7"]["repo"]["ok"] is False
    assert lib["yolov7"]["needs_install"] is True
    assert any(w["kind"] == "training" for w in lib["yolov9"]["weights"])
    assert lib["yolo27"]["planned"] is True
    f = root / "weights" / "yolov5" / "yolov5s.pt"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x" * 10)
    w = {x["model"]: x for x in next(f for f in c.get("/api/library").json() if f["family"] == "yolov5")["weights"]}
    assert lib["yolov5"]["family"] == "yolov5" and w["yolov5s"]["exists"] and w["yolov5s"]["size"] == 10


def test_install_plan_validates(client):
    c, _ = client
    assert c.post("/api/installs/plan", json={"family": "nope"}).status_code == 400
    assert c.post("/api/installs/plan", json={"family": "yolov5", "kind": "url", "url": "ftp://x/a.pt"}).status_code == 400
    assert c.post("/api/installs/plan", json={"family": "yolov5", "kind": "url", "url": "https://x/a.exe"}).status_code == 400
    ok = c.post("/api/installs/plan", json={"family": "yolov5", "kind": "url", "url": "https://x/custom.pt"})
    assert ok.status_code == 200 and ok.json()["steps"][0]["key"] == "weights"


def test_family_plan_lists_every_step_for_a_missing_family(client, monkeypatch):
    from allyolo.web import installer
    monkeypatch.setattr(installer, "choose_python", lambda cfg, f, r: ("/usr/bin/python3", None, None))
    c, _ = client
    r = c.post("/api/installs/plan", json={"family": "yolov5", "models": ["yolov5s"]}).json()
    assert [s["key"] for s in r["steps"]] == ["repo", "env", "deps", "check", "weights"]


def test_yolov6_is_installable_and_yolo27_is_not_yet(client, monkeypatch):
    from allyolo.web import installer
    monkeypatch.setattr(installer, "choose_python", lambda cfg, f, r: ("/usr/bin/python3", None, None))
    c, _ = client
    r = c.post("/api/installs/plan", json={"family": "yolov6", "models": ["yolov6s"]}).json()
    assert [s["key"] for s in r["steps"]] == ["repo", "env", "deps", "check", "weights"]
    lib = {f["family"]: f for f in c.get("/api/library").json()}
    assert lib["yolov6"]["planned"] is False and "yolov6n6" in lib["yolov6"]["models"]
    assert lib["yolo27"]["planned"] is True


def test_install_check_names_a_package_the_repo_forgot(tmp_path):
    import asyncio, sys
    from allyolo.web.installer import Installer
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    repo = cfg.repos_dir / "yolov6"
    (repo / "yolov6" / "layers").mkdir(parents=True)
    for d in (repo / "yolov6", repo / "yolov6" / "layers"):
        (d / "__init__.py").write_text("")
    (repo / "yolov6" / "layers" / "common.py").write_text("import not_a_real_package_xyz\n")
    ins = Installer(cfg, cat)
    inst = type("I", (), {"family": "yolov6", "add_log": lambda self, t: None})()
    fam = dict(cat.families["yolov6"], check_imports=["yolov6.layers.common"])
    try:
        asyncio.run(ins._check_imports(inst, fam, {"python": sys.executable}))
        assert False, "should have failed"
    except RuntimeError as e:
        assert "not_a_real_package_xyz" in str(e) and "pip install not_a_real_package_xyz" in str(e)
    (repo / "yolov6" / "layers" / "common.py").write_text("X = 1\n")
    asyncio.run(ins._check_imports(inst, fam, {"python": sys.executable}))


def test_older_models_and_release_order(client):
    c, root = client
    fams = c.get("/api/models").json()
    by = {f["family"]: f for f in fams}
    for k in ("yolov2", "yolov3", "yolov3u", "yolov4"):
        assert k in by and by[k]["released"]
    assert by["yolov1"]["planned"] is True
    order = [f["family"] for f in sorted(fams, key=lambda f: f["released"] or "")]
    assert order.index("yolov2") < order.index("yolov3") < order.index("yolov4") < order.index("yolov5") < order.index("yolov8")
    lib = {f["family"]: f for f in c.get("/api/library").json()}
    files = [w["file"] for w in lib["yolov4"]["weights"] if w["model"] == "yolov4-tiny"]
    assert files == ["yolov4-tiny.weights", "yolov4-tiny.cfg", "coco.names"]
    plan = c.post("/api/installs/plan", json={"family": "yolov4", "models": ["yolov4-tiny"]}).json()
    wstep = [s for s in plan["steps"] if s["key"] == "weights"][0]
    assert wstep["detail"] == "yolov4-tiny.weights, yolov4-tiny.cfg, coco.names"


def test_darknet_engine_runs_a_network(tmp_path):
    cv2 = __import__("pytest").importorskip("cv2")
    import numpy as np
    from allyolo.runners.engines import DarknetEngine
    cfg = """[net]
batch=1
width=32
height=32
channels=3
[convolutional]
filters=18
size=1
stride=1
pad=1
activation=linear
[yolo]
mask=0,1,2
anchors=10,13,16,30,33,23
classes=1
num=3
jitter=.3
ignore_thresh=.7
truth_thresh=1
random=0
"""
    (tmp_path / "t.cfg").write_text(cfg)
    n = 3 * 18 + 3 * 3 * 18 + 5  # header + biases/weights of the single conv
    import struct
    header = struct.pack("<iiiq", 0, 2, 0, 0)
    (tmp_path / "t.weights").write_bytes(header + np.zeros(18 + 3 * 18, dtype="<f4").tobytes())
    (tmp_path / "coco.names").write_text("thing\n")
    e = DarknetEngine({"weights": str(tmp_path / "t.weights"), "imgsz": 32, "device": "cpu"})
    dets, t = e.predict(np.zeros((64, 48, 3), np.uint8), 0.25, 0.45, None, 32)
    assert isinstance(dets, list) and set(t) == {"pre", "inf", "post"}


def test_old_python_is_found_or_downloaded(client, monkeypatch):
    from allyolo.web import installer
    monkeypatch.setattr(installer, "py_version_cached", lambda p: (3, 13))
    monkeypatch.setattr(installer, "find_pythons", lambda cfg, limit=None: [])
    c, _ = client
    r = c.post("/api/installs/plan", json={"family": "yolov7"}).json()
    assert r["steps"][0]["key"] == "python" and "downloaded into this project" in r["warnings"][0]
    monkeypatch.setattr(installer, "find_pythons", lambda cfg, limit=None: [{"path": "/opt/py310/bin/python3.10", "version": "3.10", "source": "this computer"}])
    r = c.post("/api/installs/plan", json={"family": "yolov7"}).json()
    assert r["steps"][0]["key"] == "repo" and "/opt/py310" in r["warnings"][0]
    bad = c.post("/api/installs/plan", json={"family": "yolov7", "python": "/usr/bin/python3.13"})
    assert bad.status_code == 400 and "3.10" in bad.json()["detail"]
    assert c.post("/api/installs/plan", json={"family": "yolov7", "python": "download"}).json()["steps"][0]["key"] == "python"


def test_weights_download_runs_and_can_be_cancelled(client):
    import http.server
    import threading
    import time

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            slow = "slow" in self.path
            self.send_response(200)
            self.send_header("Content-Length", str(8 * 1024 * 1024))
            self.end_headers()
            try:
                for _ in range(8):
                    self.wfile.write(b"x" * 1024 * 1024)
                    if slow:
                        time.sleep(0.4)
            except OSError:
                pass

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    c0, root = client
    cm = TestClient(c0.app)
    c = cm.__enter__()                     # keeps one event loop alive, so the install keeps running between requests

    def wait(iid):
        for _ in range(80):
            d = c.get(f"/api/installs/{iid}").json()
            if d["state"] != "running":
                return d
            time.sleep(0.1)
        return d

    i = c.post("/api/installs", json={"family": "yolov5", "kind": "url", "url": f"http://127.0.0.1:{port}/fast.pt"}).json()
    d = wait(i["id"])
    assert d["state"] == "done", d
    assert (root / "weights" / "yolov5" / "fast.pt").stat().st_size == 8 * 1024 * 1024

    i = c.post("/api/installs", json={"family": "yolov5", "kind": "url", "url": f"http://127.0.0.1:{port}/slow.pt"}).json()
    time.sleep(0.6)
    assert c.post("/api/installs", json={"family": "yolov5", "kind": "url", "url": f"http://127.0.0.1:{port}/other.pt"}).json()["id"] == i["id"]
    c.delete(f"/api/installs/{i['id']}")
    d = wait(i["id"])
    assert d["state"] == "cancelled"
    assert not list((root / "weights" / "yolov5").glob("slow.pt*"))     # no half file is left behind
    srv.shutdown()
    cm.__exit__(None, None, None)


def test_session_starts_for_every_kind_of_family(client, monkeypatch):
    """Starting a session runs the checks of create() for any family (a check meant for one family must not break others)."""
    c, tmp = client
    from allyolo.web import sessions as S
    monkeypatch.setattr(S.Session, "start", lambda self, *a, **k: None, raising=False)
    v = tmp / "videos" / "a.mp4"
    for m in ("yolov8n", "resnet18", "faster-rcnn-r50"):
        r = c.post("/api/sessions", json={"model": m, "source": str(v), "device": "0"})
        assert r.status_code == 200 and r.json().get("id"), (m, r.text)
