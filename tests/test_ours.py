import sys
from pathlib import Path
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from allyolo import ours as OURS  # noqa: E402
from allyolo.catalog import Catalog  # noqa: E402
from allyolo.config import Config  # noqa: E402
from allyolo.web.app import create_app  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "a.avi").write_bytes(b"x")
    (tmp_path / "allyolo.yaml").write_text(f"web:\n  roots: [{tmp_path}/videos]\nenvs:\n  yolov12: {{python: {sys.executable}}}\n")
    cfg = Config(root=tmp_path)
    return TestClient(create_app(cfg, Catalog(cfg))), tmp_path


def test_defaults_are_listed_and_a_model_can_be_added_and_removed(client):
    c, root = client
    items = c.get("/api/ours").json()["items"]
    assert {i["group"] for i in items} == {"Luggage", "Weapons"} and not any(i["exists"] for i in items)
    f = root / "mine.pt"
    f.write_bytes(b"x" * 10)
    assert c.post("/api/ours", json={"title": "My bag model", "path": str(root / "nope.pt"), "model": "yolo12s", "group": "Luggage"}).status_code == 400
    assert c.post("/api/ours", json={"title": "My bag model", "path": str(f), "model": "yolo12s", "group": "Luggage"}).status_code == 200
    assert c.post("/api/ours", json={"title": "My bag model", "path": str(f), "model": "yolo12s", "group": "Luggage"}).status_code == 400
    mine = [i for i in c.get("/api/ours").json()["items"] if i["user"]]
    assert len(mine) == 1 and mine[0]["exists"] and mine[0]["size"] == 10
    w = [x for x in c.get("/api/weights").json() if x["kind"] == "ours"]
    assert len(w) == 1 and w[0]["path"] == str(f) and w[0]["model"] == "yolo12s"
    assert c.post("/api/ours/delete", json={"id": "luggage-yolo12s"}).status_code == 400      # a built-in entry stays
    assert c.post("/api/ours/delete", json={"id": mine[0]["id"]}).status_code == 200
    assert not [i for i in c.get("/api/ours").json()["items"] if i["user"]]


def test_luggage_job_is_planned_checked_and_reported(client):
    c0, root = client
    cm = TestClient(c0.app)
    c = cm.__enter__()                     # one event loop stays alive, so the job keeps running between requests
    bag = root / "bag.pt"
    bag.write_bytes(b"x")
    base = {"kind": "luggage", "video": str(root / "videos" / "a.avi"), "luggage": str(bag), "model": "yolo12s", "device": "cpu"}
    assert "Choose a video" in c.post("/api/installs", json=dict(base, video="")).json()["detail"]
    assert "not found" in c.post("/api/installs", json=dict(base, video=str(root / "videos" / "x.avi"))).json()["detail"]
    assert "luggage model" in c.post("/api/installs", json=dict(base, luggage=str(root / "x.pt"))).json()["detail"]
    r = c.post("/api/installs", json=dict(base, params={"unattended_seconds": 99999, "conf_luggage": "0.3"}))
    assert r.status_code == 200, r.text
    iid = r.json()["id"]
    for _ in range(500):                      # the runner starts, finds no ultralytics in this interpreter and says so
        info = c.get(f"/api/installs/{iid}").json()
        if info["state"] != "running":
            break
        time.sleep(0.2)
    assert info["state"] == "error" and info["kind"] == "luggage"
    st = c.get("/api/luggage").json()
    run = st["runs"][0]
    assert run["id"] == info["result"]["run"] and run["state"] == "error" and run["params"] == {"unattended_seconds": 3600.0, "conf_luggage": 0.3}
    assert c.post("/api/luggage/delete", json={"id": run["id"]}).status_code == 200
    assert c.get("/api/luggage").json()["runs"] == []
    cm.__exit__(None, None, None)
    assert OURS.GROUPS


def test_architecture_is_inferred_from_the_file_name():
    from allyolo.catalog import Catalog
    from allyolo.config import Config
    from allyolo.web import luggage as LG
    import tempfile
    cat = Catalog(Config(root=Path(tempfile.mkdtemp())))
    assert LG.infer_arch(cat, "/x/Yolov12x_Arch+loss.pt") == "yolo12s"
    assert LG.infer_arch(cat, "/x/Yolo26x_Arch+loss.pt") == "yolo26s"
    assert LG.infer_arch(cat, "/x/whatever.pt") == "yolo12s"
