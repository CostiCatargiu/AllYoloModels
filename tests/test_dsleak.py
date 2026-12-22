"""Near-identical pictures across splits (leakage check) and the leakage-free export options."""
import time

import pytest

np = pytest.importorskip("numpy")
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from allyolo import dsinspect as DI  # noqa: E402
from allyolo import dsleak as DL  # noqa: E402
from allyolo.config import Config  # noqa: E402


def _scene(seed):
    """A random texture, so different scenes hash far apart."""
    rnd = np.random.default_rng(seed)
    small = rnd.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((128, 96), Image.BILINEAR), dtype=np.int16)


def _frame(base, k):
    """Frame k of a clip: the scene plus a little noise and a brightness step, as consecutive video frames differ."""
    rnd = np.random.default_rng(1000 + k)
    a = np.clip(base + rnd.integers(-3, 4, base.shape) + k, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def _clips(root, layout):
    """layout: {scene: {split: frames}} -> a YOLO dataset; every frame has one box of class scene % 2."""
    for sc, where in layout.items():
        base = _scene(sc)
        k = 0
        for sp, n in where.items():
            for _ in range(n):
                p = root / sp / "images" / f"s{sc}_f{k}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                _frame(base, k).save(p, quality=95)
                lab = root / sp / "labels" / f"s{sc}_f{k}.txt"
                lab.parent.mkdir(parents=True, exist_ok=True)
                lab.write_text(f"{sc % 2} 0.5 0.5 0.2 0.3\n")
                k += 1
    (root / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\nnames: [a, b]\npath: .\n")
    return root / "data.yaml"


LAYOUT = {0: {"train": 4, "val": 2}, 1: {"train": 3, "test": 1}, 2: {"train": 5}, 3: {"val": 3}, 4: {"test": 2},
          5: {"train": 2}, 6: {"train": 3}, 7: {"val": 1, "test": 1}, 8: {"train": 2}, 9: {"train": 4}}


@pytest.fixture()
def cfg(tmp_path):
    return Config(root=tmp_path / "home")


def test_hash_and_groups():
    a, b = _scene(1), _scene(2)
    h = [DL.dhash_image(_frame(a, 0)), DL.dhash_image(_frame(a, 3)), DL.dhash_image(_frame(b, 0))]
    near = bin(h[0] ^ h[1]).count("1")
    far = bin(h[0] ^ h[2]).count("1")
    assert near <= 5 < far
    g = DL.groups(h + [None, h[0]], 5)
    assert g[0] == g[1] == g[4] and g[2] != g[0] and g[3] is None
    g0 = DL.groups(h, 0)                                         # threshold 0: only identical hashes are linked
    assert (g0[0] == g0[1]) == (h[0] == h[1]) and g0[2] != g0[0]


def test_groups_match_brute_force():
    rnd = np.random.default_rng(0)
    base = rnd.integers(0, 2 ** 63, 40, dtype=np.int64).tolist()
    hs = []
    for v in base:                                               # each base with a few variants 0-7 bits away
        for _ in range(3):
            x = v
            for bit in rnd.choice(64, int(rnd.integers(0, 8)), replace=False):
                x ^= 1 << int(bit)
            hs.append(x)
    for t in (0, 3, 5, 8):
        g = DL.groups(hs, t)
        uf = list(range(len(hs)))

        def f(x):
            while uf[x] != x:
                x = uf[x]
            return x
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                if bin(hs[i] ^ hs[j]).count("1") <= t:
                    uf[f(i)] = f(j)
        same = {(i, j) for i in range(len(hs)) for j in range(len(hs)) if f(i) == f(j)}
        assert same == {(i, j) for i in range(len(hs)) for j in range(len(hs)) if g[i] == g[j]}


def test_check_finds_the_scenes_that_cross_splits(cfg, tmp_path):
    y = _clips(tmp_path / "ds", LAYOUT)
    r = DL.check(cfg, str(y), 5)
    assert r["pictures"] == sum(sum(v.values()) for v in LAYOUT.values())
    assert r["groups"] == len(LAYOUT)                            # one group per scene
    assert r["crossing"] == 3                                    # scenes 0, 1 and 7
    assert r["pairs"] == {"train–val": 1, "train–test": 1, "val–test": 1}
    assert r["leaking"] == {"val": 2, "test": 2}                 # the copies in the later split
    assert r["examples"][0]["size"] == 6
    r0 = DL.check(cfg, str(y), 0)                                # hashes are cached; with 0 bits few frames match
    assert r0["groups"] > r["groups"]


def test_export_keeps_groups_together_and_audits(cfg, tmp_path):
    y = _clips(tmp_path / "ds", LAYOUT)
    spec = {"ref": str(y), "out": "free", "classes": {}, "skip": ["unreadable"], "link": "copy",
            "split": {"mode": "resplit", "train": 0.7, "val": 0.15, "test": 0.15, "seed": 0, "stratify": True},
            "near": {"threshold": 5, "group": True}}
    info = DI.export(cfg, spec)
    assert info["leakage"]["crossing"] == 0 and info["leakage"]["groups"] == len(LAYOUT)
    out = DI.exports_dir(cfg) / "free"
    where = {}
    for sp in ("train", "val", "test"):
        for p in (out / sp / "images").glob("*.jpg") if (out / sp / "images").is_dir() else []:
            where.setdefault(p.name.split("_")[0], set()).add(sp)
    assert all(len(v) == 1 for v in where.values())              # every scene in one split only
    assert info["pictures"]["train"] >= 20
    # the plain random split of the same data leaks
    plain = DI.export(cfg, dict(spec, out="plain", near={"threshold": 5, "audit": True}))
    assert plain["leakage"]["crossing"] > 0


def test_export_drops_near_copies_and_samples_each_split(cfg, tmp_path):
    y = _clips(tmp_path / "ds", LAYOUT)
    spec = {"ref": str(y), "out": "kept", "classes": {}, "skip": ["unreadable"], "link": "copy", "split": {"mode": "keep"},
            "near": {"threshold": 5, "skip_leak": True}}
    info = DI.export(cfg, spec)
    assert info["left_out"]["near-copy of a picture in an earlier split"] == 4
    assert info["leakage"]["crossing"] == 0
    assert info["pictures"] == {"train": 23, "val": 4, "test": 2}
    half = DI.export(cfg, {"ref": str(y), "out": "half", "classes": {}, "skip": ["unreadable"], "link": "copy", "split": {"mode": "keep"},
                           "sample": {"percent": 50, "seed": 0, "balanced": False, "per_split": True}})
    assert half["pictures"] == {"train": 12, "val": 3, "test": 2}  # 23 / 6 / 4 frames -> half of each split


def test_leak_api(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from allyolo.catalog import Catalog
    from allyolo.web.app import create_app
    y = _clips(tmp_path / "ds", LAYOUT)
    (tmp_path / "allyolo.yaml").write_text(f"datasets:\n  clips: {y}\n")
    c = TestClient(create_app(Config(root=tmp_path), Catalog(Config(root=tmp_path))))
    assert c.get("/api/mydata/leak", params={"ref": "clips"}).json()["state"] == "idle"
    c.post("/api/mydata/leak", json={"ref": "clips", "threshold": 5})
    for _ in range(200):
        st = c.get("/api/mydata/leak", params={"ref": "clips"}).json()
        if st["state"] != "running":
            break
        time.sleep(0.05)
    assert st["state"] == "done" and st["report"]["crossing"] == 3 and st["threshold"] == 5
    assert "keys" not in st
    near = c.get("/api/mydata/pictures", params={"ref": "clips", "issue": "near-leak", "limit": 100}).json()
    assert near["total"] == 4 and {p["s"] for p in near["items"]} == {"val", "test"}
    assert c.get("/api/mydata/pictures", params={"ref": "clips", "issue": "near-leak", "split": "val"}).json()["total"] == 2


def test_check_data_near(tmp_path, capsys):
    from allyolo import cli
    y = _clips(tmp_path / "ds", LAYOUT)
    (tmp_path / "allyolo.yaml").write_text(f"datasets:\n  clips: {y}\n")
    import os
    old = os.environ.get("ALLYOLO_HOME")
    os.environ["ALLYOLO_HOME"] = str(tmp_path)
    try:
        cli.main(["check-data", "clips", "--near", "--list", "2"])
    except SystemExit:
        pass
    finally:
        if old is None:
            os.environ.pop("ALLYOLO_HOME", None)
        else:
            os.environ["ALLYOLO_HOME"] = old
    cap = capsys.readouterr()
    out = cap.out + cap.err
    assert "3 groups cross a split" in out and "2 in val" in out and "val/s0_f4.jpg" in out
