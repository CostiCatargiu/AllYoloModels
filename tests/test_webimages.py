"""Pictures from the web: the three sources' answers, licence filters, downloading into a collection, growing it."""
import csv
import io
import json
import random

import pytest
from PIL import Image

from allyolo import autolabel as AL
from allyolo import webimages as W
from allyolo.config import Config


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home/allyolo.yaml").write_text(f"web: {{roots: ['{tmp_path}']}}\n")
    return Config(root=tmp_path / "home")


def _jpg(seed, size=(400, 300)):
    """A picture with its own pattern (so the duplicate check tells them apart)."""
    rnd = random.Random(seed)
    im = Image.new("RGB", (16, 12))
    im.putdata([tuple(rnd.randrange(256) for _ in range(3)) for _ in range(16 * 12)])
    b = io.BytesIO()
    im.resize(size, Image.NEAREST).save(b, "JPEG")
    return b.getvalue()


def _ov(ids, page_count=1, lic="by"):
    return {"page_count": page_count, "results": [{"id": i, "title": f"t{i}", "url": f"https://img/{i}.jpg", "thumbnail": f"https://th/{i}", "width": 800, "height": 600,
                                                   "creator": "ann", "license": lic, "license_version": "2.0", "license_url": "https://cc/by", "foreign_landing_url": f"https://flickr/{i}",
                                                   "provider": "flickr"} for i in ids]}


def _wm(pages):
    return {"query": {"pages": {str(k): {"pageid": k, "index": n, "title": f"File:P{k}.jpg", "imageinfo": [{
        "url": f"https://up/orig/P{k}.jpg", "thumburl": f"https://up/thumb/a/ab/P{k}.jpg/320px-P{k}.jpg", "width": w, "height": 900, "mime": mime,
        "descriptionurl": f"https://commons/File:P{k}.jpg", "extmetadata": {"LicenseShortName": {"value": lic}, "LicenseUrl": {"value": "https://cc"},
                                                                           "Artist": {"value": "<a href='x'>Bob</a>"}, "ObjectName": {"value": f"Picture {k}"}}}]}
        for n, (k, w, mime, lic) in enumerate(pages)}}}


def test_the_sources_answers_and_licence_filters(monkeypatch):
    calls = []

    def fake(url, headers=None, gap=1.0, tries=3):
        calls.append((url, headers))
        if "openverse" in url:
            return _ov(["a1", "a2"], page_count=3, lic="by-nc")
        if "wikimedia" in url:
            return _wm([(1, 4000, "image/jpeg", "CC BY-SA 4.0"), (2, 600, "image/png", "Public domain"), (3, 900, "image/svg+xml", "CC0"), (4, 900, "image/jpeg", "GFDL")])
        return {"photos": [{"id": 7, "alt": "a dog", "photographer": "Cy", "url": "https://pexels/7", "width": 5000, "height": 3000,
                            "src": {"original": "https://images.pexels/7.jpeg", "medium": "https://images.pexels/7m.jpeg"}}], "next_page": "x"}
    monkeypatch.setattr(W, "get_json", fake)
    ov = W.search("openverse", "dog", 1, "open")
    assert [x["id"] for x in ov["items"]] == ["a1", "a2"] and ov["more"] and ov["items"][0]["licence"] == "CC BY-NC 2.0"
    assert W.search("openverse", "dog", 1, "commercial")["items"] == []               # by-nc is not for commercial use
    assert "license_type=commercial%2Cmodification" in calls[-1][0]
    W.search("openverse", "dog", 1, "pd")
    assert "license=cc0%2Cpdm" in calls[-1][0]
    wm = W.search("wikimedia", "dog", 1, "open", size=1280)
    assert [x["id"] for x in wm["items"]] == ["1", "2", "4"]                          # the svg is not a picture to train on
    big = wm["items"][0]
    assert big["url"] == "https://up/thumb/a/ab/P1.jpg/1280px-P1.jpg" and big["creator"] == "Bob" and big["title"] == "Picture 1"
    assert wm["items"][1]["url"] == "https://up/orig/P2.jpg"                          # small enough: the original
    assert [x["id"] for x in W.search("wikimedia", "dog", 1, "commercial")["items"]] == ["1", "2"]   # GFDL left out
    assert [x["id"] for x in W.search("wikimedia", "dog", 1, "pd")["items"]] == ["2"]
    assert "filetype%3Abitmap" in calls[-1][0]
    with pytest.raises(W.WebError, match="API key"):
        W.search("pexels", "dog", 1, "open")
    px = W.search("pexels", "dog", 1, "open", key="K")
    assert calls[-1][1] == {"Authorization": "K"} and px["items"][0]["url"].startswith("https://images.pexels/7.jpeg?") and px["items"][0]["licence_code"] == "pexels"
    assert W.search("pexels", "dog", 1, "pd", key="K")["items"] == []


def test_collect_into_a_dataset_and_grow_it(cfg, monkeypatch):
    pages = {"dog": [["d1", "d2", "d3", "d4"], ["d5", "d6"]], "trolley bag": [["t1", "t2"]], "rolling suitcase": [["dup", "t3"]]}
    blobs = {f"https://img/{i}.jpg": _jpg(n) for n, i in enumerate(["d1", "d2", "d3", "d4", "d5", "d6", "t1", "t2", "t3"])}
    blobs["https://img/dup.jpg"] = blobs["https://img/t1.jpg"]                    # the same picture under another id
    blobs["https://img/d2.jpg"] = _jpg(99, (120, 90))                             # too small
    blobs["https://img/d3.jpg"] = b"<html>gone</html>"                            # a dead link

    def fake_json(url, headers=None, gap=1.0, tries=3):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(url).query)
        lst = pages.get(q["q"][0], [])
        pg = int(q["page"][0])
        return _ov(lst[pg - 1] if pg <= len(lst) else [], page_count=len(lst))
    monkeypatch.setattr(W, "get_json", fake_json)
    monkeypatch.setattr(W, "get_bytes", lambda url, gap=0.2, limit=0: blobs[url])
    out = W.root(cfg) / "web-test"
    spec = {"classes": [{"name": "dog", "queries": ["dog"]}, {"name": "trolley", "queries": ["trolley bag", "rolling suitcase"]}],
            "count": 4, "sources": ["openverse"], "licence": "open", "exclude": ["openverse:d6"]}
    seen = []                                                             # 4 asked, 3 good ones each: every result is tried
    r = W.collect(spec, out, lambda f, t: seen.append(f))
    assert r["per_class"] == {"dog": 3, "trolley": 3} and r["stats"]["small"] == 1 and r["stats"]["broken"] == 1 and r["stats"]["copies"] == 1
    files = sorted(p.relative_to(out).as_posix() for p in (out / "train/images").rglob("*.jpg"))
    assert files == ["train/images/dog/openverse-d1.jpg", "train/images/dog/openverse-d4.jpg", "train/images/dog/openverse-d5.jpg",
                     "train/images/trolley/openverse-t1.jpg", "train/images/trolley/openverse-t2.jpg", "train/images/trolley/openverse-t3.jpg"]
    assert max(f for f in seen if f is not None) <= 1.0
    rows = list(csv.DictReader(open(out / "credits.csv", encoding="utf-8")))
    assert len(rows) == 6 and rows[0]["author"] == "ann" and rows[0]["licence"] == "CC BY 2.0" and rows[0]["page"] == "https://flickr/d1"
    assert "CC BY 2.0 | 6" in (out / "CREDITS.md").read_text()
    assert json.loads((out / "allyolo-export.json").read_text())["pictures"] == {"train": 6}
    look = AL.look(cfg, str(out / "data.yaml"))                                   # Auto-label reads it: classes from the search, no labels yet
    assert look["classes"] == ["dog", "trolley"] and look["splits"][0]["images"] == 6
    assert W.collections(cfg)[0]["pictures"] == {"dog": 3, "trolley": 3}
    # again with a new class: what is there is not downloaded again
    pages["cat"] = [["c1"]]
    blobs["https://img/c1.jpg"] = _jpg(50)
    r2 = W.collect({"classes": [{"name": "cat"}, {"name": "dog"}], "count": 2, "sources": ["openverse"]}, out)
    assert r2["per_class"] == {"cat": 1, "dog": 1} and r2["total"] == 8 and r2["stats"]["known"] >= 3          # d6 was only left out the first time
    assert json.loads((out / "webimages.json").read_text())["classes"] == ["dog", "trolley", "cat"]
    assert "found nothing new" in r2["short"]["dog"] and "in the dataset already" in r2["short"]["dog"]


def test_never_more_than_asked(cfg, monkeypatch):
    monkeypatch.setattr(W, "get_json", lambda url, headers=None, gap=1.0, tries=3: _ov([f"x{i}" for i in range(20)]))
    monkeypatch.setattr(W, "get_bytes", lambda url, gap=0.2, limit=0: _jpg(url))
    r = W.collect({"classes": [{"name": "dog"}], "count": 7, "sources": ["openverse"]}, W.root(cfg) / "seven")
    assert r["per_class"] == {"dog": 7} and len(list((W.root(cfg) / "seven/train/images/dog").glob("*.jpg"))) == 7


def test_planning_a_download(cfg):
    from allyolo.web.installer import PlanError
    with pytest.raises(PlanError, match="name"):
        W.plan(cfg, {"classes": [{"name": "dog"}], "sources": ["openverse"]})
    with pytest.raises(PlanError, match="API key"):
        W.plan(cfg, {"name": "x", "classes": [{"name": "dog"}], "sources": ["pexels"]})
    steps, warns, title, res = W.plan(cfg, {"name": "my web/set", "classes": [{"name": "dog", "queries": "dog, puppy"}], "sources": ["openverse", "pexels"],
                                            "keys": {"pexels": "SECRET"}, "count": 300})
    spec = json.loads(open(steps[0]["cmds"][0][0][-1]).read())
    assert res["name"] == "mywebset" and spec["classes"] == [{"name": "dog", "queries": ["dog", "puppy"]}] and "SECRET" not in json.dumps(spec)
    assert steps[0]["env_extra"]["ALLYOLO_KEY_PEXELS"] == "SECRET" and warns and title.startswith("Pictures from the web")


def test_a_rate_limited_source_stops_alone_and_says_so(cfg, monkeypatch):
    calls = {"ov": 0}

    def fake(url, headers=None, gap=1.0, tries=3):
        if "openverse" in url:
            calls["ov"] += 1
            raise W.RateLimited("api.openverse.org", 3600)
        return _wm([(k, 800, "image/jpeg", "CC BY 4.0") for k in range(1, 6)])
    monkeypatch.setattr(W, "get_json", fake)
    monkeypatch.setattr(W, "get_bytes", lambda url, gap=0.2, limit=0: _jpg(url))
    r = W.collect({"classes": [{"name": "bag", "queries": ["bag", "backpack"]}, {"name": "box"}], "count": 8, "sources": ["openverse", "wikimedia"]},
                  W.root(cfg) / "limited")
    assert calls["ov"] == 1 and r["blocked"] == ["openverse"] and len(r["notes"]) == 1 and "200 searches a day" in r["notes"][0]
    assert r["per_class"] == {"bag": 5, "box": 0}                 # Wikimedia went on (its 5 results were found again for box)
    assert "Openverse reached its limit" in r["short"]["bag"] and r["stats"]["repeats"] >= 5 and r["stats"]["known"] == 0


def test_daily_limit_is_not_waited_for(monkeypatch):
    import urllib.error
    slept = []
    monkeypatch.setattr(W.time, "sleep", lambda s: slept.append(s))

    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "40000"}, None)
    monkeypatch.setattr(W.urllib.request, "urlopen", refuse)
    with pytest.raises(W.RateLimited) as e:
        W.get_json("https://api.openverse.org/v1/images/?q=x", gap=0)
    assert e.value.wait == 40000 and not [s for s in slept if s > 5]


def test_preview_thumbnails_avoid_the_openverse_limit():
    assert W._thumb({"url": "https://live.staticflickr.com/6083/6036144711_e2c3f202c5_b.jpg", "thumbnail": "https://api.openverse.org/x/thumb/"}) == \
        "https://live.staticflickr.com/6083/6036144711_e2c3f202c5_m.jpg"
    assert W._thumb({"url": "https://upload.wikimedia.org/a.jpg", "thumbnail": "https://api.openverse.org/x/thumb/"}) == "https://api.openverse.org/x/thumb/"
