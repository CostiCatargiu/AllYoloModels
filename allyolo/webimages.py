"""Pictures from the web for a new dataset, through image services that state each picture's licence.

Sources (no scraping of search engines: their terms forbid it, and their pictures carry no licence one could cite):
  openverse  Openverse (WordPress): openly licensed pictures from Flickr, Wikimedia, museums ... No key. Anonymous use
             gives 20 results a page and a few hundred per search.
  wikimedia  Wikimedia Commons: free pictures only (no "non-commercial" licences). No key; a descriptive User-Agent.
  pexels     Pexels: free photos under the Pexels licence. A free API key; 200 requests an hour.
(Pixabay is left out on purpose: its API terms forbid systematic mass downloads.)

A collection is a dataset folder:  <name>/train/images/<class>/<source>-<id>.jpg, data.yaml with the classes and no
labels yet (Auto-label fills them), credits.csv (title, author, licence, links for every picture), CREDITS.md,
webimages.json (what was asked and what was downloaded, so the same collection can grow without duplicates) and
allyolo-export.json (so it shows on the Datasets page).
"""
import csv
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = "AllYolo/2.0 (dataset builder for research; https://github.com/; contact: the user of this installation)"
SOURCES = {
    "openverse": {"title": "Openverse", "key": False, "note": "Openly licensed pictures from Flickr, Wikimedia Commons, museums and more. No key needed.",
                  "terms": "https://docs.openverse.org/", "page": 20},
    "wikimedia": {"title": "Wikimedia Commons", "key": False, "note": "Free pictures only (public domain, CC0, CC BY, CC BY-SA). No key needed.",
                  "terms": "https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia", "page": 50},
    "pexels": {"title": "Pexels", "key": True, "note": "Free photos under the Pexels licence; a free API key from pexels.com/api.",
               "terms": "https://www.pexels.com/license/", "page": 80, "signup": "https://www.pexels.com/api/"},
}
LICENCES = {
    "open": "Any open licence (some forbid commercial use: fine for research)",
    "commercial": "Commercial use and changes allowed (CC0, CC BY, CC BY-SA, Pexels)",
    "pd": "Public domain only (CC0, public domain mark): no attribution needed",
}
PD = {"cc0", "pdm", "public domain", "pd"}


class WebError(Exception):
    pass


class RateLimited(WebError):
    """The service refuses more requests for now (HTTP 429). `wait`: seconds it asked to wait (0: not said)."""
    def __init__(self, host, wait):
        self.host, self.wait = host, wait
        super().__init__(f"{host} asks to slow down (too many requests)")


# Openverse without an account: 20 searches a minute and 200 a day (its x-ratelimit-*-anon_* headers); thumbnails count too
GAP = {"api.openverse.org": 3.2, "commons.wikimedia.org": 0.5, "api.pexels.com": 1.0}


# ------------------------------------------------------------------------------------------ HTTP (tests replace these)
_last = {}
_pace_lock = threading.Lock()


def _pace(host, gap):
    """At most one request to `host` every `gap` seconds: these are free services."""
    with _pace_lock:
        wait = _last.get(host, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()


def get_json(url, headers=None, gap=1.0, tries=3):
    host = urllib.parse.urlsplit(url).netloc
    gap = max(gap, GAP.get(host, 0))
    for k in range(tries):
        _pace(host, gap)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:                                      # too many requests: wait as asked (a minute at most), then again
                try:
                    wait = float(e.headers.get("Retry-After") or 0)
                except ValueError:
                    wait = 0
                if wait > 90 or k == tries - 1:                    # a daily limit, or still refused: this source is done for now
                    raise RateLimited(host, wait)
                time.sleep(max(wait, 20 * (k + 1)))
                continue
            if e.code in (401, 403):
                raise WebError(f"{host} refused the request ({e.code}): check the API key, or the service's limits for anonymous use.")
            if e.code == 400:
                return None                                        # Openverse: past the last page an anonymous search may see
            raise WebError(f"{host} answered {e.code} {e.reason}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if k < tries - 1:
                time.sleep(3 * (k + 1))
                continue
            raise WebError(f"Cannot reach {host}: {getattr(e, 'reason', e)}. Check the internet connection (or the proxy).")
    return None


def get_bytes(url, gap=0.2, limit=40 << 20):
    host = urllib.parse.urlsplit(url).netloc
    _pace(host, gap)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise WebError("too big")
    return data


# ------------------------------------------------------------------------------------------ the sources
def _strip(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(html or ""))).strip()


def _lic_ok(lic, want):
    """lic: a lower-case short licence name ("by-sa", "cc0", "pexels" ...)."""
    if want == "pd":
        return lic in PD
    if want == "commercial":
        return lic in PD or lic in ("by", "by-sa", "pexels") or lic.startswith(("cc by ", "cc-by", "cc by-sa", "cc-by-sa")) or lic in ("cc by", "cc by-sa")
    return True


def _thumb(r):
    """A small copy for the preview. Openverse's own thumbnails count against its limit for anonymous use, so Flickr pictures
    (most of Openverse) are shown in Flickr's 240 px size instead: the same file name with _m (staticflickr.com)."""
    u = str(r.get("url") or "")
    m = re.match(r"^(https://live\.staticflickr\.com/\d+/\d+_[0-9a-f]+)(?:_[a-z0-9])?\.jpg$", u)
    if m:
        return m.group(1) + "_m.jpg"
    return r.get("thumbnail") or u


def search(source, query, page=1, licence="open", key=None, thumb=320, size=1280):
    """One page of results -> {"items": [...], "more": bool}. Each item: id, source, title, creator, licence (short name),
    licence_url, page (the picture's own page), url (what is downloaded), thumb, w, h."""
    q = str(query or "").strip()
    if not q:
        return {"items": [], "more": False}
    if source == "openverse":
        p = {"q": q, "page": page, "page_size": SOURCES["openverse"]["page"], "mature": "false"}
        if licence == "commercial":
            p["license_type"] = "commercial,modification"
        elif licence == "pd":
            p["license"] = "cc0,pdm"
        d = get_json("https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(p), gap=1.0)
        if not d:
            return {"items": [], "more": False}
        out = []
        for r in d.get("results") or []:
            lic = str(r.get("license") or "").lower()
            if not r.get("url") or not _lic_ok(lic, licence):
                continue
            ver = r.get("license_version") or ""
            out.append({"id": str(r["id"]), "source": "openverse", "title": r.get("title") or "", "creator": r.get("creator") or "",
                        "licence": f"CC {lic.upper()} {ver}".strip() if lic not in PD else ("CC0" if lic == "cc0" else "Public domain"),
                        "licence_code": lic, "licence_url": r.get("license_url") or "", "page": r.get("foreign_landing_url") or "",
                        "url": r["url"], "thumb": _thumb(r), "w": r.get("width"), "h": r.get("height"),
                        "via": r.get("provider") or r.get("source") or ""})
        return {"items": out, "more": page < int(d.get("page_count") or 0)}
    if source == "wikimedia":
        n = SOURCES["wikimedia"]["page"]
        p = {"action": "query", "format": "json", "generator": "search", "gsrsearch": f"{q} filetype:bitmap", "gsrnamespace": 6,
             "gsrlimit": n, "gsroffset": (page - 1) * n, "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
             "iiurlwidth": thumb, "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ObjectName"}
        d = get_json("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(p), gap=0.5)
        pages = sorted(((d or {}).get("query") or {}).get("pages", {}).values(), key=lambda x: x.get("index", 0))
        out = []
        for pg in pages:
            ii = (pg.get("imageinfo") or [{}])[0]
            if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp") or not ii.get("url"):
                continue
            em = ii.get("extmetadata") or {}
            val = lambda k: _strip((em.get(k) or {}).get("value"))  # noqa: E731
            lic = val("LicenseShortName")
            code = "cc0" if lic.lower() in ("cc0", "cc-zero") else "pd" if "public domain" in lic.lower() or lic.lower() == "pd" else lic.lower()
            if not _lic_ok(code, licence):
                continue
            w, h = ii.get("width") or 0, ii.get("height") or 0
            big = ii["url"]
            if w > size:                                  # a scaled copy from the servers instead of a huge original
                big = re.sub(r"/\d+px-", f"/{size}px-", ii.get("thumburl") or "") or ii["url"]
                if "/thumb/" not in big:
                    big = ii["url"]
            out.append({"id": str(pg.get("pageid")), "source": "wikimedia", "title": val("ObjectName") or re.sub(r"^File:", "", pg.get("title", "")),
                        "creator": val("Artist"), "licence": lic or "see the page", "licence_code": code, "licence_url": val("LicenseUrl"),
                        "page": ii.get("descriptionurl") or "", "url": big, "thumb": ii.get("thumburl") or ii["url"], "w": w, "h": h, "via": "Wikimedia Commons"})
        return {"items": out, "more": bool((d or {}).get("continue"))}
    if source == "pexels":
        if not key:
            raise WebError("Pexels needs an API key (free at pexels.com/api).")
        if licence == "pd":
            return {"items": [], "more": False}           # the Pexels licence is not public domain
        n = SOURCES["pexels"]["page"]
        d = get_json("https://api.pexels.com/v1/search?" + urllib.parse.urlencode({"query": q, "per_page": n, "page": page}), headers={"Authorization": key}, gap=1.0)
        out = []
        for r in (d or {}).get("photos") or []:
            src = r.get("src") or {}
            out.append({"id": str(r["id"]), "source": "pexels", "title": r.get("alt") or "", "creator": r.get("photographer") or "",
                        "licence": "Pexels licence", "licence_code": "pexels", "licence_url": "https://www.pexels.com/license/", "page": r.get("url") or "",
                        "url": (src.get("original") or "") + f"?auto=compress&cs=tinysrgb&w={size}" if src.get("original") else src.get("large2x"),
                        "thumb": src.get("medium") or src.get("small"), "w": r.get("width"), "h": r.get("height"), "via": "Pexels"})
        return {"items": out, "more": bool((d or {}).get("next_page"))}
    raise WebError(f"unknown source {source!r}")


# ------------------------------------------------------------------------------------------ a collection on disk
def slug(s):
    s = re.sub(r"[^\w-]+", "_", str(s).strip().lower(), flags=re.UNICODE).strip("_")
    return s[:60] or "pictures"


def root(cfg):
    from allyolo import dsinspect as DI
    return DI.exports_dir(cfg)


def words_of(w):
    """{class: "word, word"}: every search word a class was downloaded with (in the order first asked), for Auto-label's
    word boxes. A class searched only by its own name gets none (Auto-label uses the name then)."""
    out = {}
    for a in w.get("asked") or []:
        for c in a.get("classes") or []:
            q = out.setdefault(c.get("name"), [])
            q += [x for x in c.get("queries") or [] if x and x not in q]
    return {k: ", ".join(v) for k, v in out.items() if k and v and v != [k]}


def collections(cfg):
    """The web collections so far (to add more to one)."""
    out = []
    d = root(cfg)
    if d.is_dir():
        for f in sorted(d.glob("*/webimages.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                w = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            n = {}
            for it in w.get("items", []):
                n[it["class"]] = n.get(it["class"], 0) + 1
            last = (w.get("asked") or [{}])[-1]
            out.append({"name": f.parent.name, "ref": str(f.parent / "data.yaml"), "classes": w.get("classes", []), "pictures": n,
                        "total": sum(n.values()), "updated": w.get("updated"), "words": words_of(w), "sources": sorted({it["source"] for it in w.get("items", [])}),
                        "last": {k: last.get(k) for k in ("when", "count", "kept", "short", "notes", "skipped")} if last else None})
    return out


def _dhash(im, size=8):
    from allyolo import dsleak as DL
    return DL.dhash_image(im, size)


def collect(spec, out_dir, on_progress=lambda f, text: None, stop=lambda: False, keys=None):
    """spec: {name, classes: [{name, queries: [..]}], count (per class), sources, licence, max_side, min_side, exclude: [source:id]}.
    Downloads into out_dir (adding to what is there). -> a summary."""
    from PIL import Image
    keys = keys or {}
    out = Path(out_dir)
    (out / "train" / "images").mkdir(parents=True, exist_ok=True)
    idx_f = out / "webimages.json"
    idx = json.loads(idx_f.read_text()) if idx_f.exists() else {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "classes": [], "items": [], "asked": []}
    have_ids = {f"{it['source']}:{it['id']}" for it in idx["items"]}
    have_hash = [int(it["hash"], 16) for it in idx["items"] if it.get("hash")]
    exclude = set(spec.get("exclude") or [])
    classes = [c for c in spec.get("classes") or [] if str(c.get("name") or "").strip()]
    if not classes:
        raise WebError("Name at least one class to search for.")
    sources = [s for s in spec.get("sources") or ["openverse", "wikimedia"] if s in SOURCES]
    for s in sources:
        if SOURCES[s]["key"] and not keys.get(s):
            raise WebError(f"{SOURCES[s]['title']} needs an API key.")
    want = max(1, min(5000, int(spec.get("count") or 100)))
    licence = spec.get("licence") if spec.get("licence") in LICENCES else "open"
    max_side, min_side = int(spec.get("max_side") or 1280), int(spec.get("min_side") or 256)
    near = int(spec.get("near", 4))                      # dHash bits: a picture this close to one already kept is a copy
    names = list(dict.fromkeys([*idx["classes"], *[c["name"].strip() for c in classes]]))
    lock = threading.Lock()
    stats = {"kept": 0, "copies": 0, "small": 0, "broken": 0, "known": 0, "repeats": 0, "searched": 0}
    per_class = {}
    kept_now = {}                                       # per class in this run: the parallel downloads stop at `want`

    def keep(it, cname):
        """Download, check and save one picture; True when it was kept."""
        with lock:
            if kept_now.get(cname, 0) >= want:
                return False
        try:
            data = get_bytes(it["url"])
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception:  # noqa: BLE001 - dead links, not pictures, too big: skipped
            with lock:
                stats["broken"] += 1
            return False
        if min(im.size) < min_side:
            with lock:
                stats["small"] += 1
            return False
        im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        h = _dhash(im)
        with lock:
            if kept_now.get(cname, 0) >= want:
                return False
            if any(bin(h ^ x).count("1") <= near for x in have_hash):
                stats["copies"] += 1
                return False
            have_hash.append(h)
            kept_now[cname] = kept_now.get(cname, 0) + 1
        rel = Path(slug(cname)) / f"{it['source']}-{slug(it['id'])}.jpg"
        dest = out / "train" / "images" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest, "JPEG", quality=92)
        with lock:
            idx["items"].append({"file": f"train/images/{rel.as_posix()}", "class": cname, "query": it["_q"], "source": it["source"], "id": it["id"],
                                 "title": it["title"][:300], "creator": it["creator"][:200], "licence": it["licence"], "licence_url": it["licence_url"],
                                 "page": it["page"], "url": it["url"], "via": it.get("via", ""), "w": im.size[0], "h": im.size[1], "hash": f"{h:016x}"})
            have_ids.add(f"{it['source']}:{it['id']}")
            stats["kept"] += 1
        return True

    total_want = want * len(classes)
    blocked, notes, short = {}, [], {}
    before = set(have_ids)                                # in the dataset before this run
    with ThreadPoolExecutor(4) as pool:
        for ci, c in enumerate(classes):
            cname = c["name"].strip()
            queries = [q.strip() for q in (c.get("queries") or [cname]) if str(q).strip()] or [cname]
            got = 0                                       # new pictures of this class in this run
            order = [(s, q) for q in queries for s in sources]
            page = {k: 1 for k in order}
            ended = set()                                 # searches with no more pages
            queue = []                                    # found, not tried yet: used before asking for another page
            had = 0                                       # results that are in the dataset already
            turn = 0
            while got < want and not stop():
                if not queue:
                    live = [k for k in order if k not in ended and k[0] not in blocked]
                    if not live:
                        break
                    s, q = live[turn % len(live)]
                    turn += 1
                    try:
                        res = search(s, q, page[(s, q)], licence, key=keys.get(s), size=max_side)
                    except RateLimited as e:
                        blocked[s] = e.wait
                        notes.append(f"{SOURCES[s]['title']} stopped taking searches ({'its limit of 20 a minute' if 0 < e.wait <= 90 else 'its daily limit for use without an account, 200 searches a day'}); "
                                     f"{'the other sources went on' if len(sources) > 1 else 'try again later'}.")
                        on_progress(None, notes[-1])
                        continue
                    except WebError as e:
                        if page[(s, q)] == 1 and len(order) == 1:
                            raise
                        ended.add((s, q))
                        notes.append(f"{SOURCES[s]['title']}, “{q}”: {e}")
                        on_progress(None, notes[-1])
                        continue
                    stats["searched"] += 1
                    page[(s, q)] += 1
                    if not res["more"]:
                        ended.add((s, q))
                    for it in res["items"]:
                        k = f"{it['source']}:{it['id']}"
                        if k in exclude:
                            continue
                        if k in have_ids:
                            stats["known" if k in before else "repeats"] += 1
                            had += k in before
                            continue
                        it["_q"] = q
                        have_ids.add(k)
                        queue.append(it)
                    continue
                batch, queue = queue[: max(1, want - got) + 2], queue[max(1, want - got) + 2:]    # a couple spare: some links are dead
                list(pool.map(lambda it: keep(it, cname), batch))
                got = kept_now.get(cname, 0)
                on_progress((ci + min(1.0, got / want)) / len(classes), f"{cname}: {got} of {want}")
            per_class[cname] = got
            if got < want and not stop():
                why = [SOURCES[x]["title"] + " reached its limit" for x in sources if x in blocked]
                rest = [SOURCES[x]["title"] for x in sources if x not in blocked]
                if rest:
                    words = ', '.join(f'“{q}”' for q in queries)
                    why.append(f"{', '.join(rest)} found nothing new for {words}: {had} of the pictures it found are in the dataset already"
                               if had else f"no more results from {', '.join(rest)} for {words}")
                short[cname] = "; ".join(why)
            if stop():
                break
    # the files that describe the collection
    idx["classes"] = names
    idx["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    idx["asked"].append({"when": idx["updated"], "classes": classes, "count": want, "sources": sources, "licence": licence, "kept": per_class,
                         "short": short, "notes": notes, "skipped": {k: stats[k] for k in ("copies", "small", "broken", "known")}})
    _write(out, idx)
    return {"kept": stats["kept"], "per_class": per_class, "stats": stats, "wanted": total_want, "stopped": stop(), "total": len(idx["items"]),
            "short": short, "notes": notes, "blocked": sorted(blocked)}


def _write(out, idx):
    from allyolo import dsinspect as DI
    (out / "webimages.json").write_text(json.dumps(idx, indent=1, ensure_ascii=False))
    names = idx["classes"]
    y = {"path": str(out), "train": "train/images", "nc": len(names), "names": names}
    (out / "data.yaml").write_text(DI.yaml.safe_dump(y, sort_keys=False, allow_unicode=True))
    with open(out / "credits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "title", "author", "licence", "licence_url", "page", "source", "via", "search"])
        for it in sorted(idx["items"], key=lambda x: x["file"]):
            w.writerow([it["file"], it["class"], it["title"], it["creator"], it["licence"], it["licence_url"], it["page"], it["source"], it["via"], it["query"]])
    by = {}
    for it in idx["items"]:
        by[it["licence"]] = by.get(it["licence"], 0) + 1
    md = ["# Credits", "", f"{len(idx['items'])} pictures collected with AllYolo from "
          + ", ".join(sorted({SOURCES[it['source']]['title'] for it in idx['items']})) + ".",
          "Each picture keeps its own licence; the list with authors and links is in credits.csv.", "",
          "| Licence | Pictures |", "|---|---|", *[f"| {k} | {v} |" for k, v in sorted(by.items(), key=lambda x: -x[1])], "",
          "When you publish this dataset or pictures from it, credit the authors as their licence asks (title, author, source, licence).",
          "Pictures under a non-commercial (NC) licence must not be used commercially; no-derivatives (ND) ones must not be changed."]
    (out / "CREDITS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pics = len(idx["items"])
    (out / "allyolo-export.json").write_text(json.dumps({"source": "web", "source_name": "Pictures from the web", "created": idx["created"],
                                                         "names": names, "pictures": {"train": pics}, "spec": {"web": idx["asked"]}}, indent=1))


# ------------------------------------------------------------------------------------------ planning a job
def plan(cfg, req):
    """-> steps, warnings, title, result for the job list (the download runs as `allyolo web-images spec.json`)."""
    import sys
    import uuid
    from allyolo.web.installer import PlanError
    name = "".join(ch for ch in str(req.get("name") or "").strip() if ch.isalnum() or ch in "-_.")
    if not name:
        raise PlanError("Give the new dataset a name.")
    classes = [{"name": str(c.get("name") or "").strip(), "queries": [q.strip() for q in (c.get("queries") if isinstance(c.get("queries"), list) else str(c.get("queries") or "").split(",")) if q.strip()]}
               for c in req.get("classes") or []]
    classes = [c for c in classes if c["name"]]
    if not classes:
        raise PlanError("Name at least one class to search for.")
    sources = [s for s in req.get("sources") or [] if s in SOURCES]
    if not sources:
        raise PlanError("Choose at least one source.")
    keys = {s: str((req.get("keys") or {}).get(s) or "").strip() for s in sources if SOURCES[s]["key"]}
    for s, k in keys.items():
        if not k:
            raise PlanError(f"{SOURCES[s]['title']} needs an API key (free: {SOURCES[s].get('signup', '')}).")
    dest = root(cfg) / name
    if dest.exists() and any(dest.iterdir()) and not (dest / "webimages.json").exists():
        raise PlanError(f"{dest} exists already and is not a web collection: choose another name.")
    count = max(1, min(5000, int(req.get("count") or 100)))
    spec = {"name": name, "out": str(dest), "classes": classes, "count": count, "sources": sources,
            "licence": req.get("licence") if req.get("licence") in LICENCES else "open",
            "max_side": int(req.get("max_side") or 1280), "min_side": int(req.get("min_side") or 256), "exclude": list(req.get("exclude") or [])[:5000]}
    d = Path(cfg.root) / ".allyolo" / "web-specs"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}-{uuid.uuid4().hex[:6]}.json"
    f.write_text(json.dumps(spec, indent=1))
    env = {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1", **{f"ALLYOLO_KEY_{s.upper()}": k for s, k in keys.items()}}
    step = {"key": "web", "title": f"Download pictures into {name}", "kind": "cmd", "detail": ", ".join(SOURCES[s]["title"] for s in sources),
            "env_extra": env, "cmds": [([sys.executable, "-m", "allyolo.cli", "web-images", str(f)], str(cfg.root))]}
    warnings = []
    if "openverse" in sources and count > 200:
        warnings.append("Openverse shows anonymous users only a few hundred results per search: for more pictures, give each class several search words.")
    added = dest.exists() and (dest / "webimages.json").exists()
    title = f"{'More pictures for' if added else 'Pictures from the web:'} {name}"
    return [step], warnings, title, {"ref": str(dest / "data.yaml"), "name": name, "added": added}


def run_spec(path):
    """The command line side: read the spec, download, print @@progress lines (the job list shows them)."""
    spec = json.loads(Path(path).read_text())
    keys = {s: os.environ.get(f"ALLYOLO_KEY_{s.upper()}") for s in SOURCES if SOURCES[s]["key"]}

    def prog(f, text):
        if f is None:
            print(f"note: {text}", flush=True)
        else:
            print(f"@@progress {f:.3f} {text}", flush=True)
    res = collect(spec, spec["out"], prog, keys=keys)
    print(f"@@progress 1.0 {res['kept']} new pictures, {res['total']} in all", flush=True)
    st = res["stats"]
    print(f"kept {res['kept']} of {res['wanted']} asked: " + ", ".join(f"{k} {v}" for k, v in res["per_class"].items()), flush=True)
    for k, v in res["short"].items():
        print(f"  {k}: fewer than asked: {v}", flush=True)
    print(f"skipped: {st['copies']} copies, {st['small']} too small, {st['broken']} could not be opened"
          + (f", {st['known']} already in the dataset" if st["known"] else "") + (f"; {st['repeats']} found again under another search word" if st["repeats"] else ""), flush=True)
    if res["short"]:
        print("To get more: run it again later (what is there is kept and skipped), add search words, or add Pexels (free key).", flush=True)
    if not res["kept"] and not res["total"]:
        raise SystemExit("No picture could be downloaded: try other search words, another source, or a wider licence.")
