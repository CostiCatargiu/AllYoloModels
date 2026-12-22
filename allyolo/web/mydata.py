"""My datasets (Datasets page): the scans run in a background thread of the server, one per dataset; the export runs as a
server job (`allyolo export-data`), so closing the tab does not stop it."""
import json
import sys
import threading
import time
import uuid
from pathlib import Path

from allyolo import dsdetails as DD
from allyolo import dsinspect as DI
from allyolo import dsleak as DL


class Scans:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.state = {}          # dataset key -> {state, progress, text, error, started}
        self.results = {}        # dataset key -> scan output (the last few)
        self.files = {}          # (dataset key, signature) -> file sizes and formats, for the Details tab
        self.leaks = {}          # dataset key -> near-duplicate check {state, progress, text, error, report}

    def _key(self, ref):
        return DI.Source(self.cfg, ref).key

    def start(self, ref, force=False):
        src = DI.Source(self.cfg, ref)
        k = src.key
        with self.lock:
            st = self.state.get(k)
            if st and st["state"] == "running":
                return st
            st = {"state": "running", "progress": 0.0, "text": "Starting", "error": None, "started": time.time(), "ref": ref}
            self.state[k] = st

        def prog(f, t):
            st["progress"], st["text"] = f, t

        def run():
            try:
                out = DI.scan(self.cfg, ref, on_progress=prog, force=force)
                with self.lock:
                    self.results[k] = out
                    while len(self.results) > 4:
                        self.results.pop(next(iter(self.results)))
                st["state"] = "done"
            except Exception as e:  # noqa
                st["state"], st["error"] = "error", f"{type(e).__name__}: {e}"
        threading.Thread(target=run, daemon=True).start()
        return st

    def status(self, ref):
        """The scan of `ref`: done (with the summary), running (progress), or idle (with the last summary, maybe stale)."""
        src = DI.Source(self.cfg, ref)
        k = src.key
        st = self.state.get(k)
        if st and st["state"] == "running":
            return {k2: v for k2, v in st.items() if k2 != "started"}
        res = self.results.get(k)
        if res is not None and res["signature"] == src.signature():
            return {"state": "done", "summary": res["summary"]}
        if st and st["state"] == "error":
            return {"state": "error", "error": st["error"]}
        old = DI.cached_summary(self.cfg, src)
        if old is not None and old.get("signature") == src.signature():
            hit = DI.load_cached(self.cfg, src, old["signature"])
            if hit:
                self.results[k] = hit
                return {"state": "done", "summary": hit["summary"]}
        return {"state": "idle", "stale": old}

    def result(self, ref):
        k = self._key(ref)
        res = self.results.get(k)
        if res is None:
            src = DI.Source(self.cfg, ref)
            res = DI.load_cached(self.cfg, src)
            if res is None:
                raise LookupError("not scanned yet")
            self.results[k] = res
        return res

    def details(self, ref, imgsz=640):
        """The numbers of the Details tab (Datasets page), from the last scan."""
        res = self.result(ref)
        src = DI.Source(self.cfg, ref)
        k = (src.key, res["signature"])
        if k not in self.files:
            f = DD.file_stats(src, res["records"])
            with self.lock:
                while len(self.files) >= 8:
                    self.files.pop(next(iter(self.files)))
                self.files[k] = f
        return DD.details(src, res, imgsz, self.files.get(k))


    # ---------------------------------------------------------------- near-identical pictures across the splits
    def leak_start(self, ref, threshold=DL.DEFAULT_THRESHOLD):
        """Start the leakage check of `ref` in a thread (hashes are cached, so a second run with another threshold is quick)."""
        src = DI.Source(self.cfg, ref)
        k = src.key
        threshold = max(0, min(DL.MAX_THRESHOLD, int(threshold)))
        with self.lock:
            st = self.leaks.get(k)
            if st and st["state"] == "running":
                return self._leak_view(st)
            st = {"state": "running", "progress": 0.0, "text": "Starting", "error": None, "report": None, "threshold": threshold}
            self.leaks[k] = st

        def prog(f, t):
            st["progress"], st["text"] = f, t

        def run():
            try:
                rep = DL.check(self.cfg, ref, threshold, on_progress=prog, with_keys=True)
                st["keys"] = set(rep.pop("_keys", []))
                st["report"] = rep
                st["state"] = "done"
            except Exception as e:  # noqa
                st["state"], st["error"] = "error", f"{type(e).__name__}: {e}"
        threading.Thread(target=run, daemon=True).start()
        return self._leak_view(st)

    def leak_status(self, ref):
        src = DI.Source(self.cfg, ref)
        st = self.leaks.get(src.key)
        if not st:
            return {"state": "idle"}
        if st["state"] == "done" and st["report"] and st["report"].get("signature") != src.signature():
            return {"state": "idle", "stale": True}
        return self._leak_view(st)

    def leak_keys(self, ref):
        """The pictures with a near-copy in an earlier split, from the last leakage check of the current scan (or None)."""
        src = DI.Source(self.cfg, ref)
        st = self.leaks.get(src.key)
        if not st or st["state"] != "done" or not st.get("report") or st["report"].get("signature") != src.signature():
            return None
        return st.get("keys") or set()

    @staticmethod
    def _leak_view(st):
        return {k: v for k, v in st.items() if (v is not None or k == "report") and k != "keys"}


def _web(item):
    """Pictures from the web (allyolo/webimages.py) get a group of their own, under their own name, and say they have no labels yet."""
    if item["kind"] != "export":
        return
    p = Path(str(item["ref"]))
    d = p.parent if p.suffix in (".yaml", ".yml") else p
    if not (d / "webimages.json").is_file():
        return
    item["kind"] = "web"
    item["title"] = d.name
    try:
        from allyolo import webimages as W
        item["words"] = W.words_of(json.loads((d / "webimages.json").read_text()))
    except (OSError, ValueError):
        pass
    item.pop("from", None)
    lab = d / "train" / "labels"
    item["nolabels"] = not (lab.is_dir() and any(f.suffix == ".txt" for f in lab.rglob("*.txt")))


def listing(cfg):
    """Every dataset the app knows: allyolo.yaml's, the small copies, the exports and the downloaded benchmark sets."""
    from allyolo.web import training as TR
    out = []
    seen = set()
    for d in TR.datasets(cfg):
        if d.get("example"):
            continue
        kind = "openimages" if d.get("openimages") else "roboflow" if d.get("roboflow") else "benchmark" if d.get("benchmark") else "mini" if d.get("mini") else "export" if d.get("export") else "own"
        item = {"ref": d["ref"], "title": d.get("title") or d["ref"], "task": d.get("task"), "kind": kind, "splits": d.get("splits") or {},
                "nc": d.get("nc"), "names": d.get("names") or [], "error": d.get("error")}
        out.append(item)
    for e in DI.list_exports(cfg):
        item = {"ref": e["ref"], "title": e["title"], "task": None, "kind": "export", "splits": e.get("pictures") or {},
                "nc": len(e.get("names") or []), "names": (e.get("names") or [])[:12], "from": e.get("source"), "created": e.get("created")}
        out.append(item)
    for item in out:
        _web(item)
    res = []
    for item in out:
        try:
            src = DI.Source(cfg, item["ref"])
            if src.key in seen:
                continue
            seen.add(src.key)
            item["path"] = str(src.path)
            item["task"] = item.get("task") or src.task
            s = DI.cached_summary(cfg, src)
            if s:
                item["last"] = {"scanned": s.get("scanned"), "images": s.get("images"), "boxes": s.get("boxes"),
                                "errors": sum(i["count"] for i in s.get("issues", []) if i["severity"] == "error"),
                                "warnings": sum(i["count"] for i in s.get("issues", []) if i["severity"] == "warning" and i["code"] in DI.PER_PICTURE),
                                "task": s.get("task")}
                item["task"] = s.get("task") or item["task"]
                if s.get("names"):
                    item["names"] = list(s["names"])[:300]          # all classes, for the search box
        except Exception as e:  # noqa
            item["error"] = item.get("error") or str(e)[:200]
        res.append(item)
    return res


def plan_export(cfg, cat, req):
    from allyolo.web.installer import PlanError
    ref = str(req.get("ref") or "")
    if not ref:
        raise PlanError("Choose a dataset.")
    try:
        src = DI.Source(cfg, ref)
    except Exception as e:  # noqa
        raise PlanError(str(e))
    out = "".join(ch for ch in str(req.get("out") or "").strip() if ch.isalnum() or ch in "-_.")
    if not out:
        raise PlanError("Give the new dataset a name.")
    dest = DI.exports_dir(cfg) / out
    if dest.exists() and any(dest.iterdir()):
        raise PlanError(f"{dest} exists already: choose another name.")
    spec = {k: req.get(k) for k in ("classes", "split", "skip", "clip", "dedupe", "drop_bad", "backgrounds", "link", "sample", "near")}
    spec.update(ref=ref, out=out)
    d = Path(cfg.root) / ".allyolo" / "export-specs"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{out}-{uuid.uuid4().hex[:6]}.json"
    f.write_text(json.dumps(spec, indent=1))
    warnings = []
    if (req.get("link") or "hardlink") == "symlink":
        warnings.append("The new dataset links to the original pictures: moving or deleting them breaks it.")
    cmd = [sys.executable, "-m", "allyolo.cli", "export-data", str(f)]
    step = {"key": "export", "title": f"Write {out}", "kind": "cmd", "detail": f"from {src.name}",
            "env_extra": {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1"}, "cmds": [(cmd, str(cfg.root))]}
    return [step], warnings, f"Export {src.name} to {out}", {"export": out, "ref": str(dest / "data.yaml") if src.task != "classify" else str(dest)}
