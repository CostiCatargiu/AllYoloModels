"""FastAPI app: REST for models / weights / folders / sessions, WebSocket for the live stream, static React build."""
import asyncio
import contextlib
import json
import os
import sys
import re
from pathlib import Path

from allyolo import __version__
from allyolo.web import installer, library, system
from allyolo.web.sessions import Manager

STATIC = Path(__file__).resolve().parent / "static"

NO_BUILD = """<!doctype html><meta charset=utf-8><title>AllYolo</title>
<body style="font:16px system-ui;background:#0f1216;color:#d7dde5;padding:48px;max-width:720px">
<h2>AllYolo web app</h2><p>The API is running, but the frontend has not been built yet.</p>
<pre style="background:#181c22;padding:14px;border-radius:8px">cd web &amp;&amp; npm install &amp;&amp; npm run build</pre>
<p>or run <code>npm run dev</code> in <code>web/</code> and open http://localhost:5173 (it proxies to this server).</p>
<p><a style="color:#6cb6ff" href="/docs">API docs</a></p></body>"""


def create_app(cfg, cat, dev_origins=()):
    from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    mgr = Manager(cfg, cat)
    inst = installer.Installer(cfg, cat)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await inst.stop_all()
        await mgr.stop_all()

    app = FastAPI(title="AllYolo", version=__version__, lifespan=lifespan)
    app.state.manager = mgr
    # local use only: refuse other Host headers (DNS rebinding) and foreign origins
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
    if dev_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(dev_origins), allow_methods=["*"], allow_headers=["*"])

    def same_origin(ws: WebSocket):
        origin = ws.headers.get("origin")
        if not origin:
            return True
        host = ws.headers.get("host", "")
        return origin.split("://", 1)[-1] == host or origin in dev_origins

    # ------------------------------------------------------------------ REST
    @app.get("/api/info")
    async def info():
        return {"version": __version__, "root": str(cfg.root), "config": str(cfg.file), "defaults": cfg.defaults,
                "roots": [str(r) for r in system.roots(cfg)], "gpus": await system.gpu_stats() or []}

    @app.get("/api/models")
    async def models():
        return system.models(cfg, cat)

    @app.get("/api/library")
    async def lib(probe: bool = False):
        return await asyncio.to_thread(installer.library, cfg, cat, probe)

    @app.post("/api/installs/plan")
    async def install_plan(req: dict):
        try:
            steps, warnings = await asyncio.to_thread(installer.plan, cfg, cat, req)
        except installer.PlanError as e:
            raise HTTPException(400, str(e))
        return {"warnings": warnings, "steps": [{"key": s["key"], "title": s["title"], "detail": s.get("detail", "")} for s in steps]}

    @app.post("/api/installs")
    async def install_start(req: dict):
        try:
            i = await inst.create(req)
        except installer.PlanError as e:
            raise HTTPException(400, str(e))
        return i.info()

    @app.get("/api/installs")
    async def installs():
        return inst.list()

    @app.post("/api/server/restart")
    async def server_restart():
        """Restart this web app with the code now on disk (same command, folder and terminal). Running sessions stop."""
        import subprocess
        if not os.path.isdir("/proc"):
            return {"ok": False, "error": "Restarting from the browser works on Linux only: stop allyolo serve (Ctrl+C) and start it again."}
        helper = Path(__file__).resolve().parent.parent / "runners" / "restart_server.py"
        subprocess.Popen([sys.executable, str(helper), str(os.getpid())], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True}

    # ------------------------------------------------------------------ training
    @app.get("/api/train/datasets")
    async def train_datasets():
        from allyolo.web import training as TR
        return await asyncio.to_thread(TR.datasets, cfg)

    @app.get("/api/benchdata")
    async def benchdata_list():
        from allyolo import benchmarks as B
        st = await asyncio.to_thread(B.status, cfg)
        busy = {r.get("id") for r in inst.active_results("dataset")}
        for d in st["datasets"]:
            d["busy"] = d["id"] in busy
        return st

    @app.post("/api/benchdata/delete")
    async def benchdata_delete(req: dict):
        from allyolo import benchmarks as B
        did = str(req.get("id") or "")
        if did not in B.BY_ID:
            raise HTTPException(404, "unknown dataset")
        if did in {r.get("id") for r in inst.active_results("dataset")}:
            raise HTTPException(409, "it is downloading")
        await asyncio.to_thread(B.delete, cfg, did)
        return {"ok": True}

    # ------------------------------------------------------------------ our models, unattended luggage
    @app.get("/api/ours")
    async def ours_list():
        from allyolo import ours as OURS
        return {"items": await asyncio.to_thread(OURS.listing, cfg), "groups": list(OURS.GROUPS)}

    @app.post("/api/ours")
    async def ours_add(req: dict):
        from allyolo import ours as OURS
        try:
            await asyncio.to_thread(OURS.add, cfg, str(req.get("title") or ""), str(req.get("path") or ""), str(req.get("model") or ""),
                                    str(req.get("group") or "Other"), str(req.get("note") or ""))
        except OURS.OursError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.post("/api/ours/delete")
    async def ours_delete(req: dict):
        from allyolo import ours as OURS
        try:
            await asyncio.to_thread(OURS.delete, cfg, str(req.get("id") or ""))
        except OURS.OursError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ auto-label (zero-shot models)
    async def auto(fn, *args):
        from allyolo import autolabel as AL
        try:
            return await asyncio.to_thread(getattr(AL, fn), cfg, *args)
        except AL.AutoError as e:
            raise HTTPException(400, str(e))
        except (OSError, ValueError) as e:
            raise HTTPException(400, f"{type(e).__name__}: {e}")

    # ---- pictures from the web (openly licensed, through the services' own APIs): allyolo/webimages.py
    @app.get("/api/webimages")
    async def webimages_state():
        from allyolo import webimages as W
        return {"sources": W.SOURCES, "licences": W.LICENCES, "collections": await asyncio.to_thread(W.collections, cfg)}

    @app.post("/api/webimages/search")
    async def webimages_search(req: dict):
        from allyolo import webimages as W
        try:
            return await asyncio.to_thread(W.search, str(req.get("source") or ""), str(req.get("q") or ""), max(1, int(req.get("page") or 1)),
                                           str(req.get("licence") or "open"), str(req.get("key") or "") or None)
        except W.WebError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/autolabel")
    async def autolabel_state():
        return dict(await auto("state"), active=[{"id": i.id, "kind": i.kind, "result": i.result} for i in inst.items.values()
                                                 if i.kind in ("autolabel", "zs-install") and i.state == "running"])

    @app.get("/api/autolabel/look")
    async def autolabel_look(ref: str):
        return await auto("look", ref)

    @app.get("/api/autolabel/runs/{rid}")
    async def autolabel_run(rid: str):
        return await auto("result", rid)

    @app.post("/api/autolabel/runs/{rid}/pictures")
    async def autolabel_pictures(rid: str, req: dict):
        return await auto("pictures", rid, req.get("thresholds"), req.get("cls"), str(req.get("sort") or "name"), max(0, int(req.get("offset") or 0)), min(200, max(1, int(req.get("limit") or 40))))

    @app.get("/api/autolabel/runs/{rid}/image")
    async def autolabel_image(rid: str, key: str, w: int = 480):
        from fastapi.responses import Response
        from allyolo import dsinspect as DI
        p = await auto("picture_path", rid, key)
        try:
            data = await asyncio.to_thread(DI.thumb_file, p, min(max(64, w), 3840))
        except (OSError, ValueError):
            raise HTTPException(404, "that picture cannot be opened")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})

    @app.post("/api/autolabel/runs/{rid}/save")
    async def autolabel_save(rid: str, req: dict):
        return await auto("save", rid, req)

    @app.post("/api/autolabel/runs/{rid}/suggest")
    async def autolabel_suggest(rid: str, req: dict):
        return await auto("suggest", rid, req)

    async def metrics(fn, *args):
        from allyolo import autolabel as AL
        from allyolo import autometrics as AM
        try:
            return await asyncio.to_thread(getattr(AM, fn), cfg, *args)
        except AL.AutoError as e:
            raise HTTPException(400, str(e))
        except (OSError, ValueError) as e:
            raise HTTPException(400, f"{type(e).__name__}: {e}")

    @app.post("/api/autolabel/runs/{rid}/stats")
    async def autolabel_stats(rid: str, req: dict):
        return await metrics("stats", rid, req.get("thresholds"))

    @app.post("/api/autolabel/compare")
    async def autolabel_compare(req: dict):
        return await metrics("compare", [str(x) for x in req.get("runs") or []], req.get("thresholds"))

    @app.post("/api/autolabel/compare/pictures")
    async def autolabel_compare_pictures(req: dict):
        return await metrics("compare_pictures", [str(x) for x in req.get("runs") or []], req.get("thresholds"), str(req.get("sort") or "disagree"),
                             max(0, int(req.get("offset") or 0)), min(48, max(1, int(req.get("limit") or 12))))

    @app.post("/api/autolabel/runs/{rid}/check")
    async def autolabel_check(rid: str, req: dict):
        return await metrics("label_check", rid, req.get("thresholds"), float(req.get("sure", 0.5)), str(req.get("kind") or ""),
                             int(req.get("offset") or 0), int(req.get("limit") or 40))

    @app.post("/api/autolabel/combine")
    async def autolabel_combine(req: dict):
        rid = await metrics("combine", [str(x) for x in req.get("runs") or []], req.get("thresholds"), int(req.get("votes") or 2))
        return {"run": rid}

    @app.post("/api/autolabel/groups/{gid}/delete")
    async def autolabel_group_delete(gid: str):
        if any(i.kind == "autolabel" and i.state == "running" and (i.result or {}).get("group") == gid for i in inst.items.values()):
            raise HTTPException(409, "it is running")
        await auto("delete_group", gid)
        return {"ok": True}

    @app.post("/api/autolabel/runs/{rid}/delete")
    async def autolabel_delete(rid: str):
        if any(i.kind == "autolabel" and i.state == "running" and (i.result or {}).get("run") == rid for i in inst.items.values()):
            raise HTTPException(409, "it is running")
        await auto("delete", rid)
        return {"ok": True}

    @app.get("/api/luggage")
    async def luggage_state():
        from allyolo.web import luggage as LG
        return await asyncio.to_thread(LG.state, cfg, cat, inst)

    @app.get("/api/luggage/run/{rid}")
    async def luggage_run(rid: str):
        from allyolo.web import luggage as LG
        for r in await asyncio.to_thread(LG.runs, cfg, 200):
            if r["id"] == rid:
                ev = Path(r["dir"]) / "events.json"
                r["events"] = json.loads(ev.read_text()) if ev.is_file() else None
                try:
                    from allyolo.web import luggage_stats as LS
                    r["stats"] = await asyncio.to_thread(LS.compute, r["dir"])
                except Exception:
                    r["stats"] = None
                sj = Path(r["dir"]) / "stories.json"
                try:
                    r["stories"] = json.loads(sj.read_text()) if sj.is_file() else []
                except ValueError:
                    r["stories"] = []
                return r
        raise HTTPException(404, "no such run")

    @app.post("/api/luggage/delete")
    async def luggage_delete(req: dict):
        from allyolo.web import luggage as LG
        if any(i.kind == "luggage" and i.state == "running" and (i.result or {}).get("run") == req.get("id") for i in inst.items.values()):
            raise HTTPException(409, "it is running")
        try:
            await asyncio.to_thread(LG.delete, cfg, str(req.get("id") or ""))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ roboflow
    @app.get("/api/roboflow")
    async def roboflow_state():
        from allyolo import roboflow as RF
        return {"key": RF.key_info(cfg), "root": str(RF.root(cfg)), "items": await asyncio.to_thread(RF.list_downloads, cfg),
                "mine": await asyncio.to_thread(RF.mine_list, cfg)}

    @app.post("/api/roboflow/mine")
    async def roboflow_mine_add(req: dict):
        from allyolo import roboflow as RF
        try:
            await asyncio.to_thread(RF.mine_add, cfg, str(req.get("title") or ""), str(req.get("ref") or ""), str(req.get("task") or "auto"), req.get("version"))
        except (RF.RoboflowError, ValueError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.post("/api/roboflow/mine/delete")
    async def roboflow_mine_delete(req: dict):
        from allyolo import roboflow as RF
        try:
            await asyncio.to_thread(RF.mine_delete, cfg, str(req.get("id") or ""))
        except RF.RoboflowError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.post("/api/roboflow/forget-key")
    async def roboflow_forget():
        from allyolo import roboflow as RF
        RF.forget_key(cfg)
        return {"ok": True}

    @app.post("/api/roboflow/delete")
    async def roboflow_delete(req: dict):
        from allyolo import roboflow as RF
        try:
            await asyncio.to_thread(RF.delete, cfg, str(req.get("name") or ""))
        except RF.RoboflowError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ Open Images (chosen classes) and OIDv4 ToolKit folders
    @app.get("/api/openimages")
    async def openimages_state():
        from allyolo import openimages as OI
        return {"root": str(OI.root(cfg)), "items": await asyncio.to_thread(OI.list_downloads, cfg),
                "index": await asyncio.to_thread(OI.index_info, cfg), "list_mb": OI.LIST_MB}

    @app.get("/api/openimages/classes")
    async def openimages_classes(kind: str = "boxes"):
        from allyolo import openimages as OI
        try:
            return {"kind": kind, "classes": await asyncio.to_thread(OI.classes, cfg, kind)}
        except OI.OpenImagesError as e:
            raise HTTPException(502, str(e))

    @app.post("/api/openimages/delete")
    async def openimages_delete(req: dict):
        from allyolo import openimages as OI
        try:
            await asyncio.to_thread(OI.delete, cfg, str(req.get("name") or ""))
        except OI.OpenImagesError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    # ------------------------------------------------------------------ my datasets
    from allyolo.web import mydata as MD
    scans = MD.Scans(cfg)

    def md_errors(fn, *args):
        try:
            return fn(*args)
        except LookupError as e:
            raise HTTPException(409, str(e))
        except (ValueError, OSError) as e:
            raise HTTPException(404, str(e))
        except SystemExit as e:
            raise HTTPException(404, str(e))

    @app.get("/api/mydata")
    async def mydata_list():
        return await asyncio.to_thread(MD.listing, cfg)

    @app.get("/api/mydata/scan")
    async def mydata_scan_get(ref: str):
        return await asyncio.to_thread(md_errors, scans.status, ref)

    @app.post("/api/mydata/scan")
    async def mydata_scan(req: dict):
        st = await asyncio.to_thread(md_errors, scans.start, str(req.get("ref") or ""), bool(req.get("force")))
        return {k: v for k, v in st.items() if k != "started"}

    @app.get("/api/mydata/details")
    async def mydata_details(ref: str, imgsz: int = 640):
        return await asyncio.to_thread(md_errors, scans.details, ref, min(max(64, imgsz), 4096))

    @app.get("/api/mydata/leak")
    async def mydata_leak_get(ref: str):
        return await asyncio.to_thread(md_errors, scans.leak_status, ref)

    @app.post("/api/mydata/leak")
    async def mydata_leak(req: dict):
        return await asyncio.to_thread(md_errors, scans.leak_start, str(req.get("ref") or ""), int(req.get("threshold", 5)))

    @app.get("/api/mydata/pictures")
    async def mydata_pictures(ref: str, split: str = "", cls: str = "", issue: str = "", sort: str = "name", offset: int = 0,
                              limit: int = 60, q: str = ""):
        from allyolo import dsinspect as DI
        res = await asyncio.to_thread(md_errors, scans.result, ref)
        only = None
        if issue == "near-leak":                         # not a scan issue: the pictures the last leakage check found
            only = await asyncio.to_thread(md_errors, scans.leak_keys, ref)
            only, issue = (only if only is not None else set()), ""
        return DI.pictures(res, split, cls, issue, sort, max(0, offset), min(max(1, limit), 500), q, only=only)

    @app.get("/api/mydata/picture")
    async def mydata_picture(ref: str, split: str, name: str):
        from allyolo import dsinspect as DI
        return await asyncio.to_thread(md_errors, DI.picture, cfg, ref, split, name)

    @app.get("/api/mydata/image")
    async def mydata_image(ref: str, split: str, name: str, w: int = 320):
        from fastapi.responses import Response
        from allyolo import dsinspect as DI
        data = await asyncio.to_thread(md_errors, DI.thumb, cfg, ref, split, name, min(max(0, w), 3840))
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})

    @app.post("/api/mydata/exports/delete")
    async def mydata_export_delete(req: dict):
        from allyolo import dsinspect as DI
        busy = {r.get("export") for r in inst.active_results("dsexport")}
        if req.get("name") in busy:
            raise HTTPException(409, "it is being written")
        await asyncio.to_thread(md_errors, DI.delete_export, cfg, str(req.get("name") or ""))
        return {"ok": True}

    @app.get("/api/benchmarks")
    async def benchmarks_list():
        from allyolo import benchmarks as B
        return await asyncio.to_thread(B.list_benches, cfg, {r.get("bench") for r in inst.active_results("benchmark")})

    @app.get("/api/benchmarks/{bid}")
    async def benchmarks_get(bid: str):
        from allyolo import benchmarks as B
        try:
            return await asyncio.to_thread(B.bench_detail, cfg, bid, {r.get("bench") for r in inst.active_results("benchmark")})
        except (OSError, ValueError):
            raise HTTPException(404, "no such benchmark")

    @app.post("/api/benchmarks/delete")
    async def benchmarks_delete(req: dict):
        from allyolo import benchmarks as B
        active = {r.get("bench") for r in inst.active_results("benchmark")}
        await asyncio.to_thread(B.delete_benches, cfg, [i for i in (req.get("ids") or []) if i not in active])
        return {"ok": True}

    @app.get("/api/train/runs")
    async def train_runs():
        from allyolo.web import training as TR
        return await asyncio.to_thread(TR.list_runs, cfg, inst.train_tags())

    @app.post("/api/train/datasets/mini")
    async def train_mini(req: dict):
        from allyolo.web import training as TR
        from allyolo.web.installer import PlanError
        try:
            return await asyncio.to_thread(TR.make_mini, cfg, str(req.get("ref") or ""), int(req.get("images") or 200),
                                           float(req.get("val_share") or 0.2))
        except PlanError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/train/runs/delete")
    async def train_delete(req: dict):
        from allyolo.web import training as TR
        ids = [str(x) for x in (req.get("ids") or [])][:500]
        return await asyncio.to_thread(TR.delete_runs, cfg, ids, inst.train_tags())

    @app.post("/api/train/import/look")
    async def train_import_look(req: dict):
        from allyolo.web import training as TR
        try:
            return await asyncio.to_thread(TR.import_look, cfg, cat, str(req.get("path") or ""))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/train/import")
    async def train_import(req: dict):
        from allyolo.web import training as TR
        return await asyncio.to_thread(TR.import_runs, cfg, cat, req)

    @app.get("/api/train/runs/{rid}/files")
    async def train_files(rid: str):
        from allyolo.web import training as TR
        out = await asyncio.to_thread(TR.run_files, cfg, rid)
        if out is None:
            raise HTTPException(404, "no such training")
        return out

    @app.get("/api/train/runs/{rid}/file")
    async def train_file(rid: str, path: str, download: int = 0):
        from allyolo.web import training as TR
        f = TR.run_file(cfg, rid, path)
        if f is None:
            raise HTTPException(404, "no such file")
        return FileResponse(f, filename=f.name if download else None,
                            media_type="text/plain; charset=utf-8" if f.suffix.lower() in (".yaml", ".yml", ".txt", ".log", ".csv") and not download else None)

    @app.get("/api/train/runs/{rid}")
    async def train_run(rid: str):
        from allyolo.web import training as TR
        d = await asyncio.to_thread(TR.detail, cfg, rid, inst.train_tags())
        if d is None:
            raise HTTPException(404, "no such training")
        return d

    @app.get("/api/installs/{iid}")
    async def install_get(iid: str, since: int = 0):
        i = inst.get(iid)
        if not i:
            raise HTTPException(404, "no such install")
        return i.info(since)

    @app.delete("/api/installs/{iid}")
    async def install_cancel(iid: str):
        i = await inst.cancel(iid)
        if not i:
            raise HTTPException(404, "no such install")
        return i.info()

    @app.get("/api/pythons")
    async def pythons(max: str = ""):
        lim = tuple(int(x) for x in max.split(".")[:2]) if re.fullmatch(r"\d+\.\d+", max) else None
        return await asyncio.to_thread(installer.find_pythons, cfg, lim)

    @app.get("/api/exports")
    async def exports():
        from allyolo import exporting as EXP
        return {"formats": EXP.FORMATS, "files": EXP.list_exports(cfg)}

    @app.delete("/api/exports")
    async def export_delete(path: str):
        from allyolo import exporting as EXP
        p = Path(path).resolve()
        if p.parent != EXP.exports_dir(cfg).resolve() or p.suffix not in (".onnx", ".engine"):
            raise HTTPException(400, "that is not a converted file")
        p.unlink(missing_ok=True)
        EXP.sidecar_path(p).unlink(missing_ok=True)
        return {"ok": True}

    @app.get("/api/weights")
    async def weights():
        return system.weights(cfg)

    @app.get("/api/fs")
    async def fs(path: str = "", files: str = ""):
        try:
            return system.browse(cfg, path or None, files)
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(404, str(e))

    @app.get("/api/sessions")
    async def sessions():
        return mgr.list()

    @app.post("/api/sessions")
    async def create(req: dict):
        try:
            s = await mgr.create(req)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return s.info()

    @app.get("/api/sessions/{sid}")
    async def session(sid: str):
        s = mgr.get(sid)
        if not s:
            raise HTTPException(404, "no such session")
        return s.info()

    @app.delete("/api/sessions/{sid}")
    async def stop(sid: str):
        s = await mgr.stop(sid)
        if not s:
            raise HTTPException(404, "no such session")
        return s.info()

    # ------------------------------------------------------------------ labeling
    def project(ref):
        from allyolo import labeling as LB
        if not ref:
            raise HTTPException(400, "Choose a folder of images.")
        p = Path(os.path.expanduser(str(ref))).resolve()
        if not system.inside(p, system.roots(cfg)):
            raise HTTPException(403, "outside the allowed folders")
        try:
            return LB.Project(p)
        except LB.LabelError as e:
            raise HTTPException(400, str(e))

    def label_errors(fn):
        from allyolo import labeling as LB

        async def run(*a, **k):
            try:
                return await asyncio.to_thread(fn, *a, **k)
            except LB.Conflict as e:
                raise HTTPException(409, str(e))
            except LB.LabelError as e:
                raise HTTPException(400, str(e))
        return run

    def suggest_of(proj, sid, conf):
        from allyolo import proposals as PR
        return PR.Suggestions(proj, sid, conf) if sid else None

    def box_json(b):
        return {"c": b[0], "x": b[1], "y": b[2], "w": b[3], "h": b[4]}

    def queue_of(proj, qid):
        from allyolo import queues as QU
        return QU.load(proj, qid) if qid else None

    @app.post("/api/label/open")
    async def label_open(req: dict):
        from allyolo import proposals as PR
        from allyolo import queues as QU
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("path"))
            LB.default_workspace(proj)
            return dict(proj.info(), suggestions=PR.list_sets(proj), queues=QU.list_queues(proj))
        return await label_errors(go)()

    @app.put("/api/label/workspace")
    async def label_workspace(req: dict):
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("project"))
            out = req.get("out")
            if out:
                o = Path(os.path.expanduser(str(out))).resolve()
                if not system.inside(o, system.roots(cfg)):
                    raise HTTPException(403, "outside the allowed folders")
            return LB.set_workspace(proj, out or None).info()
        return await label_errors(go)()

    @app.post("/api/label/export")
    async def label_export(req: dict):
        from allyolo import labeling as LB

        def go():
            return LB.export_dataset(project(req.get("project")), str(req.get("mode") or "full"))
        return await label_errors(go)()

    @app.get("/api/label/images")
    async def label_images(project_: str = Query("", alias="project"), split: str = "", suggest: str = "", conf: float = 0.25,
                           queue: str = "", sort: str = "file", all: bool = False):
        from allyolo import labeling as LB

        def go():
            proj = project(project_)
            sp = proj.split(split or next(iter(proj.splits)))
            return LB.listing(proj, sp, suggest_of(proj, suggest, conf), queue_of(proj, queue), sort, all)
        return await label_errors(go)()

    @app.get("/api/label/item")
    async def label_item(project_: str = Query("", alias="project"), split: str = "", name: str = "", suggest: str = "", queue: str = ""):
        from allyolo import labeling as LB

        def go():
            proj = project(project_)
            sp = proj.split(split)
            img = sp.image(name)
            boxes, polys, _, mt = LB.read_current(proj, sp, name)
            sg = suggest_of(proj, suggest, 0)
            st = LB.load_state(proj)
            k = LB.key(sp, name)
            q = (queue_of(proj, queue).info.get(name) if queue else None) or [0, [], []]
            return {"name": name, "path": str(img), "boxes": [box_json(b) for b in boxes], "polys": polys, "mtime": LB.write_mtime(proj, sp, name),
                    "has_file": mt is not None, "reviewed": k in st["reviewed"], "edited": k in st["edited"], "backup": LB.has_backup(proj, sp, name),
                    "orig": [box_json(b) for b in LB.original_boxes(proj, sp, name)], "label_file": str(proj.ws.write_path(sp, name)),
                    "source_label": str(sp.label(name)), "size": img.stat().st_size,
                    "priority": q[0], "reasons": q[1], "detail": q[2],
                    "suggestions": sg.for_image(sp, name, boxes) if sg else []}
        return await label_errors(go)()

    @app.put("/api/label/item")
    async def label_save(req: dict):
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("project"))
            sp = proj.split(str(req.get("split")))
            sp.image(str(req.get("name")))
            boxes = [(b.get("c"), b.get("x"), b.get("y"), b.get("w"), b.get("h")) for b in req.get("boxes") or [] if isinstance(b, dict)]
            mt = LB.write_label(proj, sp, str(req["name"]), boxes, req.get("mtime"), bool(req.get("force")))
            now, _, _, _ = LB.read_current(proj, sp, str(req["name"]))
            out = {"mtime": mt, "n": len(now), "backup": True, "d": 0, "s": 0,
                   "edited": LB.key(sp, str(req["name"])) in LB.load_state(proj)["edited"]}
            sg = suggest_of(proj, req.get("suggest"), float(req.get("conf") or 0.25))
            if sg:
                out["d"], out["s"] = sg.disagreements(sp, str(req["name"]), now)
            return out
        return await label_errors(go)()

    @app.post("/api/label/reviewed")
    async def label_reviewed(req: dict):
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("project"))
            sp = proj.split(str(req.get("split")))
            sp.image(str(req.get("name")))
            LB.set_reviewed(proj, sp, str(req["name"]), bool(req.get("value", True)))
            return {"ok": True}
        return await label_errors(go)()

    @app.post("/api/label/revert")
    async def label_revert(req: dict):
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("project"))
            sp = proj.split(str(req.get("split")))
            sp.image(str(req.get("name")))
            return {"mtime": LB.revert_label(proj, sp, str(req["name"]))}
        return await label_errors(go)()

    @app.put("/api/label/classes")
    async def label_classes(req: dict):
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("project"))
            return {"classes": LB.write_classes(proj, req.get("names") or []), "classes_from": proj.names_from}
        return await label_errors(go)()

    @app.get("/api/label/suggestions")
    async def label_suggestions(project_: str = Query("", alias="project")):
        from allyolo import proposals as PR
        return await label_errors(lambda: PR.list_sets(project(project_)))()

    @app.post("/api/label/suggestions/import")
    async def label_suggestions_import(req: dict):
        from allyolo import proposals as PR

        def go():
            proj = project(req.get("project"))
            p = Path(os.path.expanduser(str(req.get("path") or ""))).resolve()
            if not system.inside(p, system.roots(cfg)):
                raise HTTPException(403, "outside the allowed folders")
            if p.is_file():
                return PR.import_jsonl(proj, str(req.get("split") or next(iter(proj.splits))), p)
            return PR.import_folder(proj, p)
        return await label_errors(go)()

    @app.post("/api/label/queue/import")
    async def label_queue_import(req: dict):
        from allyolo import queues as QU

        def go():
            proj = project(req.get("project"))
            p = Path(os.path.expanduser(str(req.get("path") or ""))).resolve()
            if not system.inside(p, system.roots(cfg)):
                raise HTTPException(403, "outside the allowed folders")
            return QU.import_csv(proj, str(req.get("split") or next(iter(proj.splits))), p)
        return await label_errors(go)()

    @app.post("/api/label/discover")
    async def label_discover(req: dict):
        from allyolo import queues as QU

        def go():
            proj = project(req.get("project"))
            return QU.discover(proj, str(req.get("split") or next(iter(proj.splits))), system.roots(cfg))
        return await label_errors(go)()

    @app.delete("/api/label/queue")
    async def label_queue_delete(project_: str = Query("", alias="project"), id: str = ""):
        from allyolo import queues as QU

        def go():
            QU.delete_queue(project(project_), id)
            return {"ok": True}
        return await label_errors(go)()

    @app.delete("/api/label/suggestions")
    async def label_suggestions_delete(project_: str = Query("", alias="project"), id: str = ""):
        from allyolo import proposals as PR

        def go():
            PR.delete_set(project(project_), id)
            return {"ok": True}
        return await label_errors(go)()

    @app.post("/api/label/dismiss")
    async def label_dismiss(req: dict):
        from allyolo import labeling as LB

        def go():
            proj = project(req.get("project"))
            sp = proj.split(str(req.get("split")))
            return {"dismissed": LB.dismiss(proj, str(req.get("suggest")), sp, str(req.get("name")), [int(i) for i in req.get("idx") or []], bool(req.get("undo")))}
        return await label_errors(go)()

    # ------------------------------------------------------------------ past runs
    @app.get("/api/runs")
    async def runs():
        return await asyncio.to_thread(library.list_runs, cfg)

    @app.get("/api/runs/{rid}")
    async def run_detail(rid: str):
        d = await asyncio.to_thread(library.detail, cfg, rid, cat)
        if d is None:
            raise HTTPException(404, "no such run")
        return d

    @app.delete("/api/runs/{rid}")
    async def run_delete(rid: str):
        busy = [s.run.path.name for s in mgr.sessions.values() if not s.closed and s.run is not None]
        try:
            return await asyncio.to_thread(library.delete, cfg, rid, busy)
        except FileNotFoundError:
            raise HTTPException(404, "no such run")
        except PermissionError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/runs/{rid}/preds")
    async def run_preds(rid: str):
        f = library.preds_file(cfg, rid)
        if f is None:
            raise HTTPException(404, "this run has no saved detections")
        return FileResponse(f, media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ video utilities
    @app.post("/api/tools/jobs")
    async def tools_start(req: dict):
        from . import tools
        try:
            return await asyncio.to_thread(tools.start, cfg, req)
        except tools.ToolError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/tools/jobs")
    async def tools_jobs():
        from . import tools
        return tools.jobs()

    @app.get("/api/tools/jobs/{jid}")
    async def tools_job(jid: str):
        from . import tools
        j = tools.get(jid)
        if j is None:
            raise HTTPException(404, "no such job")
        return j

    @app.post("/api/tools/jobs/{jid}/stop")
    async def tools_stop(jid: str):
        from . import tools
        return {"stopped": tools.stop(jid)}

    @app.get("/api/tools/outputs")
    async def tools_outputs():
        from . import tools
        return {"folder": str(tools.out_dir(cfg)), "files": await asyncio.to_thread(tools.outputs, cfg), "ffmpeg": bool(tools.ffmpeg())}

    @app.post("/api/tools/outputs/delete")
    async def tools_delete(req: dict):
        from . import tools
        try:
            tools.delete(cfg, req.get("path"))
        except tools.ToolError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.get("/api/media")
    async def media(path: str):
        try:
            p = library.allowed(cfg, path)
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except FileNotFoundError:
            raise HTTPException(404, "file not found")
        return FileResponse(p, media_type=library.media_type(p))     # supports Range, so the video can seek

    @app.get("/api/probe")
    async def probe(path: str):
        try:
            return await asyncio.to_thread(library.describe, cfg, path)
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except FileNotFoundError:
            raise HTTPException(404, "not found")

    @app.get("/api/frame")
    async def frame(path: str, n: int = 0, w: int = 0, q: int = 82):
        from fastapi.responses import Response
        try:
            p = library.allowed(cfg, path)
            data = await asyncio.to_thread(library.frame_jpeg, p, max(0, n), min(max(0, w), 3840), min(max(30, q), 95))
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except (FileNotFoundError, IndexError) as e:
            raise HTTPException(404, str(e))
        except RuntimeError as e:
            raise HTTPException(501, str(e))
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})

    # ------------------------------------------------------------------ WebSocket
    @app.websocket("/ws/sessions/{sid}")
    async def stream(ws: WebSocket, sid: str):
        if not same_origin(ws):
            await ws.close(code=1008)
            return
        s = mgr.get(sid)
        await ws.accept()
        if not s:
            await ws.close(code=4404)
            return
        sender = asyncio.create_task(s.subscribe(ws))
        try:
            while True:
                recv = asyncio.create_task(ws.receive_text())
                done, _ = await asyncio.wait({recv, sender}, return_when=asyncio.FIRST_COMPLETED)
                if sender in done:
                    recv.cancel()
                    break
                try:
                    msg = json.loads(recv.result())
                except ValueError:
                    continue
                if "set" in msg and isinstance(msg["set"], dict):
                    await s.set_params(msg["set"])
                elif "cmd" in msg:
                    await s.command(msg)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            with contextlib.suppress(Exception):
                await ws.close()

    # ------------------------------------------------------------------ frontend
    if (STATIC / "index.html").exists():
        if (STATIC / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            if path.startswith(("api/", "ws/")):
                raise HTTPException(404, "no such endpoint")
            f = (STATIC / path).resolve()
            if path and f.is_file() and STATIC.resolve() in f.parents:
                return FileResponse(f, headers={"Cache-Control": "no-cache"})
            return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})
    else:
        @app.get("/", include_in_schema=False)
        async def no_build():
            return HTMLResponse(NO_BUILD)

    @app.exception_handler(Exception)
    async def err(request, exc):
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    return app
