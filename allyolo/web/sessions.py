"""Live inference sessions: one worker process per session (in the model's own environment), a TCP link to it,
and any number of browsers subscribed through WebSocket."""
import asyncio
import json
import os
import re
import struct
import time
import uuid
from pathlib import Path

from allyolo import envs as ENVS
from allyolo.backends.base import now
from allyolo.runs import Run
from allyolo.web import system

HDR = struct.Struct("<BII")                      # kind, header_len, payload_len   (kind 0 = frame, 1 = event)
RUNNER = Path(__file__).resolve().parent.parent / "runners" / "live_worker.py"
MAX_SESSIONS = 4
IDLE_STOP = 60                                   # seconds without any browser attached

LIVE_KEYS = {"conf", "iou", "classes", "imgsz", "realtime", "loop", "paused", "preview_width", "jpeg_quality", "slice", "track"}
KEPT_EVENTS = {"status", "ready", "summary", "error", "params"}


PHASES = [("model", "Check the model"), ("weights", "Weights"), ("worker", "Start the worker"),
          ("load", "Load the model"), ("video", "Open the video"), ("frame", "First frame")]
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TQDM = re.compile(r"(\d{1,3})%\|[^|]*\|\s*([\d.]+\s?[kKMGT]?i?B?)\s*/\s*([\d.]+\s?[kKMGT]?i?B?)")
CURL = re.compile(r"^[#=\s>-]*(\d{1,3}(?:\.\d)?)%\s*$")


def human(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def event_bytes(**kw):
    h = json.dumps(kw, separators=(",", ":")).encode()
    return HDR.pack(1, len(h), 0) + h


class Session:
    def __init__(self, sid, spec, label, run, source, params):
        self.id = sid
        self.spec, self.label, self.run, self.source = spec, label, run, source
        self.params = dict(params)
        self.status = "starting"
        self.error = None
        self.names = {}
        self.ready = None
        self.summary = None
        self.created = time.time()
        self.events = []                          # raw event messages, replayed to late subscribers
        self.frame_msg = None
        self.seq = 0
        self.cond = asyncio.Condition()
        self.writer = None
        self.proc = None
        self.server = None
        self.stopping = False
        self.closed = False
        self.log_path = run.path / "logs" / "backend.log"
        self.viewers = 0
        self.idle_since = None                    # when the last browser left
        self.loop = asyncio.get_running_loop()
        self.phases = [{"key": k, "title": t, "state": "pending", "detail": "", "progress": None, "secs": None} for k, t in PHASES]
        self.phase_seq = 0
        self._phase_t = {}
        self.loglines = []                        # (index, text), the last 600 lines the worker printed
        self.log_n = 0
        self.downloading = False
        self.boot_task = None
        self.tail_task = None

    # ------------------------------------------------------------------ public info
    def info(self):
        return {"id": self.id, "label": self.label, "model": self.spec["name"], "family": self.spec["family"],
                "source": self.source, "status": self.status, "error": self.error, "params": self.params,
                "names": self.names, "ready": self.ready, "phases": self.phases, "summary": self.summary, "created": self.created,
                "run": self.run.path.name}

    # ------------------------------------------------------------------ what is going on in the background
    def poke(self):
        """Wake the subscribers; safe from any thread."""
        self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._notify()))

    def phase(self, key, state=None, detail=None, progress="keep"):
        for ph in self.phases:
            if ph["key"] != key:
                continue
            if state and state != ph["state"]:
                if state == "active":
                    self._phase_t[key] = time.time()
                elif state == "done" and key in self._phase_t:
                    ph["secs"] = round(time.time() - self._phase_t[key], 1)
                ph["state"] = state
            if detail is not None:
                ph["detail"] = detail
            if progress != "keep":
                ph["progress"] = progress
            self.phase_seq += 1
            self.poke()
            return

    def phase_state(self, key):
        return next(p["state"] for p in self.phases if p["key"] == key)

    def fail_phase(self, message):
        """The step that was running when it went wrong gets the error."""
        line = (message or "").strip().splitlines()[0] if message else "failed"
        for ph in self.phases:
            if ph["state"] == "active":
                self.phase(ph["key"], "error", line[:240], None)
                return
        for ph in self.phases:
            if ph["state"] == "pending":
                self.phase(ph["key"], "error", line[:240], None)
                return

    def _log_line(self, text):
        text = ANSI.sub("", text).rstrip()
        if not text.strip():
            return
        self.loglines.append((self.log_n, text))
        self.log_n += 1
        del self.loglines[:-600]
        m = TQDM.search(text)
        if m:
            self.downloading = True
            pct = int(m.group(1))
            self.phase("weights", "active" if pct < 100 else "done", f"{m.group(2)} of {m.group(3)}", pct / 100)
            return
        m = CURL.match(text)
        if m and self.downloading:
            pct = float(m.group(1))
            self.phase("weights", "active" if pct < 100 else "done", f"{pct:.0f}%", pct / 100)
            return
        if text.startswith("Downloading "):
            self.downloading = True
            name = text.split(" to ")[-1].strip("'\". ").split("/")[-1] if " to " in text else text.split("/")[-1]
            self.phase("weights", "active", f"Downloading {name}", 0.0)

    async def _tail_log(self):
        """Follows backend.log while the session lives and feeds the pop-up in the browser."""
        pos, buf = 0, ""
        idle_after_close = 0
        while True:
            try:
                with open(self.log_path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read(65536)
                    pos = f.tell()
            except OSError:
                chunk = b""
            if chunk:
                buf += chunk.decode("utf-8", "replace")
                parts = re.split(r"[\r\n]", buf)
                buf = parts.pop()
                for line in parts:
                    self._log_line(line)
                if buf and TQDM.search(buf):          # a progress bar without a line break yet
                    self._log_line(buf)
                    buf = ""
                self.poke()
            elif self.closed:
                idle_after_close += 1
                if idle_after_close > 3:
                    return
            await asyncio.sleep(0.25)

    async def finish_early(self, status, error=None):
        """The session ends before a worker ever ran (download failed, cancelled ...)."""
        if self.closed:
            return
        self.error = error
        self.status = "error" if error else "stopped"
        if error:
            self.fail_phase(error)
        try:
            self.run.update(status="error" if error else "ok", finished=now(), error=error)
        except Exception:  # noqa
            pass
        self.closed = True
        await self._push(event_bytes(type="status", status=self.status, error=self.error), {"type": "status"})

    # ------------------------------------------------------------------ worker side
    async def start(self, job, cmd, cwd, env):
        self.server = await asyncio.start_server(self._on_worker, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        cmd = cmd + ["--connect", f"127.0.0.1:{port}"]
        logf = open(self.log_path, "wb")
        self.phase("worker", "active", f"Starting Python from the '{self.spec['env']}' environment")
        self.proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(cwd), env=env, stdout=logf, stderr=asyncio.subprocess.STDOUT)
        logf.close()
        asyncio.create_task(self._wait_proc())
        asyncio.create_task(self._watchdog())
        self.tail_task = asyncio.create_task(self._tail_log())

    async def _watchdog(self):
        """A model left running with nobody watching keeps the GPU busy: stop it after IDLE_STOP seconds."""
        while not self.closed:
            await asyncio.sleep(5)
            if self.viewers == 0 and self.idle_since is not None and time.time() - self.idle_since > IDLE_STOP:
                await self.stop()
                return

    async def _notify(self):
        async with self.cond:
            self.cond.notify_all()

    async def _push(self, msg, d=None):
        if d is not None and d.get("type") in KEPT_EVENTS:
            self.events.append(msg)
            del self.events[:-300]
        await self._notify()

    async def _on_worker(self, reader, writer):
        if self.writer is not None:               # only one worker per session
            writer.close()
            return
        self.writer = writer
        self.phase("worker", "done", "Running")
        self.phase("load", "active", "Loading the model onto the device")
        try:
            while True:
                head = await reader.readexactly(HDR.size)
                kind, hl, pl = HDR.unpack(head)
                body = await reader.readexactly(hl + pl)
                if kind == 0:
                    if self.frame_msg is None:
                        self.phase("frame", "done", "Streaming")
                    self.frame_msg = head + body
                    self.seq += 1
                    await self._notify()
                else:
                    d = json.loads(body[:hl])
                    t = d.get("type")
                    if t == "status":
                        self.status = d["status"]
                    elif t == "ready":
                        self.names = {int(k): v for k, v in d.get("names", {}).items()}
                        self.ready = {k: d.get(k) for k in ("device", "model", "source", "task", "skeleton")}
                        if d.get("task") in ("segment", "pose", "classify"):    # the replay draws masks / skeleton / top classes from this
                            try:
                                self.run.update(model_task=d["task"], skeleton=d.get("skeleton"))
                            except Exception:  # noqa
                                pass
                        if self.phase_state("weights") != "done":
                            self.phase("weights", "done", "Downloaded" if self.downloading else "Found on this computer", None)
                        self.phase("load", "done", f"Ready on {d.get('device') or 'the device'}")
                        so = d.get("source") or {}
                        bits = [so.get("kind")]
                        if so.get("fps"):
                            bits.append(f"{so['fps']:.0f} fps")
                        if so.get("total"):
                            bits.append(f"{so['total']} frames")
                        self.phase("video", "done", " · ".join(str(b) for b in bits if b))
                        self.phase("frame", "active", "Waiting for the first image")
                        try:
                            self.run.update(result={"names": self.names, "live": True})   # replayable even if the server dies
                        except Exception:  # noqa
                            pass
                        self.status = "running"
                    elif t == "summary":
                        self.summary = {k: v for k, v in d.items() if k != "type"}
                    elif t == "error":
                        self.error = d.get("message")
                        self.status = "error"
                        self.fail_phase(self.error)
                    await self._push(head + body, d)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass

    async def send(self, obj):
        if self.writer is None or self.writer.is_closing():
            return
        try:
            self.writer.write((json.dumps(obj) + "\n").encode())
            await self.writer.drain()
        except ConnectionError:
            pass

    async def set_params(self, p):
        p = {k: v for k, v in p.items() if k in LIVE_KEYS}
        if not p:
            return
        self.params.update(p)
        await self.send({"set": p})
        await self._push(event_bytes(type="params", params=self.params), {"type": "params"})

    async def command(self, cmd):
        if cmd.get("cmd") == "seek":
            await self.send({"cmd": "seek", "frame": int(cmd.get("frame", 0))})

    async def stop(self):
        if self.closed:
            return
        self.stopping = True
        if self.proc is None:                     # still downloading or preparing
            if self.boot_task:
                self.boot_task.cancel()
            await self.finish_early("stopped")
            return
        await self.send({"cmd": "stop"})
        try:
            await asyncio.wait_for(self.proc.wait(), 6)
        except asyncio.TimeoutError:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 3)
            except asyncio.TimeoutError:
                self.proc.kill()

    async def _wait_proc(self):
        rc = await self.proc.wait()
        await asyncio.sleep(0.2)                  # let the reader drain the last messages
        if self.server:
            self.server.close()
        if self.writer:
            self.writer.close()
        if rc not in (0, None) and not self.error and not self.stopping:
            tail = ""
            try:
                tail = "\n".join(self.log_path.read_text(errors="replace").strip().splitlines()[-12:])
            except OSError:
                pass
            self.error = f"worker exited with code {rc}\n{tail}"
            self.fail_phase(tail.splitlines()[-1] if tail else f"worker exited with code {rc}")
        self.status = "error" if self.error else ("finished" if (self.summary or {}).get("completed") else "stopped")
        try:
            self.run.update(status="error" if self.error else "ok", finished=now(), seconds=round(time.time() - self.created, 1),
                            error=self.error, result={"speed": self.summary, "names": self.names, "live": True})
        except Exception:  # noqa
            pass
        self.closed = True
        await self._push(event_bytes(type="status", status=self.status, error=self.error), {"type": "status"})

    # ------------------------------------------------------------------ browser side
    async def subscribe(self, ws):
        """Send events and the latest frame to one browser; a system-stats event about once a second."""
        cursor, last_seq, last_sys = 0, -1, 0.0
        self.viewers += 1
        self.idle_since = None
        try:
            await self._subscribe(ws, cursor, last_seq, last_sys)
        finally:
            self.viewers -= 1
            if self.viewers == 0:
                self.idle_since = time.time()

    async def _subscribe(self, ws, cursor, last_seq, last_sys):
        await ws.send_bytes(event_bytes(type="params", params=self.params, run=self.run.path.name))     # so the controls show the real values at once
        last_phase, log_cursor = -1, 0
        while True:
            async with self.cond:
                try:
                    await asyncio.wait_for(
                        self.cond.wait_for(lambda: len(self.events) > cursor or self.seq != last_seq or self.closed
                                           or self.phase_seq != last_phase or self.log_n > log_cursor), 1.0)
                except asyncio.TimeoutError:
                    pass
                evs = self.events[cursor:]
                cursor = len(self.events)
                frame = self.frame_msg if self.seq != last_seq else None
                last_seq = self.seq
                closed = self.closed
            for m in evs:
                await ws.send_bytes(m)
            if self.phase_seq != last_phase:
                last_phase = self.phase_seq
                await ws.send_bytes(event_bytes(type="phases", phases=self.phases))
            if self.log_n > log_cursor:
                lines = [t for i, t in self.loglines if i >= log_cursor]
                log_cursor = self.log_n
                if lines:
                    await ws.send_bytes(event_bytes(type="log", lines=lines[-200:]))
            if frame is not None:
                await ws.send_bytes(frame)
            t = time.time()
            if t - last_sys >= 1.0:
                last_sys = t
                await ws.send_bytes(event_bytes(type="system", t=t, gpus=await system.gpu_stats(), uptime=round(t - self.created, 1)))
            if closed and not evs and frame is None and self.phase_seq == last_phase and self.log_n <= log_cursor:
                return


class Manager:
    def __init__(self, cfg, cat):
        self.cfg, self.cat = cfg, cat
        self.sessions = {}

    def get(self, sid):
        return self.sessions.get(sid)

    def list(self):
        return [s.info() for s in self.sessions.values()]

    async def create(self, req):
        from allyolo.backends.repo_backend import RepoBackend
        from allyolo.cli import resolve_model
        live = [s for s in self.sessions.values() if not s.closed]
        if len(live) >= MAX_SESSIONS:
            raise ValueError(f"at most {MAX_SESSIONS} sessions at once - stop one first")
        model, weights, arch = req.get("model"), req.get("weights"), req.get("arch")
        if not model and not weights:
            raise ValueError("choose a model")
        try:
            if weights:
                spec, w, label, _ = resolve_model(self.cfg, self.cat, weights, arch or model)
            else:
                spec, w, label, _ = resolve_model(self.cfg, self.cat, model)
        except SystemExit as e:
            raise ValueError(str(e))
        if spec.get("status") == "planned":
            raise ValueError(f"{spec['title']} is planned, not available yet")
        env = self.cfg.env(spec["env"])
        if not (Path(env["python"]).exists()):
            raise ValueError(f"environment '{spec['env']}' not found ({env['python']}). Run: allyolo setup {spec['env']} --yes")
        from allyolo.config import needs_own_env
        if needs_own_env(self.cat.families.get(spec["family"], spec)) and env["source"].startswith("current python"):
            raise ValueError(f"{spec['title']} needs its own environment '{spec['env']}', which is not installed yet. "
                             f"Install it on the Models page, or run: allyolo setup {spec['env']} --yes")
        if str(req.get("device", "0")).lower() != "cpu" and self.cat.families.get(spec["family"], {}).get("env_pip"):
            from allyolo.web.installer import probe_cached
            mm = ENVS.cuda_mismatch(probe_cached(env, ttl=600)) if ENVS.driver_cuda() else None
            if mm:
                raise ValueError(f"The PyTorch in '{spec['env']}' is built for CUDA {mm[0]}, and your NVIDIA driver runs CUDA {mm[1]} "
                                 f"at most, so it cannot use the GPU. Install {spec['title']} again on the Models page: AllYolo swaps "
                                 "PyTorch for a build your driver runs. Or choose CPU.")
        repo = None
        to_download = None
        if spec["backend"] == "repo":
            rb = RepoBackend(self.cfg)
            repo = rb.repo_dir(spec, env)
            if not repo.is_dir():
                raise ValueError(f"{spec['title']} repository not found. Run: allyolo setup {spec['env']} --yes")
            if w is None:                         # pretrained checkpoint: use it, or download it in the background
                url = spec.get("weights_url")
                if not url:
                    w = spec.get("weights")
                else:
                    dst = self.cfg.weights_dir / spec["family"] / Path(url).name
                    w = str(dst)
                    if not dst.exists():
                        to_download = (url, dst)
        elif spec["backend"] == "darknet":
            if w is None:                         # the weights, the network description and the class names live side by side
                to_download = []
                for url in [spec["weights_url"]] + list(spec.get("extra_urls") or []):
                    dst = self.cfg.weights_dir / spec["family"] / Path(url).name
                    if dst.name == Path(spec["weights_url"]).name:
                        w = str(dst)
                    if not dst.exists():
                        to_download.append((url, dst))
        elif spec["backend"] == "torchvision":
            if w is None:
                if str(spec.get("arch", "")).startswith("fast_rcnn"):
                    raise ValueError("Fast R-CNN has no ready-made weights. Train it on the Train page, then choose the trained "
                                     "weights (best.pt) here.")
                w = "coco"                            # the official COCO weights; torchvision downloads them the first time
        elif spec["backend"] == "transformers":
            if w is None:
                w = spec["hf"]                        # a Hugging Face Hub id: fetched into weights/huggingface/ the first time
        elif w is None:
            w = spec["weights"]
            if spec.get("weights_url"):              # AllYolo fetches it: an older Ultralytics only downloads the names it knows
                dst = self.cfg.weights_dir / "ultralytics" / Path(spec["weights"]).name
                w = str(dst)
                if not dst.exists():
                    to_download = (spec["weights_url"], dst)

        exported = None
        if w and str(w).endswith((".onnx", ".engine")):
            from allyolo import exporting as EXP
            exported = EXP.sidecar(w)
            if exported is None:
                raise ValueError("this file was not converted by AllYolo, so its image size is unknown. Convert the model again on the Export page.")
        source = str(req.get("source") or "").strip()
        if not source:
            raise ValueError("choose a video, image folder, webcam index or stream url")
        if not (source.isdigit() or "://" in source):
            p = Path(os.path.expanduser(source)).resolve()
            if not p.exists():
                raise ValueError(f"source not found: {p}")
            if not system.inside(p, system.roots(self.cfg)):
                raise ValueError("source is outside the allowed folders (web.roots in allyolo.yaml)")
            source = str(p)

        params = {
            "conf": float(req.get("conf", 0.25)), "iou": float(req.get("iou", 0.7)), "classes": req.get("classes") or None,
            "imgsz": int(req.get("imgsz") or self.cfg.defaults.get("imgsz", 640)), "realtime": bool(req.get("realtime", True)),
            "loop": bool(req.get("loop", True)), "paused": False, "preview_width": int(req.get("preview_width", 960)),
            "jpeg_quality": int(req.get("jpeg_quality", 80)),
            "slice": req.get("slice") if isinstance(req.get("slice"), dict) else None,
            "track": req.get("track") if req.get("track") in ("sort", "bytetrack") else "off",
        }
        if exported:
            params["imgsz"] = int(exported["imgsz"])           # an exported network has its size built in
        device = str(req.get("device") if req.get("device") not in (None, "") else self.cfg.defaults.get("device", "0"))
        if exported and exported.get("format") == "engine" and device == "cpu":
            raise ValueError("A TensorRT engine runs only on the GPU. Choose a GPU as the device.")
        run = Run.create(self.cfg, "predict", spec["name"], None, "live")
        sid = uuid.uuid4().hex[:8]
        job = {"backend": spec["backend"], "family": spec["family"], "arch": spec.get("arch"), "weights": w,
               "label": spec["name"], "source": source, "device": device, "imgsz": params["imgsz"],
               "pythonpath": env.get("pythonpath") or [], "run_dir": str(run.path),
               "params": dict(params, record=bool(req.get("record")), save_preds=bool(req.get("save_preds", True))),
               "overlay": req.get("overlay") or {}}
        if spec["backend"] == "torchvision":
            from allyolo.backends.torchvision_backend import proposals_cache, torch_home
            job.update(torch_home=str(torch_home(self.cfg)), cache_dir=str(proposals_cache(self.cfg)))
        if spec["backend"] == "transformers":
            from allyolo.backends.hf import hf_home
            job.update(hf_home=str(hf_home(self.cfg)), hf=spec.get("hf"))
        (run.path / "job.json").write_text(json.dumps(job, indent=1))
        run.update(model=spec["name"], family=spec["family"], label=label, backend_name=spec["backend"], weights=w, source=source,
                   params=params, status="running", started=now(), env=env, live=True)
        penv = ENVS.lib_env(env["python"])
        penv["PYTHONUNBUFFERED"] = "1"
        if (repo is not None or spec["backend"] in ("torchvision", "transformers")) and env.get("pythonpath"):
            penv["PYTHONPATH"] = os.pathsep.join(env["pythonpath"] + ([penv["PYTHONPATH"]] if penv.get("PYTHONPATH") else []))
        cwd = repo if repo is not None else (self.cfg.weights_dir / {"torchvision": "torchvision", "transformers": "huggingface"}.get(spec["backend"], "ultralytics"))
        cwd.mkdir(parents=True, exist_ok=True)
        s = Session(sid, spec, label, run, source, params)
        self.sessions[sid] = s
        s.phase("model", "done", f"{spec['title']} · environment '{spec['env']}'")
        cmd = [env["python"], str(RUNNER), "--job", str(run.path / "job.json")]
        s.boot_task = asyncio.create_task(self._boot(s, job, cmd, cwd, penv, w, to_download))
        return s

    async def _boot(self, s, job, cmd, cwd, penv, weights, to_download):
        """Everything between pressing Start and the worker running, reported step by step to the pop-up."""
        try:
            if to_download:
                files = to_download if isinstance(to_download, list) else [to_download]
                s.downloading = True
                for i, (url, dst) in enumerate(files):
                    s.phase("weights", "active", f"Downloading {dst.name}", 0.0)
                    last = [0.0]

                    def prog(done, total, i=i):
                        t = time.time()
                        if t - last[0] > 0.25 or (total and done >= total):
                            last[0] = t
                            s.phase("weights", "active", f"{human(done)} of {human(total)}" if total else human(done), (done / total) if total else None)

                    try:
                        await asyncio.to_thread(system.download, url, dst, prog, lambda: s.stopping)
                    except RuntimeError as e:
                        if s.stopping:
                            return
                        raise RuntimeError(f"could not download {url}: {e}")
                    except Exception as e:  # noqa
                        raise RuntimeError(f"could not download {url}: {e}. Download it by hand to {dst} and press Start again.")
                dst = files[0][1]
                s.phase("weights", "done", f"Downloaded {', '.join(d.name for _, d in files)}", 1.0)
            elif weights == "coco":
                s.phase("weights", "active", "Official COCO weights from torchvision (downloaded the first time, about 100-200 MB)", None)
            else:
                wp = Path(os.path.expanduser(str(weights))) if weights else None
                local = [wp, self.cfg.weights_dir / "ultralytics" / str(weights)] if wp else []
                found = next((f for f in local if f is not None and f.is_file()), None)
                if found is not None:
                    s.phase("weights", "done", f"{found.name}, {human(found.stat().st_size)}, found on this computer", None)
                else:
                    s.phase("weights", "active", f"Looking for {weights}. If it is not here, it is downloaded now.", None)
            await s.start(job, cmd, cwd, penv)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa
            await s.finish_early("error", f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e))

    async def stop(self, sid):
        s = self.sessions.get(sid)
        if s:
            await s.stop()
        return s

    async def stop_all(self):
        await asyncio.gather(*(s.stop() for s in self.sessions.values() if not s.closed), return_exceptions=True)
