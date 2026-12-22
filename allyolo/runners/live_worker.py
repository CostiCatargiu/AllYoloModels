#!/usr/bin/env python3
"""
Live inference worker for the AllYolo web app. One process per session, started with the backend
environment's interpreter (so YOLOv5, YOLOv8 ... YOLOv12 each run in the right environment).

  live_worker.py --job job.json --connect 127.0.0.1:PORT

It connects to the web server, loads the model, reads the source frame by frame, runs inference and streams
  frame  =  JPEG (downscaled preview) + detections (normalised 0..1) + timings
over the socket. The server sends back small JSON commands, applied on the very next frame:
  {"set": {"conf":0.3, "iou":0.5, "classes":[0,2], "imgsz":640, "realtime":true, "loop":true, "paused":false,
           "preview_width":960, "jpeg_quality":80}}
  {"cmd": "seek", "frame": 120}      {"cmd": "stop"}

Wire format (both directions of data): <B kind><I header_len><I payload_len> header(JSON) payload(bytes)
  kind 0 = frame (payload = JPEG)     kind 1 = event (header only)
Commands from the server are JSON lines.
"""
import argparse
import json
import socket
import struct
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

HDR = struct.Struct("<BII")


class Link:
    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port), timeout=30)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.lock = threading.Lock()
        self.params = {}
        self.dirty = False
        self.seek = None
        self.stop = False
        self.alive = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        buf = b""
        try:
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if "set" in msg:
                        self.params.update(msg["set"])
                        self.dirty = True
                    elif msg.get("cmd") == "stop":
                        self.stop = True
                    elif msg.get("cmd") == "seek":
                        self.seek = int(msg.get("frame", 0))
        except OSError:
            pass
        self.alive = False
        self.stop = True

    def send(self, kind, header, payload=b""):
        h = json.dumps(header, separators=(",", ":")).encode()
        with self.lock:
            self.sock.sendall(HDR.pack(kind, len(h), len(payload)) + h + payload)

    def event(self, **kw):
        try:
            self.send(1, kw)
        except OSError:
            self.alive = False
            self.stop = True


# ------------------------------------------------------------------------------------------ sources
class Source:
    """Video file, webcam index, stream url, image or folder of images. seek() works for video files."""

    def __init__(self, src, cv2, ov):
        self.cv2, self.ov, self.src = cv2, ov, str(src)
        p = Path(self.src)
        self.kind = "images" if (p.is_dir() or p.suffix.lower() in ov.IMG_EXT) and not self.src.isdigit() else "video"
        self.live = self.src.isdigit() or "://" in self.src
        self.files = []
        self.cap = None
        self.fps = 30.0
        self.total = None
        self.i = 0
        if self.kind == "images":
            self.files = sorted(f for f in p.rglob("*") if f.suffix.lower() in ov.IMG_EXT) if p.is_dir() else [p]
            self.total = len(self.files)
            self.fps = 10.0
            if not self.files:
                raise RuntimeError(f"no images found in {self.src}")
        else:
            self.cap = cv2.VideoCapture(int(self.src) if self.src.isdigit() else self.src)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open source: {self.src}")
            f = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = f if f and f > 1 else 30.0
            n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.total = n if n > 0 and not self.live else None

    def seekable(self):
        return self.total is not None and not self.live

    def read(self):
        """-> (frame, index) or (None, None) at the end."""
        if self.kind == "images":
            while self.i < len(self.files):
                im = self.cv2.imread(str(self.files[self.i]))
                self.i += 1
                if im is not None:
                    return im, self.i - 1
            return None, None
        ok, im = self.cap.read()
        if not ok:
            return None, None
        self.i += 1
        return im, self.i - 1

    def seek(self, n):
        n = max(0, min(int(n), (self.total or 1) - 1))
        if self.kind == "images":
            self.i = n
        else:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, n)
            self.i = n

    def rewind(self):
        self.seek(0)

    def release(self):
        if self.cap is not None:
            self.cap.release()


# ------------------------------------------------------------------------------------------ detections on the wire
def norm(d, w, h):
    """(cls, conf, x1, y1, x2, y2[, extra]) in pixels -> the same with every coordinate as a fraction of the frame."""
    c, s, a, b, x2, y2 = d[:6]
    out = [int(c), round(float(s), 4), round(a / w, 5), round(b / h, 5), round(x2 / w, 5), round(y2 / h, 5)]
    if len(d) > 6 and isinstance(d[6], dict):
        e = {}
        if d[6].get("id") is not None:
            e["id"] = int(d[6]["id"])
        if d[6].get("s"):
            e["s"] = [round(v / (w if i % 2 == 0 else h), 4) for i, v in enumerate(d[6]["s"])]
        if d[6].get("k"):
            e["k"] = [round(v / w, 4) if i % 3 == 0 else round(v / h, 4) if i % 3 == 1 else round(v, 2) for i, v in enumerate(d[6]["k"])]
        if e:
            out.append(e)
    return out


def pix(d):
    """The same detection for preds.jsonl, in pixels (outline and keypoints included)."""
    c, s, a, b, x2, y2 = d[:6]
    out = [int(c), round(float(s), 4), round(a, 1), round(b, 1), round(x2, 1), round(y2, 1)]
    if len(d) > 6 and isinstance(d[6], dict) and (d[6].get("s") or d[6].get("k") or d[6].get("id") is not None):
        out.append({k: v for k, v in d[6].items() if k in ("s", "k", "id") and v not in (None, [], "")})
    return out


# ------------------------------------------------------------------------------------------ tracking
class Tracking:
    """SORT / ByteTrack on top of the detections, one tracker per class. Boxes come back with an `id` in their extras."""

    def __init__(self):
        self.kind, self.trk, self.idx, self.last = "off", {}, None, []

    def reset(self, kind="off"):
        self.kind, self.trk, self.idx, self.last = kind, {}, None, []

    def floor(self, conf):
        return min(conf, 0.1) if self.kind == "bytetrack" else conf

    def apply(self, dets, conf, idx):
        import numpy as np
        from simple_trackers import Tracker
        if self.idx is not None and idx != self.idx and idx != self.idx + 1:
            self.trk = {}                                   # a jump in the video: the old identities mean nothing
        if idx == self.idx:                                 # the same frame again (paused, or a setting changed): keep the ids
            out = []
            for d in dets:
                if float(d[1]) < conf:
                    continue
                best, bi = 0.0, None
                for o in self.last:
                    if int(o[0]) != int(d[0]):
                        continue
                    a, b = np.array(d[2:6], float), np.array(o[2:6], float)
                    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                    if iw > 0 and ih > 0:
                        v = iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih)
                        if v > best:
                            best, bi = v, o
                tid = bi[6].get("id") if bi is not None and len(bi) > 6 else None
                if tid is not None:
                    out.append(self._with(d, tid))
            return out
        self.idx = idx
        out = []
        for c in sorted({int(d[0]) for d in dets}) + [k for k in self.trk if k not in {int(d[0]) for d in dets}]:
            t = self.trk.get(c)
            if t is None:
                t = self.trk[c] = Tracker(self.kind, max_age=30)
            mine = [d for d in dets if int(d[0]) == c]
            hi = [d for d in mine if float(d[1]) >= conf]
            lo = [d for d in mine if float(d[1]) < conf] if self.kind == "bytetrack" else []
            hi_ids, lo_ids = t.update([d[2:6] for d in hi], [d[2:6] for d in lo])
            out += [self._with(d, i) for d, i in zip(hi, hi_ids) if i is not None]
            out += [self._with(d, i) for d, i in zip(lo, lo_ids) if i is not None]
        self.last = out
        return out

    @staticmethod
    def _with(d, tid):
        extra = dict(d[6]) if len(d) > 6 and isinstance(d[6], dict) else {}
        extra["id"] = int(tid)
        return (*d[:6], extra)


# ------------------------------------------------------------------------------------------ main loop
def run(job, link):
    import cv2
    import engines as EN
    import overlay as OV
    import slicing as SL

    P = dict(job.get("params") or {})
    P.update(link.params)
    link.event(type="status", status="loading", message="loading model")
    engine = SL.Sliced(EN.load(job))
    names = engine.names
    src = Source(job["source"], cv2, OV)
    link.event(type="ready", names={str(k): v for k, v in names.items()}, device=engine.device_name,
               task=getattr(engine, "task", "detect"), skeleton=getattr(engine, "skeleton", None),
               model=job.get("label"), source={"path": src.src, "kind": src.kind, "fps": round(src.fps, 3), "total": src.total,
                                               "seekable": src.seekable(), "live": src.live})

    run_dir = Path(job["run_dir"]) if job.get("run_dir") else None
    preds_f = open(run_dir / "preds.jsonl", "w") if run_dir and P.get("save_preds", True) else None
    view = None
    if P.get("record") and run_dir:
        o = dict(job.get("overlay") or {})
        o.update(save=True, show=False)
        view = OV.View(OV.Options(o), names, job.get("label") or "", engine.device_name, src.src, run_dir / "backend",
                       total=src.total, is_video=src.kind == "video")
        view.set_source_fps(src.fps)
        view.skeleton = getattr(engine, "skeleton", None)
        view.task = getattr(engine, "task", None)

    fps_win = deque(maxlen=30)
    times = []
    last_img, last_idx = None, 0
    n_sent, loops = 0, 0
    next_t = time.perf_counter()
    ended = False
    completed = False
    link.event(type="status", status="running")
    status = "running"

    warned = []
    tracking = Tracking()

    def process(img, idx):
        nonlocal n_sent
        pp = {**P, **link.params}
        classes = pp.get("classes") or None
        engine.cfg = SL.config(pp.get("slice"))
        kind = pp.get("track") if pp.get("track") in ("sort", "bytetrack") and getattr(engine, "task", "detect") != "classify" else "off"
        if kind != tracking.kind:
            tracking.reset(kind)
        cf = tracking.floor(pp.get("conf", 0.25)) if kind != "off" else pp.get("conf", 0.25)
        try:
            dets, tm = engine.predict(img, cf, pp.get("iou", 0.7), classes, pp.get("imgsz", 640))
        except ValueError as e:                              # too many tiles: say so and carry on with the whole picture
            if not engine.cfg:
                raise
            if not warned:
                warned.append(1)
                print(f"[allyolo] sliced inference is off: {e}", flush=True)
            engine.cfg = None
            dets, tm = engine.predict(img, cf, pp.get("iou", 0.7), classes, pp.get("imgsz", 640))
        if kind != "off":
            dets = tracking.apply(dets, float(pp.get("conf", 0.25)), idx)
        total = float(sum(tm.values()))
        h, w = img.shape[:2]
        pw = int(pp.get("preview_width") or 960)
        small = img
        if pw > 0 and w > pw:
            small = cv2.resize(img, (pw, max(1, int(round(h * pw / w)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(pp.get("jpeg_quality") or 80)])
        now = time.perf_counter()
        fps_win.append(now)
        fps = (len(fps_win) - 1) / (fps_win[-1] - fps_win[0]) if len(fps_win) > 1 and fps_win[-1] > fps_win[0] else 0.0
        hdr = {"frame": idx, "total": src.total, "w": w, "h": h, "pw": small.shape[1], "ph": small.shape[0],
               "dets": [norm(d, w, h) for d in dets],
               "t": {"pre": round(tm["pre"], 2), "inf": round(tm["inf"], 2), "post": round(tm["post"], 2), "total": round(total, 2)},
               "fps": round(fps, 2), "loop": loops, "ts": time.time()}
        if engine.cfg:
            hdr["grid"] = SL.grid(img.shape, engine.cfg)
        if ok:
            link.send(0, hdr, buf.tobytes())
        n_sent += 1
        times.append(total)
        if preds_f is not None:
            rec = {"img": f"{Path(src.src).stem}_{idx:06d}", "frame": idx, "w": w, "h": h, "ms": round(total, 2), "preds": [pix(d) for d in dets]}
            if src.kind == "images" and idx < len(src.files):
                f = src.files[idx]
                rec["file"] = f.relative_to(src.src).as_posix() if Path(src.src).is_dir() else f.name
            preds_f.write(json.dumps(rec) + "\n")
        if view is not None:
            view.min_prob = float(pp.get("conf") or 0.0)
            view.frame(img, dets, total, f"{idx:06d}.jpg")

    try:
        while not link.stop:
            pp = {**P, **link.params}
            if link.seek is not None and src.seekable():
                src.seek(link.seek)
                link.seek = None
                if ended:
                    ended = False
                    link.event(type="status", status="running")
                last_img = None
                next_t = time.perf_counter()
                if pp.get("paused"):                    # show the target frame even when paused
                    im, idx = src.read()
                    if im is not None:
                        last_img, last_idx = im, idx
                        process(im, idx)
                        src.seek(idx)
                    continue
            paused = bool(pp.get("paused")) or ended
            if paused:
                if link.dirty and last_img is not None:
                    link.dirty = False
                    process(last_img, last_idx)          # re-run the same frame with the new thresholds
                else:
                    link.dirty = False
                    time.sleep(0.03)
                if ended and pp.get("loop") and src.seekable():
                    src.rewind()
                    ended = False
                    loops += 1
                    link.event(type="status", status="running")
                continue
            link.dirty = False
            img, idx = src.read()
            if img is None:
                if pp.get("loop") and src.kind == "video" and not src.live and src.total:
                    src.rewind()
                    loops += 1
                    continue
                if pp.get("loop") and src.kind == "images":
                    src.rewind()
                    loops += 1
                    continue
                completed = True                         # not looping: the run is over, free the GPU and save it
                break
            last_img, last_idx = img, idx
            process(img, idx)
            if pp.get("realtime", True) and not src.live:
                next_t += 1.0 / src.fps
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -0.5:                       # far behind (slow model): do not try to catch up
                    next_t = time.perf_counter()
            else:
                next_t = time.perf_counter()
    finally:
        src.release()
        if preds_f is not None:
            preds_f.close()
        if view is not None:
            view.close()
    avg = sum(times) / len(times) if times else 0.0
    summary = {"frames": n_sent, "avg_ms": round(avg, 2), "avg_fps": round(1000.0 / avg, 1) if avg > 0 else None,
               "output": str(view.writer_path) if view is not None and view.writer_path else None, "completed": completed}
    link.event(type="summary", **summary)
    return summary


def restart_requested(job, link):
    """An update can ask a running web app to restart itself into the new version: it writes <project>/.allyolo-restart,
    and the next live session hands the server to restart_server.py instead of running (for servers older than the
    /api/server/restart request)."""
    try:
        root = Path(job["run_dir"]).parents[2]
        marker = root / ".allyolo-restart"
        if not marker.is_file():
            return False
        import os
        started = os.stat(f"/proc/{os.getppid()}").st_ctime          # when the web app process started
        stale = started >= marker.stat().st_mtime                     # it was (re)started after the request: nothing to do
        marker.unlink()
        if stale:
            return False
    except (KeyError, IndexError, OSError):
        return False
    import subprocess
    subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "restart_server.py"), str(os.getppid())],
                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    link.event(type="error", message="The AllYolo web app is restarting with its new version. Reload the page in a few seconds.")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--connect", required=True)
    a = ap.parse_args()
    job = json.loads(Path(a.job).read_text())
    host, port = a.connect.rsplit(":", 1)
    link = Link(host, int(port))
    if restart_requested(job, link):
        return
    code = 0
    try:
        run(job, link)
    except Exception as e:  # noqa
        code = 1
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        link.event(type="error", message=f"{type(e).__name__}: {e}", traceback=tb[-1500:])
    try:
        link.sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sys.exit(code)


if __name__ == "__main__":
    main()
