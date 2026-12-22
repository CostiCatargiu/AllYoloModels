"""Video utilities for the web page: cut, merge, grid of several videos, and a browser-playable copy for preview.

Every operation runs ffmpeg in a background thread; the page polls the job for progress. Results go to
<runs>/utilities unless an output path is given, so the media endpoint can serve them for preview.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from . import system

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
PLAYABLE = {".mp4", ".webm", ".m4v", ".mov"}


class ToolError(ValueError):
    pass


def ffmpeg():
    return shutil.which("ffmpeg")


def out_dir(cfg) -> Path:
    d = cfg.runs_dir / "utilities"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _video(cfg, path) -> Path:
    p = Path(os.path.expanduser(str(path or ""))).resolve()
    if not p.is_file():
        raise ToolError(f"No video at {path}")
    if p.suffix.lower() not in system.VIDEO_EXT:
        raise ToolError(f"{p.name} is not a video file")
    return p


def _output(cfg, out, default_name: str, inputs: list[Path]) -> Path:
    if out:
        p = Path(os.path.expanduser(str(out))).resolve()
        if p.suffix.lower() not in system.VIDEO_EXT:
            p = p.with_suffix(".mp4")
    else:
        p = out_dir(cfg) / default_name
    if any(p == i for i in inputs):
        raise ToolError("The output would overwrite an input video. Choose another name.")
    if not system.inside(p, system.roots(cfg) + [cfg.runs_dir.resolve()]):
        raise ToolError("The output must be inside a folder this app can open (see the folder browser).")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def info(path) -> dict:
    """Duration, size, fps and whether there is audio, from ffprobe (falls back to OpenCV)."""
    p = Path(path)
    fp = shutil.which("ffprobe")
    if fp:
        r = subprocess.run([fp, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)], capture_output=True, text=True)
        if r.returncode == 0:
            d = json.loads(r.stdout or "{}")
            v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
            fr = v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1"
            try:
                a, b = fr.split("/")
                fps = float(a) / float(b) if float(b) else 0.0
            except ValueError:
                fps = 0.0
            dur = float(d.get("format", {}).get("duration") or v.get("duration") or 0)
            return {"duration": dur, "w": v.get("width"), "h": v.get("height"), "fps": fps,
                    "audio": any(s.get("codec_type") == "audio" for s in d.get("streams", []))}
    try:
        import cv2
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        res = {"duration": n / fps if fps else 0, "w": int(cap.get(3)), "h": int(cap.get(4)), "fps": fps, "audio": False}
        cap.release()
        return res
    except Exception:
        return {"duration": 0, "w": None, "h": None, "fps": 0, "audio": False}


def _stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:60] or "video"


def _clock(t: float) -> str:
    return f"{int(t // 60):02d}m{int(t % 60):02d}s"


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


# ---------------------------------------------------------------------------------------------- the operations
def plan(cfg, req: dict) -> dict:
    """Validate a request and build the ffmpeg command. Raises ToolError with a message for the page."""
    if not ffmpeg():
        raise ToolError("ffmpeg was not found. Install it (for example: sudo apt install ffmpeg) and restart the app.")
    op = req.get("op")
    if op == "preview":
        src = _video(cfg, req.get("input"))
        st = src.stat()
        key = f"{_safe(src.stem)}__{abs(hash((str(src), st.st_size, int(st.st_mtime)))) % 10**8:08d}.mp4"
        out = out_dir(cfg) / ".preview" / key
        out.parent.mkdir(parents=True, exist_ok=True)
        i = info(src)
        return {"op": op, "title": f"Playable copy of {src.name}", "inputs": [str(src)], "output": str(out), "total": i["duration"],
                "cached": out.is_file() and out.stat().st_size > 0,
                "cmd": [ffmpeg(), "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a?", *ENC, "-c:a", "aac", str(out)]}

    if op == "cut":
        src = _video(cfg, req.get("input"))
        i = info(src)
        dur = i["duration"] or 0
        segs = req.get("segments") or [[req.get("start") or 0, req.get("end") or 0]]
        clean = []
        for s0, s1 in segs:
            a0 = max(0.0, float(s0 or 0))
            a1 = float(s1 or 0) or dur
            if dur:
                a1 = min(a1, dur)
            if a1 - a0 < 0.04:
                raise ToolError("Each section must end after it starts.")
            clean.append((a0, a1))
        if len(clean) > 50:
            raise ToolError("At most 50 sections at a time.")
        fast = bool(req.get("fast"))
        join = bool(req.get("join")) and len(clean) > 1
        ext = src.suffix if fast and not join else ".mp4"
        if join:
            k = len(clean)
            fc = ";".join(f"[0:v:0]trim=start={a0:.3f}:end={a1:.3f},setpts=PTS-STARTPTS,format=yuv420p[v{n}]" for n, (a0, a1) in enumerate(clean))
            fc += ";" + "".join(f"[v{n}]" for n in range(k)) + f"concat=n={k}:v=1:a=0[out]"
            out = _output(cfg, req.get("output"), f"{_stamp()}__cut__{_safe(src.stem)}__{k}sections.mp4", [src])
            steps = [{"cmd": [ffmpeg(), "-y", "-i", str(src), "-filter_complex", fc, "-map", "[out]", *ENC, str(out)],
                      "total": sum(a1 - a0 for a0, a1 in clean), "output": str(out)}]
            title = f"Cut {src.name}: {k} sections joined"
        else:
            steps = []
            for n, (a0, a1) in enumerate(clean):
                tag = f"__{n + 1:02d}" if len(clean) > 1 else ""
                nm = f"{_stamp()}__cut__{_safe(src.stem)}{tag}__{_clock(a0)}-{_clock(a1)}{ext}"
                given = req.get("output") if len(clean) == 1 else None
                if req.get("output") and len(clean) > 1:      # a name for several files: number them
                    base = Path(os.path.expanduser(str(req["output"])))
                    given = str(base.with_name(f"{base.stem}_{n + 1:02d}{base.suffix or ext}"))
                out = _output(cfg, given, nm, [src])
                if fast:   # no re-encoding: instant, but cuts only at keyframes
                    cmd = [ffmpeg(), "-y", "-ss", f"{a0:.3f}", "-i", str(src), "-t", f"{a1 - a0:.3f}", "-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero", str(out)]
                else:
                    cmd = [ffmpeg(), "-y", "-ss", f"{a0:.3f}", "-i", str(src), "-t", f"{a1 - a0:.3f}", "-map", "0:v:0", "-map", "0:a?", *ENC, "-c:a", "aac", str(out)]
                steps.append({"cmd": cmd, "total": a1 - a0, "output": str(out)})
            title = f"Cut {src.name} {_clock(clean[0][0])}–{_clock(clean[0][1])}" if len(clean) == 1 else f"Cut {src.name}: {len(clean)} sections"
        return {"op": op, "title": title, "inputs": [str(src)], "output": steps[0]["output"], "outputs": [x["output"] for x in steps],
                "total": sum(x["total"] for x in steps), "steps": steps}

    if op in ("merge", "grid"):
        srcs = [_video(cfg, p) for p in (req.get("inputs") or [])]
        if len(srcs) < (2 if op == "merge" else 1):
            raise ToolError("Add at least two videos." if op == "merge" else "Add at least one video.")
        if len(srcs) > 16:
            raise ToolError("At most 16 videos at a time.")
        infos = [info(s) for s in srcs]
        w0, h0 = infos[0]["w"] or 1280, infos[0]["h"] or 720
        fps = float(req.get("fps") or 0) or max(1.0, round(infos[0]["fps"] or 25, 3))

        if op == "merge":
            W, H = int(req.get("width") or w0), 0
            H = int(req.get("height") or round(W * h0 / w0))
            W, H = W - W % 2, H - H % 2
            parts = [f"[{k}:v:0]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{k}]"
                     for k in range(len(srcs))]
            fc = ";".join(parts) + ";" + "".join(f"[v{k}]" for k in range(len(srcs))) + f"concat=n={len(srcs)}:v=1:a=0[out]"
            name = f"{_stamp()}__merge__{_safe(srcs[0].stem)}__{len(srcs)}videos.mp4"
            out = _output(cfg, req.get("output"), name, srcs)
            ins = [x for s in srcs for x in ("-i", str(s))]
            return {"op": op, "title": f"Merge {len(srcs)} videos", "inputs": [str(s) for s in srcs], "output": str(out),
                    "total": sum(x["duration"] for x in infos), "cmd": [ffmpeg(), "-y", *ins, "-filter_complex", fc, "-map", "[out]", *ENC, str(out)]}

        # grid
        n = len(srcs)
        cols = int(req.get("cols") or 0) or math.ceil(math.sqrt(n))
        cols = max(1, min(cols, n))
        rows = math.ceil(n / cols)
        cw = int(req.get("cell") or 640)
        cw -= cw % 2
        ch = round(cw * h0 / w0)
        ch -= ch % 2
        labels = bool(req.get("labels", True))
        longest = req.get("until") == "longest"
        parts = []
        for k, s in enumerate(srcs):
            f = f"[{k}:v:0]scale={cw}:{ch}:force_original_aspect_ratio=decrease,pad={cw}:{ch}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps},format=yuv420p"
            if longest:
                extra = max(x["duration"] for x in infos) - infos[k]["duration"]
                if extra > 0.05:
                    f += f",tpad=stop_mode=clone:stop_duration={extra:.3f}"
            if labels:
                titles = req.get("titles") or []
                txt = (titles[k] if k < len(titles) and titles[k] else s.stem)
                txt = re.sub(r"[^A-Za-z0-9 ._-]", "", str(txt))[:48] or f"video {k + 1}"
                f += f",drawtext=text='{txt}':x=10:y=10:fontsize={max(14, cw // 28)}:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6"
            parts.append(f + f"[v{k}]")
        layout = "|".join(f"{(k % cols) * cw}_{(k // cols) * ch}" for k in range(n))
        if n == 1:
            fc = ";".join(parts).replace("[v0]", "[out]")
        else:
            fc = ";".join(parts) + ";" + "".join(f"[v{k}]" for k in range(n)) + f"xstack=inputs={n}:layout={layout}:fill=black:shortest={0 if longest else 1}[out]"
        durs = [x["duration"] for x in infos]
        name = f"{_stamp()}__grid__{cols}x{rows}__{_safe(srcs[0].stem)}.mp4"
        out = _output(cfg, req.get("output"), name, srcs)
        ins = [x for s in srcs for x in ("-i", str(s))]
        return {"op": op, "title": f"Grid of {n} videos ({cols}×{rows})", "inputs": [str(s) for s in srcs], "output": str(out),
                "total": max(durs) if longest else min(durs), "labels": labels,
                "cmd": [ffmpeg(), "-y", *ins, "-filter_complex", fc, "-map", "[out]", *ENC, str(out)]}

    raise ToolError(f"Unknown operation {op!r}")


# ---------------------------------------------------------------------------------------------- jobs
def _public(j: dict) -> dict:
    return {k: j[k] for k in ("id", "op", "title", "status", "progress", "output", "outputs", "inputs", "error", "started", "finished", "log")}


def _part(out: str) -> str:
    """ffmpeg writes here first; the file gets its real name only when it is complete."""
    o = Path(out)
    return str(o.with_name(o.stem + ".part" + o.suffix))


def start(cfg, req: dict) -> dict:
    p = plan(cfg, req)
    outs = set(p.get("outputs") or [p["output"]])
    with _lock:
        busy = [j for j in _jobs.values() if j["status"] == "running" and outs & set(j["outputs"])]
    if busy:
        raise ToolError(f"{Path(next(iter(outs & set(busy[0]['outputs'])))).name} is being written by a job that is still running. "
                        "Wait for it to finish, or choose another name.")
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "op": p["op"], "title": p["title"], "status": "running", "progress": 0.0, "output": p["output"], "outputs": p.get("outputs") or [p["output"]], "inputs": p["inputs"],
           "error": None, "started": time.time(), "finished": None, "log": "", "proc": None, "stop": False}
    with _lock:
        _jobs[jid] = job
    if p.get("cached"):
        job.update(status="done", progress=1.0, finished=time.time())
        return _public(job)
    threading.Thread(target=_run, args=(job, p), daemon=True).start()
    return _public(job)


def _exec(job, cmd, total, base=0.0, whole=0.0):
    cmd = cmd[:1] + ["-hide_banner", "-nostats", "-loglevel", "error", "-progress", "pipe:1"] + cmd[1:]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    job["proc"] = proc
    err = []
    t = threading.Thread(target=lambda: err.extend(proc.stderr), daemon=True)
    t.start()
    for line in proc.stdout:
        if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
            try:
                us = int(line.split("=", 1)[1])
                if total:
                    done = min(us / 1e6, total)
                    job["progress"] = min(0.99, (base + done) / whole) if whole else min(0.99, done / total)
            except ValueError:
                pass
    proc.wait()
    t.join(timeout=2)
    return proc.returncode, "".join(err)[-4000:]


def _run(job, p):
    steps = p.get("steps") or [{"cmd": p["cmd"], "total": p["total"], "output": p["output"]}]
    for st in steps:                       # write to a temporary name, rename when complete
        st["final"] = st["output"]
        st["output"] = _part(st["final"])
        st["cmd"] = st["cmd"][:-1] + [st["output"]]
    whole = sum(x["total"] for x in steps) or 0.0
    base = 0.0
    try:
        for st in steps:
            code, err = _exec(job, st["cmd"], st["total"], base, whole)
            if code != 0 and p["op"] == "grid" and p.get("labels") and "drawtext" in err.lower():
                # this ffmpeg has no font support: make the grid without the titles
                job["log"] += "This ffmpeg cannot draw text, so the grid is made without titles.\n"
                cmd = list(st["cmd"])
                i = cmd.index("-filter_complex")
                cmd[i + 1] = re.sub(r",drawtext=[^\[;]*", "", cmd[i + 1])
                code, err = _exec(job, cmd, st["total"], base, whole)
            job["log"] += err
            if job["stop"]:
                job.update(status="stopped", error="Stopped.")
                Path(st["output"]).unlink(missing_ok=True)
                return
            if code != 0 or not Path(st["output"]).is_file():
                job.update(status="failed", error=(err.strip().splitlines() or ["ffmpeg failed"])[-1])
                Path(st["output"]).unlink(missing_ok=True)
                return
            os.replace(st["output"], st["final"])
            base += st["total"]
        job.update(status="done", progress=1.0)
    except Exception as e:  # noqa: BLE001
        job.update(status="failed", error=str(e))
    finally:
        job["finished"] = time.time()
        job["proc"] = None


def get(jid) -> dict | None:
    j = _jobs.get(jid)
    return _public(j) if j else None


def jobs() -> list[dict]:
    return [_public(j) for j in sorted(_jobs.values(), key=lambda j: -j["started"])][:30]


def stop(jid) -> bool:
    j = _jobs.get(jid)
    if not j or j["status"] != "running":
        return False
    j["stop"] = True
    if j["proc"]:
        j["proc"].terminate()
    return True


def outputs(cfg) -> list[dict]:
    d = out_dir(cfg)
    res = []
    for f in sorted(d.glob("*"), key=lambda f: -f.stat().st_mtime):
        if f.is_file() and f.suffix.lower() in system.VIDEO_EXT and ".part." not in f.name:
            res.append({"path": str(f), "name": f.name, "size": f.stat().st_size, "mtime": f.stat().st_mtime})
    return res[:200]


def delete(cfg, path) -> None:
    p = Path(os.path.expanduser(str(path))).resolve()
    if p.parent != out_dir(cfg).resolve() or not p.is_file():
        raise ToolError("Only files made here (in the utilities folder) can be deleted from this page.")
    p.unlink()
