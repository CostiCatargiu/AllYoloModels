#!/usr/bin/env python3
"""
Unattended-luggage job runner. Executed by AllYolo with the *backend environment's* interpreter, so it imports nothing
from allyolo. Input: a job.json. It runs the pipeline in allyolo/pipeline/unattended_luggage.py without a window:
the preview window is replaced by a JPEG that is rewritten about three times a second, and progress lines
(`@@progress <fraction> <text>`) go to the log. Everything it writes is in the job's run folder:

  preview.jpg   the latest annotated frame        annotated.mp4   the annotated video (annotated_web.mp4 when ffmpeg is found)
  events.json   the alarms                        trace.jsonl     every decision, frame by frame
  summary.json  what was run and what came out
"""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent / "pipeline"


def guard(m, name):
    """A detector whose boxes all collapse to nothing (seen with RT-DETR on some GPU set-ups) would be tracked for the whole
    video without ever finding anything. Stop after a few such frames and say which model it is, and whether the CPU is fine."""
    import numpy as np
    orig, st = m.predict, {"bad": 0, "seen": 0}

    def predict(*a, **k):
        res = orig(*a, **k)
        b = res[0].boxes if res else None
        if b is not None and len(b) and st["seen"] < 60:
            keep = b.conf.detach().cpu().numpy() >= 0.2  # at a very low threshold even a healthy model emits tiny junk boxes
            if not keep.any():
                return res
            st["seen"] += 1
            xy = b.xyxy.detach().cpu().numpy()[keep]
            if (np.maximum(xy[:, 2] - xy[:, 0], xy[:, 3] - xy[:, 1]) < 3).all():
                st["bad"] += 1
            else:
                st["bad"] = 0
            if st["bad"] >= 3:
                cpu = ""
                try:
                    r2 = orig(*a, **{**k, "device": "cpu"})[0].boxes.xyxy.cpu().numpy()
                    ok = len(r2) and (np.maximum(r2[:, 2] - r2[:, 0], r2[:, 3] - r2[:, 1]) >= 3).any()
                    cpu = " The same frame on the CPU gives proper boxes, so it is the GPU or PyTorch set-up in this environment." if ok else " The CPU gives the same collapsed boxes."
                except Exception:
                    pass
                raise RuntimeError(f"{name} returns unusable boxes (all collapsed to a point) for this video.{cpu} Use a different model, e.g. one of our luggage models or a YOLO one.")
        return res
    m.predict = predict


def adapt_models(U):
    """Make U.YOLO(...) match the attention layers of YOLOv12 weights to the installed code, so official yolo12*.pt and the
    authors' yolov12*.pt both load in either code base (the helper is the one the Live page uses)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import engines
    load = U.YOLO

    def YOLO(*a, **k):
        m = load(*a, **k)
        name = Path(str(a[0])).name if a else "model"
        net = getattr(m, "model", None)
        if hasattr(net, "modules"):
            n = engines.match_area_attention(net)
            if n:
                print(f"adapted {n} YOLOv12 attention layers of {name} to the installed code", flush=True)
        guard(m, name)
        return m
    U.YOLO = YOLO


def patched_ultralytics(src, cache, git=None):
    """Put the paper's modified Ultralytics in front of whatever is installed. With `git` ({"repo", "commit"}) the exact code
    base the patches were made for is fetched (as ultralytics_patches/setup_env.sh does) and the files of `src`
    (ultralytics_patches/v12/ultralytics ...) are laid over it. Without git, or when git fails, they are laid over a copy
    of the installed package, which only works when that is the same version. Built once, then reused."""
    import hashlib
    src = Path(src)
    files = sorted((str(f.relative_to(src)), f.stat().st_size, int(f.stat().st_mtime)) for f in src.rglob("*") if f.is_file())
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    base = None
    if git and shutil.which("git"):
        key = hashlib.sha1(json.dumps([git, files]).encode()).hexdigest()[:12]
        dest = Path(cache) / ("git-" + key)
        if not (dest / ".ok").exists():
            print(f"@@progress 0 fetching {git['repo'].split('/')[-1]} at {git['commit'][:9]} (once)", flush=True)
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            tmp = dest / "_git"
            try:
                for cmd in (["git", "init", "-q", str(tmp)], ["git", "-C", str(tmp), "remote", "add", "origin", git["repo"]],
                            ["git", "-C", str(tmp), "fetch", "-q", "--depth", "1", "origin", git["commit"]], ["git", "-C", str(tmp), "checkout", "-q", "FETCH_HEAD"]):
                    subprocess.run(cmd, check=True, capture_output=True, text=True)
                shutil.copytree(tmp / "ultralytics", dest / "ultralytics", ignore=ign)
                shutil.copytree(src, dest / "ultralytics", dirs_exist_ok=True, ignore=ign)
                shutil.rmtree(tmp, ignore_errors=True)
                (dest / ".ok").write_text(git["commit"])
            except (subprocess.CalledProcessError, OSError) as e:
                print("could not fetch the code base (" + str(getattr(e, "stderr", e)).strip()[:200] + "); using the installed package instead", flush=True)
                shutil.rmtree(dest, ignore_errors=True)
        if (dest / ".ok").exists():
            base = f"git {git['commit'][:9]}"
    if base is None:
        import importlib.util
        spec = importlib.util.find_spec("ultralytics")
        if spec is None or not spec.submodule_search_locations:
            raise SystemExit("ultralytics is not installed in this environment, so the patched files have nothing to go over.")
        inst = Path(list(spec.submodule_search_locations)[0])
        key = hashlib.sha1(json.dumps([str(inst), files]).encode()).hexdigest()[:12]
        dest = Path(cache) / key
        if not (dest / ".ok").exists():
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(inst, dest / "ultralytics", ignore=ign)
            shutil.copytree(src, dest / "ultralytics", dirs_exist_ok=True, ignore=ign)
            (dest / ".ok").write_text(str(inst))
        base = str(inst)
    sys.path.insert(0, str(dest))
    for m in [m for m in sys.modules if m == "ultralytics" or m.startswith("ultralytics.")]:
        del sys.modules[m]
    print(f"patched Ultralytics: {dest / 'ultralytics'} (over {base})", flush=True)


def main(job_file):
    job = json.loads(Path(job_file).read_text())
    for p in reversed(job.get("pythonpath") or []):
        sys.path.insert(0, p)
    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary = {"status": "error", "tracker": job.get("tracker") or "ours", "improve": job.get("improve") or [], "video": job["video"], "luggage": job["luggage"], "person": job["person"], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if job.get("patch_src"):
            patched_ultralytics(job["patch_src"], job["patch_cache"], job.get("patch_git"))
        missing = []
        for mod in ("cv2", "scipy", "ultralytics"):
            try:
                __import__(mod)
            except ImportError:
                missing.append({"cv2": "opencv-python"}.get(mod, mod))
        if missing:
            raise SystemExit("These packages are missing in this environment: " + ", ".join(missing) +
                             f".\nInstall them with:  {sys.executable} -m pip install " + " ".join(missing))
        import cv2
        dev = str(job.get("device") if job.get("device") not in (None, "") else "0")
        try:
            import torch
            if dev != "cpu" and not torch.cuda.is_available():
                raise SystemExit(f"GPU {dev} was chosen, but PyTorch in this environment cannot see a GPU ({torch.__version__}). "
                                 "Install a CUDA build of PyTorch there, or choose CPU.")
            print("device: " + (f"GPU {dev} · {torch.cuda.get_device_name(int(dev.split(',')[0]))}" if dev != "cpu" else "CPU"), flush=True)
        except ImportError:
            pass
        sys.path.insert(0, str(PIPE))
        import unattended_luggage as U
        adapt_models(U)

        cap = cv2.VideoCapture(job["video"])
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if job.get("frame_limit"):
            total = min(total, int(job["frame_limit"])) if total else int(job["frame_limit"])

        P = job.get("params") or {}
        U.MODEL_PROFILES["app"] = {"label": (job.get("label") or Path(job["luggage"]).stem).replace("\u00b7", "-").encode("ascii", "replace").decode().replace("?", ""), "person": job["person"], "luggage": job["luggage"]}
        U.MODEL_PROFILE = "app"
        U.VIDEO_IN = job["video"]
        U.DEVICE = str(job.get("device") if job.get("device") not in (None, "") else "0")
        for key, attr in (("imgsz", "IMGSZ"), ("conf_person", "CONF_PERSON"), ("conf_luggage", "CONF_LUGGAGE"), ("unattended_seconds", "UNATTENDED_SECONDS"),
                          ("owner_grace_sec", "OWNER_GRACE_SEC"), ("frame_limit", "FRAME_LIMIT"), ("only_owners", "ONLY_OWNERS"), ("clean_view", "CLEAN_VIEW"), ("hide_labels", "HIDE_LABELS")):
            if P.get(key) not in (None, ""):
                setattr(U, attr, type(getattr(U, attr))(P[key]))
        if job.get("reid_weights"):
            U.REID_WEIGHTS = job["reid_weights"]
            Path(job["reid_weights"]).parent.mkdir(parents=True, exist_ok=True)
        out_video = run_dir / "annotated.mp4"
        U.make_run_dir = lambda video, profile=None: (run_dir.mkdir(parents=True, exist_ok=True) or str(run_dir))
        U.output_video_path = lambda video_in, profile=None: str(out_video)
        dd = job.get("dedupe") or "off"
        U.DEDUPE = {"on": (0.5, 0.85), "strict": (0.4, 0.7)}.get(dd)
        print(f"duplicate boxes: {dd}", flush=True)
        U.FOCUS_BAGS = tuple(int(x) for x in (job.get("focus") or []))
        trk = job.get("tracker") or "ours"
        if trk not in ("ours", "sort", "bytetrack"):
            raise RuntimeError(f"unknown tracker {trk!r}")
        U.TRACKER = trk
        imp = [x for x in (job.get("improve") or []) if x in ("spawn", "unseen", "owner", "guard", "anchor")]
        U.IMPROVE = frozenset(imp)
        print("algorithm: " + ("improved (" + ", ".join(imp) + ")" if imp else "paper"), flush=True)
        print(f"tracker: {trk}", flush=True)
        U.SHOW = True                                  # the window calls below are replaced, so SHOW only means "call imshow every frame"

        state = {"n": 0, "last": 0.0}

        def imshow(_name, img):
            state["n"] += 1
            now = time.time()
            if now - state["last"] < 0.3:
                return
            state["last"] = now
            h, w = img.shape[:2]
            if w > 1280:
                img = cv2.resize(img, (1280, max(1, int(round(h * 1280 / w)))), interpolation=cv2.INTER_AREA)
            tmp = run_dir / "preview.tmp.jpg"
            cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            os.replace(tmp, run_dir / "preview.jpg")
            frac = min(0.99, state["n"] / total) if total else 0.0
            print(f"@@progress {frac:.4f} frame {state['n']}" + (f" of {total}" if total else ""), flush=True)

        cv2.imshow, cv2.waitKey = imshow, lambda *_a, **_k: -1
        cv2.namedWindow = cv2.resizeWindow = cv2.destroyAllWindows = lambda *_a, **_k: None

        U.run()

        ev = run_dir / "events.json"
        data = json.loads(ev.read_text()) if ev.is_file() else {}
        summary.update(status="ok", frames=data.get("frames"), fps=data.get("fps"), alarms=data.get("events") or [], params=data.get("params"),
                       script_version=data.get("script_version"))
        if out_video.is_file():
            summary["annotated"] = str(out_video)
            ff = shutil.which("ffmpeg")
            if ff:                                      # mp4v does not play in a browser: write an H.264 copy for the page
                web = run_dir / "annotated_web.mp4"
                print("@@progress 0.995 making the video playable in the browser", flush=True)
                r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(out_video), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(web)], capture_output=True, text=True)
                if r.returncode == 0 and web.is_file():
                    summary["web_video"] = str(web)
                else:
                    print("[allyolo] ffmpeg could not convert the video: " + (r.stderr or "")[-300:], flush=True)
    except SystemExit as e:
        summary["error"] = str(e.code) if isinstance(e.code, str) else f"stopped ({e.code})"
        print(summary["error"], file=sys.stderr, flush=True)
    except Exception as e:  # noqa
        summary["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    summary["seconds"] = round(time.time() - t0, 1)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    sys.exit(0 if summary["status"] == "ok" else 1)


if __name__ == "__main__":
    main(sys.argv[1])
