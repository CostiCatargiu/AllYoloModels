#!/usr/bin/env python3
"""
Predict runner for the original repositories (YOLOv5, YOLOv7, YOLOv9 / GELAN). Executed by AllYolo with the
backend environment's interpreter and the repository as working directory, so `models`, `utils` are importable.
It loads the model with the repository's own code and draws with overlay.py, which gives the same live window,
info panel, class filter and saved video as the Ultralytics models.
Input: job.json. Output: <run_dir>/result.json and <run_dir>/preds.jsonl.
"""
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # overlay.py
sys.path.insert(0, str(Path.cwd()))                             # the repository


def main(job_file):
    job = json.loads(Path(job_file).read_text())
    run_dir = Path(job["run_dir"])
    res = {"status": "ok", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    try:
        import torch
        import overlay as OV
        import engines as EN
        imgsz = int(job.get("imgsz") or 640)
        engine = EN.load(dict(job, backend=job.get("backend") or "repo"))
        dev_name = engine.device_name
        res["versions"] = {"torch": torch.__version__, "gpu": dev_name if dev_name != "CPU" else None}
        names = engine.names
        res["names"] = names

        opts = OV.Options(job.get("overlay"))
        ids = OV.resolve_classes(opts.classes, names)
        src = job["source"]
        view = OV.View(opts, names, job.get("label") or Path(str(job["weights"])).stem, dev_name, src,
                       run_dir / "backend", total=OV.count_frames(src), is_video=OV.is_video_source(src))
        view.skeleton, view.task = getattr(engine, "skeleton", None), getattr(engine, "task", None)
        conf, iou = float(job.get("conf", 0.25)), float(job.get("iou", 0.45))
        out = run_dir / "preds.jsonl"
        n = 0
        try:
            with open(out, "w") as f:
                for img0, name, i, fps in OV.iter_source(src):
                    if i == 0 and fps:
                        view.set_source_fps(fps)
                    dets, tm = engine.predict(img0, conf, iou, ids, imgsz)
                    ms = float(sum(tm.values()))
                    h, w = img0.shape[:2]
                    rec = {"img": name, "w": w, "h": h, "ms": round(ms, 2),
                           "preds": [[c, round(s, 4), round(a, 1), round(b, 1), round(c2, 1), round(d2, 1)] for c, s, a, b, c2, d2 in (x[:6] for x in dets)]}
                    if OV.is_video_source(src):
                        rec["frame"] = i
                    f.write(json.dumps(rec) + "\n")
                    n += 1
                    if not view.frame(img0, dets, ms, name):
                        break
                    if n % 500 == 0:
                        print(f"[allyolo] {n} images/frames done", flush=True)
        finally:
            view.close()
        res["n"] = n
        res["preds"] = str(out)
        res["speed"] = view.summary()
        res["save_dir"] = str(run_dir / "backend")
    except Exception as e:  # noqa
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
        print(res["traceback"], file=sys.stderr, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    (run_dir / "result.json").write_text(json.dumps(res, indent=1, default=str))
    sys.exit(0 if res["status"] == "ok" else 1)


if __name__ == "__main__":
    main(sys.argv[1])
