"""Ultralytics backend: YOLOv8, YOLOv10, YOLO11, YOLOv12, YOLO26, RT-DETR (and custom Ultralytics forks)."""
import json
import os
from pathlib import Path

from allyolo import console as C
from allyolo.backends.base import link_weights, now, run_process, show_command, write_metrics
from allyolo.config import PKG_DIR

RUNNER = PKG_DIR / "runners" / "ultra_runner.py"

_PARAM_KEYS = {
    "train": ("epochs", "imgsz", "batch", "device", "workers", "patience", "seed"),
    "val": ("imgsz", "batch", "device", "conf", "iou"),
    "predict": ("imgsz", "device", "conf", "iou", "max_det"),
    "export": ("format", "imgsz", "device", "half", "int8", "dynamic", "simplify", "opset"),
}


class UltralyticsBackend:
    name = "ultralytics"

    def __init__(self, cfg):
        self.cfg = cfg

    def prepare(self, job):
        if job.task == "train" and job.spec.get("train") is False:
            raise SystemExit(f"{job.spec['title']} cannot be trained through Ultralytics; it runs for prediction and validation only.")
        spec = job.spec
        weights = job.weights
        if job.task == "train" and weights == "":       # from scratch: build from the model yaml
            weights = spec.get("cfg")
        kw = {k: job.params[k] for k in _PARAM_KEYS[job.task] if job.params.get(k) is not None}
        kw.update(job.overrides)
        spec_job = {
            "task": job.task, "run_dir": str(job.run.path) if job.run else "<run>", "weights": weights,
            "arch": spec.get("arch"), "data": str(job.data) if job.data else None, "split": job.split,
            "source": job.source, "kwargs": kw, "overlay": job.params.get("overlay"), "slice": job.params.get("slice"),
            "label": spec.get("name"), "pythonpath": job.env.get("pythonpath") or [],
            "is_video": bool(job.source and Path(str(job.source)).suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}),
        }
        cwd = self.cfg.weights_dir / "ultralytics"     # where Ultralytics drops downloaded checkpoints
        if spec.get("weights_url") and weights == spec.get("weights") and not job.dry_run and not (cwd / str(weights)).exists():
            from allyolo.backends.base import download    # an older Ultralytics does not download names it does not know
            weights = str(download(spec["weights_url"], cwd / str(weights)))
            spec_job["weights"] = weights
        cmd = [job.env["python"], str(RUNNER), "<job.json>"]
        return spec_job, cmd, cwd

    def run(self, job):
        spec_job, cmd, cwd = self.prepare(job)
        if job.dry_run:
            C.kv([(k, C.esc(json.dumps(v))) for k, v in spec_job.items() if v not in (None, [], {})], "job (dry run)")
            show_command(cmd, cwd)
            return {"status": "dry-run"}
        cwd.mkdir(parents=True, exist_ok=True)
        jf = job.run.path / "job.json"
        jf.write_text(json.dumps(spec_job, indent=1))
        cmd[-1] = str(jf)
        job.run.update(status="running", started=now(), backend={"name": self.name, "env": job.env, "command": cmd})
        show_command(cmd, cwd)
        rc, _ = run_process(cmd, cwd=cwd, log_file=job.run.path / "logs" / "backend.log")
        rf = job.run.path / "result.json"
        res = json.loads(rf.read_text()) if rf.exists() else {"status": "error", "error": f"runner exited with {rc}, no result.json"}
        if rc == 130:
            res["status"] = "interrupted"
        out = {"status": res.get("status"), "error": res.get("error"), "versions": res.get("versions"),
               "model_info": res.get("model_info"), "seconds": res.get("seconds"), "names": res.get("names")}
        if res.get("metrics"):
            extra = {"model_info": res.get("model_info") or {}}
            if job.task == "val":
                extra["split"] = job.split
            out["metrics"] = write_metrics(job.run, res["metrics"], extra)
        if job.task == "train" and res.get("save_dir"):
            link_weights(job.run, Path(res["save_dir"]) / "weights")
            out["best"] = res.get("best")
        if job.task == "predict":
            out["preds"] = res.get("preds")
            out["n"] = res.get("n")
            out["speed"] = res.get("speed")
        if job.task == "export" and res.get("file"):
            out["file"] = res["file"]
            src = Path(res["file"])
            if src.is_file():                      # keep a copy with the export run
                import shutil
                dst = job.run.path / src.name
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
                out["file"] = str(dst)
        out["save_dir"] = res.get("save_dir")
        return out
