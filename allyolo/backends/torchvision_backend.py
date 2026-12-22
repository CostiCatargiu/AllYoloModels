"""torchvision backend: Faster R-CNN, Mask R-CNN, Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite and Fast R-CNN.

The models come with torchvision (official COCO weights, downloaded by torchvision into <weights>/torchvision the first
time); AllYolo adds training and validation on YOLO-format datasets with the same metrics as the YOLO families
(runners/tv_runner.py, runners/tvdet.py)."""
import json
from pathlib import Path

from allyolo import console as C
from allyolo.backends.base import link_weights, now, run_process, show_command, write_metrics
from allyolo.config import PKG_DIR

RUNNER = PKG_DIR / "runners" / "tv_runner.py"

_PARAM_KEYS = {
    "train": ("epochs", "imgsz", "batch", "device", "workers", "patience", "seed"),
    "val": ("imgsz", "batch", "device", "conf", "iou", "workers"),
    "predict": ("imgsz", "device", "conf", "iou", "max_det"),
}


def torch_home(cfg):
    return cfg.weights_dir / "torchvision"


def proposals_cache(cfg):
    return cfg.root / "cache" / "selective-search"


class TorchvisionBackend:
    name = "torchvision"

    def __init__(self, cfg):
        self.cfg = cfg

    def prepare(self, job):
        spec = job.spec
        if job.task == "export":
            raise SystemExit(f"{spec['title']}: converting torchvision models (ONNX / TensorRT) is not set up in AllYolo.")
        weights = job.weights
        classify = spec.get("task") == "classify"
        if weights is None:
            weights = "imagenet" if classify else "coco"    # the official weights (Fast R-CNN: the ImageNet VGG16 backbone)
        elif weights and weights not in ("coco", "imagenet"):
            p = Path(str(weights)).expanduser()
            weights = str(p.resolve()) if p.exists() else str(weights)
        if job.task in ("val", "predict") and weights == "coco" and spec.get("arch", "").startswith("fast_rcnn"):
            raise SystemExit("Fast R-CNN has no ready-made weights: train it first (allyolo train fast-rcnn-vgg16 --data ...), "
                             "then use the trained weights.")
        p = job.params
        kw = {k: p[k] for k in _PARAM_KEYS.get(job.task, ()) if p.get(k) is not None}
        kw.update(job.overrides)
        spec_job = {
            "task": job.task, "backend": "torchvision", "family": spec["family"], "run_dir": str(job.run.path) if job.run else "<run>",
            "weights": weights, "arch": spec.get("arch"), "data": str(job.data) if job.data else None, "split": job.split,
            "kwargs": kw, "label": spec.get("name"), "pythonpath": job.env.get("pythonpath") or [],
            "torch_home": str(torch_home(self.cfg)), "cache_dir": str(proposals_cache(self.cfg)),
        }
        if job.task == "predict":               # what repo_predict_runner reads
            spec_job.update(source=job.source, imgsz=p.get("imgsz"), device=p.get("device"), conf=p.get("conf"), iou=p.get("iou"),
                            overlay=p.get("overlay"))
        cmd = [job.env["python"], str(RUNNER), "<job.json>"]
        return spec_job, cmd, torch_home(self.cfg)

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
        job.run.update(status="running", started=now(), weights_used=spec_job["weights"], backend={"name": self.name, "env": job.env, "command": cmd})
        show_command(cmd, cwd)
        import os
        extra = {"PYTHONPATH": os.pathsep.join(job.env["pythonpath"])} if job.env.get("pythonpath") else None
        rc, _ = run_process(cmd, cwd=cwd, log_file=job.run.path / "logs" / "backend.log", env_extra=extra)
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
            out.update(preds=res.get("preds"), n=res.get("n"), speed=res.get("speed"))
        out["save_dir"] = res.get("save_dir")
        return out
