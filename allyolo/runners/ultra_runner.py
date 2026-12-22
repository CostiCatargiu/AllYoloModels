#!/usr/bin/env python3
"""
Ultralytics job runner. Executed by AllYolo with the *backend environment's* interpreter, so it must not
import anything from allyolo. Input: a job.json. Output: <run_dir>/result.json (+ preds.jsonl for predict).
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # overlay.py lives next to this file


def versions():
    v = {}
    try:
        import ultralytics
        v["ultralytics"] = ultralytics.__version__
        v["ultralytics_path"] = str(Path(ultralytics.__file__).parent)
    except Exception as e:  # noqa
        v["ultralytics"] = f"import failed: {e}"
    try:
        import torch
        v["torch"] = torch.__version__
        v["cuda"] = torch.version.cuda
        v["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            v["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa
        pass
    return v


def device_label(device):
    """'0' -> 'NVIDIA GeForce RTX 4090', 'cpu' -> 'CPU'."""
    try:
        import torch
        d = str(device if device not in (None, "") else "0").lower()
        if d != "cpu" and torch.cuda.is_available():
            return torch.cuda.get_device_name(int(d.split(",")[0]) if d.split(",")[0].isdigit() else 0)
    except Exception:  # noqa
        pass
    return "CPU"


def model_info(model, imgsz=640):
    """Parameters and GFLOPs at 640 (the size papers report), independent of the Ultralytics version."""
    try:
        r = model.info(verbose=False)
        if r:
            n_l, n_p, n_g, flops = r
            return {"layers": int(n_l), "params": int(n_p), "gflops": round(float(flops), 2)}
    except Exception:  # noqa
        pass
    try:
        net = model.model
        out = {"params": int(sum(p.numel() for p in net.parameters()))}
        try:
            from ultralytics.utils.torch_utils import get_flops
            out["gflops"] = round(float(get_flops(net, imgsz)), 2)
        except Exception:  # noqa
            pass
        return out
    except Exception:  # noqa
        return {}


def imagenet_subset(job, model):
    """A classification folder named by ImageNet ids with fewer than 1000 classes (Imagenette, Imagewoof ...) for a model
    with the 1000 ImageNet classes: Ultralytics' validator would number the folders 0..N-1, so it is scored here."""
    try:
        import tvdet as TV
        folder = _split_folder(job)
        return folder is not None and len(model.names) == 1000 and TV.wnid_samples(folder, 1000) is not None and \
            sum(1 for d in folder.iterdir() if d.is_dir()) < 1000
    except Exception:  # noqa
        return False


def _split_folder(job):
    root = Path(str(job["data"])).expanduser()
    split = job.get("split") or "val"
    for k in ([split] + (["valid", "validation", "test"] if split == "val" else [])):
        if (root / k).is_dir():
            return root / k
    return None


def val_imagenet_subset(job, model, kw, run_dir):
    import time as _t
    import numpy as np
    import tvdet as TV
    folder = _split_folder(job)
    samples = TV.wnid_samples(folder, 1000)
    print(f"ImageNet class folders: {len(samples)} pictures of {folder.name}/ scored on the model's 1000 ImageNet classes", flush=True)
    c1 = c5 = 0
    t_inf = 0.0
    names = {int(k): v for k, v in model.names.items()} if isinstance(model.names, dict) else dict(enumerate(model.names))
    per = {}
    B = 32
    for i in range(0, len(samples), B):
        chunk = samples[i:i + B]
        rs = model.predict([p for p, _ in chunk], imgsz=kw.get("imgsz") or 224, device=kw.get("device"), verbose=False, half=kw.get("half", False))
        for r, (_, y) in zip(rs, chunk):
            top = np.argsort(-r.probs.data.float().cpu().numpy())[:5]
            c1 += int(top[0] == y)
            c5 += int(y in top)
            p = per.setdefault(names.get(y, str(y)), [0, 0])
            p[0] += int(top[0] == y)
            p[1] += 1
            t_inf += float((getattr(r, "speed", None) or {}).get("inference", 0.0))
        if (i // B) % 20 == 0:
            print(f"{i + len(chunk)}/{len(samples)} pictures, top-1 so far {c1 / (i + len(chunk)):.4f}", flush=True)
    n = max(1, len(samples))
    print(f"{'classes':>22}{'top1_acc':>11}{'top5_acc':>11}", flush=True)
    print(f"{'all':>22}{c1 / n:>11.3g}{c5 / n:>11.3g}", flush=True)
    save = run_dir / "backend"
    save.mkdir(parents=True, exist_ok=True)
    return ({"top1": c1 / n, "top5": c5 / n, "speed_ms": {"inference": round(t_inf / n, 3)},
             "per_class": {k: {"top1": v[0] / v[1], "instances": v[1]} for k, v in per.items()}}, str(save))


def det_metrics(m):
    """DetMetrics -> plain dict (overall + per class + speed)."""
    if m is None:
        return None
    out = {}
    b = getattr(m, "box", None)
    if b is None:
        if hasattr(m, "top1"):                 # ClassifyMetrics
            sp = getattr(m, "speed", None) or {}
            return {"top1": float(m.top1), "top5": float(m.top5), "speed_ms": {k: round(float(v), 3) for k, v in sp.items() if k != "loss"}}
        return None
    out["precision"] = float(b.mp)
    out["recall"] = float(b.mr)
    out["mAP50"] = float(b.map50)
    out["mAP50_95"] = float(b.map)
    out["mAP75"] = float(getattr(b, "map75", float("nan")))
    names = getattr(m, "names", {}) or {}
    nt = getattr(m, "nt_per_class", None)
    per = {}
    try:
        for j, c in enumerate(b.ap_class_index):
            c = int(c)
            row = {"precision": float(b.p[j]), "recall": float(b.r[j]), "mAP50": float(b.ap50[j]), "mAP50_95": float(b.ap[j])}
            if nt is not None:
                try:
                    row["instances"] = int(nt[c])
                except Exception:  # noqa
                    pass
            per[names.get(c, str(c)) if isinstance(names, dict) else names[c]] = row
    except Exception:  # noqa
        pass
    out["per_class"] = per
    sp = getattr(m, "speed", None) or {}
    out["speed_ms"] = {k: round(float(v), 3) for k, v in sp.items() if k != "loss"}
    return out


def main(job_file):
    job = json.loads(Path(job_file).read_text())
    for p in reversed(job.get("pythonpath") or []):
        sys.path.insert(0, p)
    run_dir = Path(job["run_dir"])
    res = {"status": "ok", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    try:
        res["versions"] = versions()
        from ultralytics import YOLO
        cls = YOLO
        if job.get("arch") == "rtdetr":
            from ultralytics import RTDETR
            cls = RTDETR
        elif job.get("arch") == "nas":             # YOLO-NAS: Ultralytics' wrapper around super-gradients
            from ultralytics import NAS
            cls = NAS
        model = cls(job["weights"])
        try:                                   # YOLOv12 weights saved by another version of the authors' attention layer
            import engines as EN
            net = getattr(model, "model", None)
            if job["task"] == "train" and net is not None and EN.area_attention_mismatch(net):
                print(f"[allyolo] WARNING: {EN.area_attention_mismatch(net)} YOLOv12 attention layers in {Path(str(job['weights'])).name} come "
                      "from another version of the authors' code than the one installed in this environment. Training rebuilds the "
                      "network with the installed code, so those layers cannot take the pretrained weights and start untrained "
                      "(see 'Transferred N/M items' below). Point the yolov12 environment to the code these weights were made with "
                      "(github.com/sunsmarterjie/yolov12) to keep them.", flush=True)
            elif net is not None and hasattr(net, "modules"):
                k = EN.match_area_attention(net)
                if k:
                    print(f"[allyolo] YOLOv12 weights from another version of the authors' code: {k} attention layers adapted", flush=True)
        except ImportError:
            pass
        res["names"] = model.names
        kw = dict(job.get("kwargs") or {})
        task = job["task"]

        if task == "train":
            res["model_info"] = model_info(model)
            model.train(data=job["data"], project=str(run_dir), name="backend", exist_ok=True, **kw)
            tr = model.trainer
            save_dir = Path(tr.save_dir)
            res["save_dir"] = str(save_dir)
            res["best"] = str(tr.best) if Path(tr.best).exists() else None
            res["last"] = str(tr.last) if Path(tr.last).exists() else None
            m = getattr(getattr(tr, "validator", None), "metrics", None)
            res["metrics"] = det_metrics(m)
            if res["metrics"] is None and isinstance(getattr(tr, "metrics", None), dict):
                d = tr.metrics
                res["metrics"] = ({"top1": d.get("metrics/accuracy_top1"), "top5": d.get("metrics/accuracy_top5")} if "metrics/accuracy_top1" in d else
                                  {"precision": d.get("metrics/precision(B)"), "recall": d.get("metrics/recall(B)"),
                                   "mAP50": d.get("metrics/mAP50(B)"), "mAP50_95": d.get("metrics/mAP50-95(B)")})
            if res.get("best"):
                res["model_info"] = model_info(cls(res["best"])) or res["model_info"]

        elif task == "val" and getattr(model, "task", None) == "classify" and imagenet_subset(job, model):
            res["model_info"] = model_info(model)
            res["metrics"], res["save_dir"] = val_imagenet_subset(job, model, kw, run_dir)

        elif task == "val":
            res["model_info"] = model_info(model)
            m = model.val(data=job["data"], split=job.get("split", "val"), project=str(run_dir), name="backend",
                          exist_ok=True, **kw)
            res["metrics"] = det_metrics(m)
            res["save_dir"] = str(getattr(m, "save_dir", run_dir / "backend"))

        elif task == "predict":
            import overlay as OV
            opts = OV.Options(job.get("overlay"))
            names = {int(k): v for k, v in model.names.items()} if isinstance(model.names, dict) else dict(enumerate(model.names))
            kw.pop("save", None)
            kw.pop("show", None)
            ids = OV.resolve_classes(opts.classes, names)
            if ids:
                kw["classes"] = ids
            src = job["source"]
            view = OV.View(opts, names, job.get("label") or Path(str(job["weights"])).stem, device_label(kw.get("device")),
                           src, run_dir / "backend", total=OV.count_frames(src), is_video=OV.is_video_source(src))
            view.task = getattr(model, "task", None)
            view.min_prob = float(kw.get("conf") or 0.0)
            if view.task == "classify":
                kw.pop("classes", None)
            if job.get("is_video") and Path(str(src)).is_file():
                import cv2
                cap = cv2.VideoCapture(str(src))
                view.set_source_fps(cap.get(cv2.CAP_PROP_FPS))
                cap.release()
            out = run_dir / "preds.jsonl"
            n = 0
            import slicing as SL
            sl = SL.config(job.get("slice")) if getattr(model, "task", None) != "classify" else None
            try:
                if sl:                                           # sliced inference: tiles, then the boxes merged back
                    import engines as EN
                    eng = SL.Sliced(EN.UltraEngine({**job, "task": None, "device": kw.get("device")}), sl)
                    print(f"[allyolo] sliced inference: tiles of {sl['size']} px, {sl['overlap']:.0%} overlap, merge {sl['merge']}"
                          f"{' (and the whole picture)' if sl['full'] else ''}", flush=True)
                    with open(out, "w") as f:
                        for img, name, i, _fps in OV.iter_source(src):
                            h, w = img.shape[:2]
                            dets, tm = eng.predict(img, kw.get("conf") or 0.25, kw.get("iou") or 0.7, ids, kw.get("imgsz") or 640)
                            ms = float(sum(tm.values()))
                            rec = {"img": name, "w": w, "h": h, "ms": round(ms, 2),
                                   "preds": [[int(d[0]), round(d[1], 4), *[round(v, 1) for v in d[2:6]]] for d in dets]}
                            if job.get("is_video"):
                                rec["frame"] = i
                            f.write(json.dumps(rec) + "\n")
                            n += 1
                            if not view.frame(img, dets, ms, name):
                                break
                            if n % 100 == 0:
                                print(f"[allyolo] {n} images/frames done", flush=True)
                with open(out, "a" if sl else "w") as f:
                    for i, r in enumerate([] if sl else model.predict(source=src, stream=True, verbose=False, **kw)):
                        h, w = r.orig_shape
                        boxes = r.boxes
                        preds = []
                        if getattr(r, "probs", None) is not None:           # a classifier: the picture's top 5 classes
                            import engines as EN
                            preds = [[c, round(p, 4), 0.0, 0.0, float(w), float(h)] for c, p, *_ in
                                     EN.top_classes(r.probs.data.float().cpu().numpy(), r.orig_shape, kw.get("conf") or 0.0, ids)]
                        elif boxes is not None and len(boxes):
                            xyxy = boxes.xyxy.cpu().tolist()
                            cf = boxes.conf.cpu().tolist()
                            cl = boxes.cls.cpu().tolist()
                            preds = [[int(c), round(s, 4), *[round(v, 1) for v in b]] for c, s, b in zip(cl, cf, xyxy)]
                        ms = float(sum(r.speed.values())) if getattr(r, "speed", None) else 0.0
                        rec = {"img": Path(r.path).name, "w": w, "h": h, "preds": preds, "ms": round(ms, 2)}
                        if job.get("is_video"):
                            rec["frame"] = i
                        f.write(json.dumps(rec) + "\n")
                        n += 1
                        dets = [(p[0], p[1], *p[2:]) for p in preds]
                        if not view.frame(r.orig_img, dets, ms, Path(r.path).name):
                            break
                        if n % 500 == 0:
                            print(f"[allyolo] {n} images/frames done", flush=True)
            finally:
                view.close()
            res["n"] = n
            res["preds"] = str(out)
            res["speed"] = view.summary()
            res["save_dir"] = str(run_dir / "backend")

        elif task == "export":
            f = model.export(**kw)
            res["file"] = str(f)

        elif task == "info":
            res["model_info"] = model_info(model)

        else:
            raise ValueError(f"unknown task {task}")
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
