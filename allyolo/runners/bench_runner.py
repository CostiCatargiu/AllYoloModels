#!/usr/bin/env python3
"""
Speed test: the same video through the same model in several formats (PyTorch, ONNX, TensorRT ...).
Executed with the model's own environment's interpreter, so it must not import anything from allyolo.
Input: a job.json (see allyolo/exporting.py). Prints '@@progress', '@@variant' (one finished row) and '@@result' lines.

For every format: time to load, milliseconds per frame (mean / median / 95th percentile, and the preprocess / inference /
postprocess split the engine reports), frames per second, detections per frame, and how well the detections agree with the
first format in the list (precision, recall and F1 of boxes matched at IoU 0.5 with the same class).
"""
import json
import statistics
import sys
import time
import traceback
from pathlib import Path


def say(kind, **kw):
    print("@@" + kind + " " + json.dumps(kw), flush=True)


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(ref, got, thr=0.5):
    """Greedy one-to-one matching of boxes of the same class by IoU. -> matched pairs"""
    pairs, used = 0, set()
    for r in sorted(ref, key=lambda d: -d[1]):
        best, bj = thr, None
        for j, g in enumerate(got):
            if j in used or g[0] != r[0]:
                continue
            v = iou(r[2:], g[2:])
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
            pairs += 1
    return pairs


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def frames(cv2, source, n):
    cap = cv2.VideoCapture(source)
    got = 0
    while got < n:
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)             # a short video is looped
            ok, img = cap.read()
            if not ok:
                break
        got += 1
        yield img
    cap.release()


def run_variant(EN, cv2, job, v, ref):
    j = dict(job, weights=v["weights"], imgsz=v["imgsz"])
    t0 = time.perf_counter()
    engine = EN.load(j)
    first = next(frames(cv2, job["source"], 1), None)
    if first is not None:
        engine.predict(first, job["conf"], job["iou"], None, v["imgsz"])      # some runtimes build the network on the first call
    load_s = time.perf_counter() - t0
    prov = engine.providers() if hasattr(engine, "providers") else None
    total, pre, inf, post, ndet, dets_all = [], [], [], [], [], []
    warm, n = job["warmup"], job["frames"]
    for k, img in enumerate(frames(cv2, job["source"], warm + n)):
        t = time.perf_counter()
        dets, tm = engine.predict(img, job["conf"], job["iou"], None, v["imgsz"])
        wall = (time.perf_counter() - t) * 1000
        if k >= warm:
            total.append(wall)
            pre.append(tm.get("pre", 0.0)); inf.append(tm.get("inf", 0.0)); post.append(tm.get("post", 0.0))
            ndet.append(len(dets))
            dets_all.append(dets)
        if k % 10 == 0:
            say("progress", frame=min(k, warm + n), frames=warm + n, warmup=k < warm)
    if not total:
        raise RuntimeError("the video has no frames")
    row = {"label": v["label"], "fmt": v["fmt"], "weights": v["weights"], "imgsz": v["imgsz"], "half": v.get("half"), "device_name": getattr(engine, "device_name", ""),
           "load_s": round(load_s, 2), "frames": len(total), "ms_mean": round(statistics.fmean(total), 2), "ms_median": round(statistics.median(total), 2),
           "ms_p95": round(pct(total, 95), 2), "fps": round(1000 / statistics.fmean(total), 1), "pre_ms": round(statistics.fmean(pre), 2),
           "inf_ms": round(statistics.fmean(inf), 2), "post_ms": round(statistics.fmean(post), 2), "dets_per_frame": round(statistics.fmean(ndet), 2)}
    if prov:
        row["providers"] = prov
        # asked for the GPU, got the CPU: the numbers are then not the format's speed at all
        row["fallback"] = v["fmt"] == "onnx" and str(job.get("device")) != "cpu" and not any(x in ("CUDAExecutionProvider", "TensorrtExecutionProvider") for x in prov)
    if ref is not None:
        tp = sum(match(a, b) for a, b in zip(ref, dets_all))
        nr, ng = sum(len(a) for a in ref), sum(len(b) for b in dets_all)
        p = tp / ng if ng else 1.0
        r = tp / nr if nr else 1.0
        row.update(precision=round(p, 4), recall=round(r, 4), f1=round(2 * p * r / (p + r), 4) if p + r else 0.0)
    return row, dets_all


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for p in reversed(job.get("pythonpath") or []):
        sys.path.insert(0, p)
    if job.get("repo"):
        sys.path.insert(0, job["repo"])
    import cv2
    import engines as EN
    rows, ref = [], None
    gpu = ""
    for i, v in enumerate(job["variants"]):
        say("variant_start", index=i, of=len(job["variants"]), label=v["label"])
        try:
            row, dets = run_variant(EN, cv2, job, v, ref)
            if ref is None:
                ref = dets
                row.update(precision=1.0, recall=1.0, f1=1.0, baseline=True)
            rows.append(row)
            gpu = gpu or row.get("device_name", "")
            say("variant", row=row)
        except Exception as e:  # noqa
            traceback.print_exc()
            msg = f"{type(e).__name__}: {e}"
            rows.append({"label": v["label"], "fmt": v["fmt"], "error": msg[:400]})
            say("variant", row=rows[-1])
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa
            pass
    say("result", model=job["model"], source=job["source"], frames=job["frames"], rows=rows, device=gpu)


if __name__ == "__main__":
    main()
