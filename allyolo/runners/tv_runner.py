#!/usr/bin/env python3
"""
Runner for the torchvision detectors (Faster R-CNN, Mask R-CNN, Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite, Fast R-CNN).
Executed by AllYolo with the backend environment's interpreter: python tv_runner.py job.json

train / val work on YOLO-format datasets (data.yaml, labels/*.txt; polygons for masks, kpt_shape for keypoints) and
write what Ultralytics writes, under the same names: backend/results.csv (train/box_loss ... metrics/mAP50-95(B)),
backend/weights/best.pt and last.pt, and the console lines (Epoch GPU_mem box_loss ... / Class Images Instances Box(P R
mAP50 mAP50-95)) the Train page reads. predict uses the same drawing and files as the other families.
Output: <run_dir>/result.json.
"""
import csv
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tvdet.py, engines.py, overlay.py

import tvdet as TV  # noqa: E402


def versions():
    v = {"python": sys.version.split()[0]}
    try:
        import torch
        import torchvision
        v.update(torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda)
        if torch.cuda.is_available():
            v["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa
        pass
    return v


def model_info(model):
    return {"params": int(sum(p.numel() for p in model.parameters())), "layers": int(sum(1 for _ in model.modules()))}


def start_of(job):
    """Where training starts: official COCO weights, a checkpoint of an earlier AllYolo training, or nothing."""
    w = job.get("weights")
    if w == "":
        return "scratch", None
    if w and w not in ("coco", "official", "imagenet") and Path(str(w)).is_file():
        return "file", str(w)
    return "coco", None


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(model, loader, labelmap, task, nkpt, device, amp, conf=0.001, iou=0.7, max_det=300):
    import torch
    model.eval()
    TV.set_thresholds(model, conf=conf, iou=iou, max_det=max_det)
    ev = TV.Evaluator(task, nkpt)
    t_inf, n = 0.0, 0
    needs = getattr(model, "needs_proposals", False)
    with torch.no_grad():
        for imgs, tgts, props, _ in loader:
            imgs = [i.to(device, non_blocking=True) for i in imgs]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, enabled=amp):
                outs = model(imgs, proposals=list(props)) if needs else model(imgs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inf += time.perf_counter() - t0
            n += len(imgs)
            for o, t in zip(outs, tgts):
                ev.add(TV.to_numpy(o, labelmap, 0.0, None, task), t)
    model.train()
    return ev, (t_inf * 1000 / max(1, n))


def val_header(kinds):
    g = {"B": "Box", "M": "Mask", "P": "Pose"}
    s = f"{'Class':>22}{'Images':>11}{'Instances':>11}"
    for k in kinds:
        s += f"{g[k] + '(P':>11}{'R':>11}{'mAP50':>11}{'mAP50-95)':>11}"
    return s


def val_rows(summ, kinds, names, per_class=False):
    rows = [f"{'all':>22}{summ['images']:>11}{summ['instances']:>11}" +
            "".join(f"{summ[k]['mp']:>11.3g}{summ[k]['mr']:>11.3g}{summ[k]['map50']:>11.3g}{summ[k]['map']:>11.3g}" for k in kinds)]
    if per_class:
        b = summ["B"]
        for j, c in enumerate(b["classes"]):
            line = f"{str(names.get(int(c), c)):>22}{summ['images']:>11}{int(b['counts'][j]):>11}"
            for k in kinds:
                m = summ[k]
                line += f"{m['p'][j]:>11.3g}{m['r'][j]:>11.3g}{m['ap50'][j]:>11.3g}{m['ap'][j]:>11.3g}"
            rows.append(line)
    return rows


def metrics_dict(summ, names, ms_per_img):
    b = summ["B"]
    out = {"precision": b["mp"], "recall": b["mr"], "mAP50": b["map50"], "mAP50_95": b["map"], "per_class": {},
           "speed_ms": {"inference": round(ms_per_img, 3)}}
    for j, c in enumerate(b["classes"]):
        out["per_class"][names.get(int(c), str(c))] = {"precision": float(b["p"][j]), "recall": float(b["r"][j]), "mAP50": float(b["ap50"][j]),
                                                       "mAP50_95": float(b["ap"][j]), "instances": int(b["counts"][j])}
    for k, key in (("M", "mask"), ("P", "pose")):
        if k in summ:
            m = summ[k]
            out[key] = {"precision": m["mp"], "recall": m["mr"], "mAP50": m["map50"], "mAP50_95": m["map"]}
    return out


def csv_metrics(summ):
    out = {}
    for k in ("B", "M", "P"):
        if k in summ:
            m = summ[k]
            out.update({f"metrics/precision({k})": m["mp"], f"metrics/recall({k})": m["mr"], f"metrics/mAP50({k})": m["map50"],
                        f"metrics/mAP50-95({k})": m["map"]})
    return out


# ------------------------------------------------------------------------------------------------ data
def loaders(job, data, task, kw, train=True, split="val"):
    import torch
    needs = job.get("arch", "").startswith("fast_rcnn")
    kpt = data.get("kpt_shape")
    workers = int(kw.get("workers") if kw.get("workers") is not None else 8)
    batch = kw.get("batch")
    batch = int(batch) if batch not in (None, "") and int(batch) > 0 else (2 if needs else 8)
    if train and batch < 2 and "ssdlite" in job.get("arch", ""):
        batch = 2                                   # SSDlite trains its batch norm layers, which need 2 pictures or more
    mk = lambda files, tr: TV.YoloDataset(files, task, data["nc"], kpt, data.get("flip_idx"), train=tr, proposals=needs,  # noqa: E731
                                          cache_dir=job.get("cache_dir"))
    common = dict(num_workers=workers, collate_fn=TV.collate, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    tl = torch.utils.data.DataLoader(mk(data["train"], True), batch_size=batch, shuffle=True, drop_last=len(data["train"]) > batch, **common) if train else None
    vfiles = data.get(split) or []
    vl = torch.utils.data.DataLoader(mk(vfiles, False), batch_size=max(1, batch // 2) if needs else batch, shuffle=False, **common) if vfiles else None
    return tl, vl, batch


# ------------------------------------------------------------------------------------------------ train
def train(job, res):
    import torch
    kw = dict(job.get("kwargs") or {})
    arch = job["arch"]
    task = TV.task_of(arch)
    data = TV.read_data_yaml(job["data"])
    names = dict(enumerate(data["names"]))
    res["names"] = names
    if not data["train"]:
        raise ValueError(f"no training pictures found for {job['data']}")
    if not data.get("val"):
        raise ValueError("the dataset has no validation pictures (val: in data.yaml)")
    kpt = data.get("kpt_shape")
    if task == "pose" and not kpt:
        raise ValueError("keypoint models need a keypoint dataset (kpt_shape in data.yaml)")
    nkpt = int(kpt[0]) if kpt else 0
    seed = int(kw.get("seed") or 0)
    random.seed(seed)
    torch.manual_seed(seed)
    dev = TV.device_of(kw.get("device"))
    amp = dev.type == "cuda"
    imgsz = int(kw.get("imgsz") or 640)
    epochs = max(1, int(kw.get("epochs") or 100))
    shown = TV.FIXED_SIZE.get(arch, imgsz)          # SSD300 / SSDlite320 / the 320 Faster R-CNN keep their own size
    patience = int(kw.get("patience") or 100)
    start, wfile = start_of(job)
    d = None
    if wfile:
        d = torch.load(wfile, map_location="cpu", weights_only=False)
        if not (isinstance(d, dict) and d.get("allyolo") == "torchvision"):
            raise ValueError(f"{Path(wfile).name} is not a torchvision model trained by AllYolo")
        if d.get("arch") and d["arch"] != arch:
            raise ValueError(f"{Path(wfile).name} is a {d['arch']} model, not {arch}")
        start = d.get("start") or "coco"          # rebuild it the way it was trained, then take its weights
    model, _, lab = TV.build(arch, nc=data["nc"], nkpt=nkpt, start=start, imgsz=imgsz)
    if d is not None:
        sd, own = d["state_dict"], model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(f"Transferred {len(keep)}/{len(own)} items from {wfile}", flush=True)
    model.to(dev)
    res["model_info"] = model_info(model)
    save_dir = Path(job["run_dir"]) / "backend"
    wdir = save_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    res["save_dir"] = str(save_dir)
    tl, vl, batch = loaders(job, data, task, kw)
    base_lr, wd = TV.recipe(arch)
    lr0 = float(kw.get("lr0") or base_lr * batch / 16)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr0, momentum=0.9, weight_decay=wd)
    nb = len(tl)
    warm = min(1000, max(50, nb))                          # iterations of linear warm-up
    total = epochs * nb

    def lr_at(it):
        if it < warm:
            return lr0 * (0.001 + 0.999 * it / warm)
        q = (it - warm) / max(1, total - warm)
        return lr0 * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * q)))

    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=amp)
    print(f"{arch}: {res['model_info']['params']:,} parameters, {data['nc']} classes, {len(data['train'])} training and "
          f"{len(data['val'])} validation pictures, batch {batch}, image size {shown}{' (fixed)' if arch in TV.FIXED_SIZE else ''}, "
          f"lr {lr0:.4g}, {'AMP on ' + torch.cuda.get_device_name(dev) if amp else 'CPU'}", flush=True)
    if job["arch"].startswith("fast_rcnn"):
        print("Region proposals: Selective Search (fast), up to 2000 per picture, computed once and kept in "
              f"{job.get('cache_dir') or 'memory'}. The first epoch computes them, so it is slower.", flush=True)
    meta = {"arch": arch, "nc": data["nc"], "names": data["names"], "task": task, "kpt_shape": kpt, "flip_idx": data.get("flip_idx"),
            "imgsz": imgsz, "date": TV.now(), "data": str(job["data"]), "start": start}
    csv_path = save_dir / "results.csv"
    best_fit, best_epoch, best_summ, best_ms = -1.0, 0, None, 0.0
    loss_keys = []
    t_start = time.time()
    it = 0
    model.train()
    needs = getattr(model, "needs_proposals", False)
    for epoch in range(1, epochs + 1):
        sums, count, t_ep = {}, 0, time.time()
        head_done = False
        step = max(1, nb // 10)
        for i, (imgs, tgts, props, _) in enumerate(tl):
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            imgs = [x.to(dev, non_blocking=True) for x in imgs]
            tgts = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in tgts]
            with torch.autocast(device_type=dev.type, enabled=amp):
                ld = model(imgs, tgts, proposals=list(props)) if needs else model(imgs, tgts)
            loss = sum(ld.values())
            if not torch.isfinite(loss):
                print(f"WARNING: loss is {float(loss)} at epoch {epoch}, batch {i + 1}: batch skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                it += 1
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            it += 1
            for k, v in ld.items():
                n = TV.LOSS_NAMES.get(k, k)
                sums[n] = sums.get(n, 0.0) + float(v)
            count += 1
            if not loss_keys:
                loss_keys = [k for k in TV.LOSS_ORDER if k in sums] + [k for k in sums if k not in TV.LOSS_ORDER]
            if not head_done:
                print(f"\n{'Epoch':>11}{'GPU_mem':>11}" + "".join(f"{k:>11}" for k in loss_keys) + f"{'Instances':>11}{'Size':>11}", flush=True)
                head_done = True
            if (i + 1) % step == 0 or i + 1 == nb:
                el = time.time() - t_ep
                rate = (i + 1) / max(el, 1e-6)
                mem = f"{torch.cuda.memory_reserved(dev) / 1e9:.3g}G" if amp else "0G"
                inst = sum(len(t["boxes"]) for t in tgts)
                pct = int(100 * (i + 1) / nb)
                bar = "━" * (pct // 10) + "─" * (10 - pct // 10)
                rs = f"{rate:.2f}it/s" if rate >= 1 else f"{1 / rate:.2f}s/it"
                print(f"{f'{epoch}/{epochs}':>11}{mem:>11}" + "".join(f"{sums.get(k, 0) / count:>11.4g}" for k in loss_keys) +
                      f"{inst:>11}{shown:>11}: {pct:3d}% {bar} {i + 1}/{nb} [{TV.fmt_secs(el)}<{TV.fmt_secs((nb - i - 1) / max(rate, 1e-6))}, {rs}]", flush=True)
        # validation, every epoch, as Ultralytics does
        ev, ms = evaluate(model, vl, lab, task, nkpt, dev, amp, iou=float(kw.get("iou") or 0.7),
                          conf=0.001 if task != "segment" else 0.01, max_det=300 if task != "segment" else 100)
        summ = ev.summary(names)
        kinds = ev.kinds
        print(val_header(kinds), flush=True)
        for r in val_rows(summ, kinds, names):
            print(r, flush=True)
        fit = TV.fitness(summ)
        row = {"epoch": epoch, "time": round(time.time() - t_start, 1)}
        row.update({f"train/{k}": round(sums.get(k, 0) / max(1, count), 5) for k in loss_keys})
        row.update({k: round(v, 5) for k, v in csv_metrics(summ).items()})
        row["lr/pg0"] = round(opt.param_groups[0]["lr"], 7)
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        TV.save_ckpt(wdir / "last.pt", model, dict(meta, epoch=epoch, fitness=fit))
        if fit > best_fit:
            best_fit, best_epoch, best_summ, best_ms = fit, epoch, summ, ms
            TV.save_ckpt(wdir / "best.pt", model, dict(meta, epoch=epoch, fitness=fit))
        if epoch - best_epoch >= patience:
            print(f"Stopping training early: no improvement in the last {patience} epochs. Best results at epoch {best_epoch}.", flush=True)
            break
    print(f"\n{epoch} epochs completed in {(time.time() - t_start) / 3600:.3f} hours.", flush=True)
    print(f"Validating {wdir / 'best.pt'} (epoch {best_epoch})...", flush=True)
    print(val_header(TV.Evaluator(task, nkpt).kinds), flush=True)
    for r in val_rows(best_summ, TV.Evaluator(task, nkpt).kinds, names, per_class=True):
        print(r, flush=True)
    print(f"Speed: {best_ms:.1f}ms inference per image", flush=True)
    print(f"Results saved to {save_dir}", flush=True)
    res["metrics"] = metrics_dict(best_summ, names, best_ms)
    res["metrics"].update(best_epoch=best_epoch, epochs_run=epoch)
    res["best"] = str(wdir / "best.pt")
    res["last"] = str(wdir / "last.pt")
    plot_results(csv_path)


def plot_results(csv_path):
    """results.png: the losses and the metrics per epoch, as Ultralytics draws them."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = list(csv.DictReader(open(csv_path)))
        if not rows:
            return
        keys = [k for k in rows[0] if k not in ("epoch", "time", "lr/pg0")]
        n = len(keys)
        cols = min(5, n)
        r = math.ceil(n / cols)
        fig, ax = plt.subplots(r, cols, figsize=(3.2 * cols, 2.8 * r), tight_layout=True)
        ax = ax.ravel() if hasattr(ax, "ravel") else [ax]
        x = [float(row["epoch"]) for row in rows]
        for a, k in zip(ax, keys):
            y = [float(row[k]) if row[k] not in ("", None) else float("nan") for row in rows]
            a.plot(x, y, marker=".", linewidth=2, markersize=6)
            a.set_title(k, fontsize=10)
        for a in list(ax)[n:]:
            a.axis("off")
        fig.savefig(Path(csv_path).with_name("results.png"), dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa
        print(f"(results.png not drawn: {e})", flush=True)


# ------------------------------------------------------------------------------------------------ val
def val(job, res):
    import torch
    kw = dict(job.get("kwargs") or {})
    data = TV.read_data_yaml(job["data"])
    split = job.get("split") or "val"
    if not data.get(split):
        raise ValueError(f"the dataset has no '{split}' pictures")
    dev = TV.device_of(kw.get("device"))
    amp = dev.type == "cuda"
    imgsz = int(kw.get("imgsz") or 640)
    model, names_m, lab, meta = TV.load_for_inference(job.get("weights"), job["arch"], imgsz=imgsz)
    task = meta["task"]
    kpt = meta.get("kpt_shape") or data.get("kpt_shape")
    nkpt = int(kpt[0]) if kpt else 0
    model.to(dev)
    res["model_info"] = model_info(model)
    names = dict(enumerate(data["names"]))
    if not str(job.get("weights") or "").endswith(".pt"):
        print("Official COCO weights: class ids are the 80 COCO classes in the YOLO order.", flush=True)
        names = names_m if len(names_m) != len(names) else names
    res["names"] = names
    _, vl, _ = loaders(job, dict(data, val=data[split]), task, kw, train=False)
    ev, ms = evaluate(model, vl, lab, task, nkpt, dev, amp, conf=float(kw.get("conf") or 0.001), iou=float(kw.get("iou") or 0.7))
    summ = ev.summary(names)
    print(val_header(ev.kinds), flush=True)
    for r in val_rows(summ, ev.kinds, names, per_class=True):
        print(r, flush=True)
    print(f"Speed: {ms:.1f}ms inference per image", flush=True)
    res["metrics"] = metrics_dict(summ, names, ms)
    save_dir = Path(job["run_dir"]) / "backend"
    save_dir.mkdir(parents=True, exist_ok=True)
    res["save_dir"] = str(save_dir)


# ------------------------------------------------------------------------------------------------ classification
def cls_loader(samples, prep, train, batch, workers):
    import torch
    return torch.utils.data.DataLoader(TV.ClsDataset(samples, prep, train=train), batch_size=batch, shuffle=train,
                                       drop_last=train and len(samples) > batch, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def cls_evaluate(model, loader, nc, device, amp, ce):
    """-> (top1, top5, loss, per-class [correct, total], confusion matrix, ms per picture)."""
    import torch
    model.eval()
    n = c1 = c5 = 0
    loss = 0.0
    conf_m = np.zeros((nc, nc), np.int64)
    t = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, enabled=amp):
                out = TV.logits_of(model(x)).float()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t += time.perf_counter() - t0
            loss += float(ce(out, y)) * len(y)
            top = out.topk(min(5, nc), 1).indices
            c1 += int((top[:, 0] == y).sum())
            c5 += int((top == y[:, None]).any(1).sum())
            n += len(y)
            for a, b in zip(y.tolist(), top[:, 0].tolist()):
                conf_m[a, b] += 1
    model.train()
    return c1 / max(1, n), c5 / max(1, n), loss / max(1, n), conf_m, t * 1000 / max(1, n)


def cls_metrics(top1, top5, conf_m, names, ms):
    per = {}
    for i, nm in enumerate(names):
        tot = int(conf_m[i].sum())
        if tot:
            per[nm] = {"top1": round(float(conf_m[i, i] / tot), 5), "instances": tot}
    return {"top1": top1, "top5": top5, "per_class": per, "speed_ms": {"inference": round(ms, 3)}}


def plot_confusion(conf_m, names, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        nc = len(names)
        m = conf_m / np.maximum(conf_m.sum(1, keepdims=True), 1)
        s = min(16, 4 + nc * 0.35)
        fig, ax = plt.subplots(figsize=(s, s * 0.85), tight_layout=True)
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        if nc <= 40:
            ax.set_xticks(range(nc), names, rotation=90, fontsize=8)
            ax.set_yticks(range(nc), names, fontsize=8)
            if nc <= 15:
                for i in range(nc):
                    for j in range(nc):
                        if m[i, j] >= 0.005:
                            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if m[i, j] > 0.5 else "black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix (normalised per true class)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa
        print(f"(confusion matrix not drawn: {e})", flush=True)


def train_classify(job, res):
    import torch
    kw = dict(job.get("kwargs") or {})
    arch = job["arch"]
    ds = TV.cls_dataset_dirs(job["data"])
    names = ds["names"]
    nc = len(names)
    if nc < 2:
        raise ValueError(f"{ds['train']} needs a folder per class (2 or more)")
    if not ds["val"]:
        raise ValueError(f"{ds['root']} has no val/ (or valid/, test/) folder for validation")
    res["names"] = dict(enumerate(names))
    seed = int(kw.get("seed") or 0)
    random.seed(seed)
    torch.manual_seed(seed)
    dev = TV.device_of(kw.get("device"))
    amp = dev.type == "cuda"
    imgsz = int(kw.get("imgsz") or 224)
    fixed = TV.fixed_cls_size(arch)
    if fixed and imgsz != fixed:
        print(f"{arch} works at {fixed} px only (its position embeddings are made for that size): image size {imgsz} -> {fixed}", flush=True)
        imgsz = fixed
    if arch == "inception_v3" and imgsz < 299:
        print(f"Inception v3 needs 299 px or more (its auxiliary classifier): image size {imgsz} -> 299", flush=True)
        imgsz = 299
    epochs = max(1, int(kw.get("epochs") or 100))
    patience = int(kw.get("patience") or 100)
    start, wfile = start_of(job)
    d = None
    if wfile:
        d = torch.load(wfile, map_location="cpu", weights_only=False)
        if not (isinstance(d, dict) and d.get("allyolo") == "torchvision"):
            raise ValueError(f"{Path(wfile).name} is not a torchvision model trained by AllYolo")
    model, _, _ = TV.build_classifier(arch, nc=nc, start="scratch" if start in ("scratch", "file") else "imagenet")
    if d is not None:
        sd, own = d["state_dict"], model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep, strict=False)
        print(f"Transferred {len(keep)}/{len(own)} items from {wfile}", flush=True)
    model.to(dev)
    prep = TV.prep_for(imgsz)
    res["model_info"] = model_info(model)
    save_dir = Path(job["run_dir"]) / "backend"
    wdir = save_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    res["save_dir"] = str(save_dir)
    tr_s, va_s = TV.cls_samples(ds["train"], names), TV.cls_samples(ds["val"], names)
    if not tr_s or not va_s:
        raise ValueError(f"no pictures found ({len(tr_s)} training, {len(va_s)} validation)")
    workers = int(kw.get("workers") if kw.get("workers") is not None else 8)
    batch = kw.get("batch")
    batch = int(batch) if batch not in (None, "") and int(batch) > 0 else 32
    batch = max(2, min(batch, len(tr_s)))
    tl, vl = cls_loader(tr_s, prep, True, batch, workers), cls_loader(va_s, prep, False, batch, workers)
    kind, base_lr, wd = TV.cls_recipe(arch)
    lr0 = float(kw.get("lr0") or base_lr * batch / 64)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW(params, lr=lr0, weight_decay=wd) if kind == "adamw"
           else torch.optim.SGD(params, lr=lr0, momentum=0.9, nesterov=True, weight_decay=wd))
    nb = len(tl)
    warm = min(500, max(1, nb))
    total = epochs * nb

    def lr_at(it):
        if it < warm:
            return lr0 * (0.01 + 0.99 * it / warm)
        q = (it - warm) / max(1, total - warm)
        return lr0 * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * q)))

    ce = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    ce_val = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"{arch}: {res['model_info']['params']:,} parameters, {nc} classes, {len(tr_s)} training and {len(va_s)} validation "
          f"pictures ({Path(ds['val']).name}/), batch {batch}, image size {imgsz}, {kind.upper()} lr {lr0:.4g}, "
          f"{'AMP on ' + torch.cuda.get_device_name(dev) if amp else 'CPU'}", flush=True)
    meta = {"arch": arch, "nc": nc, "names": names, "task": "classify", "imgsz": imgsz, "prep": prep, "date": TV.now(),
            "data": str(job["data"]), "start": start}
    csv_path = save_dir / "results.csv"
    best_fit, best_epoch, best = -1.0, 0, None
    t_start = time.time()
    it = 0
    model.train()
    for epoch in range(1, epochs + 1):
        tot, count, t_ep = 0.0, 0, time.time()
        step = max(1, nb // 10)
        print(f"\n{'Epoch':>11}{'GPU_mem':>11}{'loss':>11}{'Instances':>11}{'Size':>11}", flush=True)
        for i, (x, y) in enumerate(tl):
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=amp):
                loss = TV.cls_loss(model(x), y, ce)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            it += 1
            tot += float(loss)
            count += 1
            if (i + 1) % step == 0 or i + 1 == nb:
                el = time.time() - t_ep
                rate = (i + 1) / max(el, 1e-6)
                mem = f"{torch.cuda.memory_reserved(dev) / 1e9:.3g}G" if amp else "0G"
                pct = int(100 * (i + 1) / nb)
                bar = "━" * (pct // 10) + "─" * (10 - pct // 10)
                rs = f"{rate:.2f}it/s" if rate >= 1 else f"{1 / rate:.2f}s/it"
                print(f"{f'{epoch}/{epochs}':>11}{mem:>11}{tot / count:>11.4g}{len(y):>11}{imgsz:>11}: {pct:3d}% {bar} {i + 1}/{nb} "
                      f"[{TV.fmt_secs(el)}<{TV.fmt_secs((nb - i - 1) / max(rate, 1e-6))}, {rs}]", flush=True)
        top1, top5, vloss, cm, ms = cls_evaluate(model, vl, nc, dev, amp, ce_val)
        print(f"{'classes':>22}{'top1_acc':>11}{'top5_acc':>11}", flush=True)
        print(f"{'all':>22}{top1:>11.3g}{top5:>11.3g}", flush=True)
        fit = (top1 + top5) / 2                  # Ultralytics' fitness for classifiers
        row = {"epoch": epoch, "time": round(time.time() - t_start, 1), "train/loss": round(tot / max(1, count), 5),
               "metrics/accuracy_top1": round(top1, 5), "metrics/accuracy_top5": round(top5, 5), "val/loss": round(vloss, 5),
               "lr/pg0": round(opt.param_groups[0]["lr"], 7)}
        new = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        TV.save_ckpt(wdir / "last.pt", model, dict(meta, epoch=epoch, fitness=fit))
        if fit > best_fit:
            best_fit, best_epoch, best = fit, epoch, (top1, top5, cm, ms)
            TV.save_ckpt(wdir / "best.pt", model, dict(meta, epoch=epoch, fitness=fit))
        if epoch - best_epoch >= patience:
            print(f"Stopping training early: no improvement in the last {patience} epochs. Best results at epoch {best_epoch}.", flush=True)
            break
    top1, top5, cm, ms = best
    print(f"\n{epoch} epochs completed in {(time.time() - t_start) / 3600:.3f} hours.", flush=True)
    print(f"Best: epoch {best_epoch}, top-1 {top1:.4f}, top-5 {top5:.4f}. Speed: {ms:.2f}ms inference per image", flush=True)
    print(f"Results saved to {save_dir}", flush=True)
    res["metrics"] = cls_metrics(top1, top5, cm, names, ms)
    res["metrics"].update(best_epoch=best_epoch, epochs_run=epoch)
    res["best"], res["last"] = str(wdir / "best.pt"), str(wdir / "last.pt")
    plot_results(csv_path)
    plot_confusion(cm, names, save_dir / "confusion_matrix.png")


def val_classify(job, res):
    import torch
    kw = dict(job.get("kwargs") or {})
    ds = TV.cls_dataset_dirs(job["data"])
    split = job.get("split") or "val"
    folder = ds.get(split) or (ds["val"] if split == "val" else None)
    if not folder:
        raise ValueError(f"the dataset has no '{split}' folder")
    dev = TV.device_of(kw.get("device"))
    amp = dev.type == "cuda"
    model, mnames, prep, _ = TV.load_classifier(job.get("weights"), job["arch"])
    names = [mnames[i] for i in range(len(mnames))]
    if names != ds["names"] and str(job.get("weights") or "").endswith(".pt") and TV.wnid_samples(folder, len(names)) is None:
        print("WARNING: the class folders of the dataset differ from the classes of the model; pictures are matched by folder name", flush=True)
    model.to(dev)
    res["model_info"] = model_info(model)
    res["names"] = dict(enumerate(names))
    samples = TV.wnid_samples(folder, len(names))     # ImageNet (or a subset): folders named by WordNet id
    if samples is not None:
        print(f"ImageNet class folders: {len(samples)} pictures scored on the model's 1000 ImageNet classes", flush=True)
    else:
        samples = TV.cls_samples(folder, names)
    if not samples:
        raise ValueError(f"no pictures of the model's classes in {folder}")
    workers = int(kw.get("workers") if kw.get("workers") is not None else 8)
    vl = cls_loader(samples, prep, False, int(kw.get("batch") or 32) if int(kw.get("batch") or 32) > 0 else 32, workers)
    top1, top5, vloss, cm, ms = cls_evaluate(model, vl, len(names), dev, amp, torch.nn.CrossEntropyLoss())
    print(f"{'classes':>22}{'top1_acc':>11}{'top5_acc':>11}", flush=True)
    print(f"{'all':>22}{top1:>11.3g}{top5:>11.3g}", flush=True)
    print(f"Speed: {ms:.2f}ms inference per image ({len(samples)} pictures of {Path(folder).name}/)", flush=True)
    res["metrics"] = cls_metrics(top1, top5, cm, names, ms)
    save_dir = Path(job["run_dir"]) / "backend"
    save_dir.mkdir(parents=True, exist_ok=True)
    res["save_dir"] = str(save_dir)
    if len(names) <= 200:
        plot_confusion(cm, names, save_dir / "confusion_matrix.png")


def main(job_file):
    job = json.loads(Path(job_file).read_text())
    for p in reversed(job.get("pythonpath") or []):
        sys.path.insert(0, p)
    TV.set_torch_home(job.get("torch_home"))
    run_dir = Path(job["run_dir"])
    if job["task"] == "predict":                      # same loop, drawing and files as the original repositories
        import repo_predict_runner as RP
        RP.main(job_file)
        return
    res = {"status": "ok", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    try:
        res["versions"] = versions()
        cls = TV.is_classifier(job.get("arch"))
        if job["task"] == "train":
            (train_classify if cls else train)(job, res)
        elif job["task"] == "val":
            (val_classify if cls else val)(job, res)
        elif job["task"] == "info":
            m, names, _, _ = (TV.load_classifier if cls else TV.load_for_inference)(job.get("weights"), job["arch"])
            res["names"], res["model_info"] = names, model_info(m)
        else:
            raise ValueError(f"{job['task']} is not available for the torchvision models")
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
