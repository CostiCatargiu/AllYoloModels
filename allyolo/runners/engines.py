"""
One predict interface for every model family, used by the CLI runner (repo_predict_runner.py) and by the web
worker (live_worker.py).  Runs inside the backend's own Python environment, so it must not import allyolo.

    engine = load(job)                                   # job: dict, see the keys used below
    dets, timing = engine.predict(img_bgr, conf, iou, classes, imgsz)
    dets   : [(cls, conf, x1, y1, x2, y2), ...] in pixels of img_bgr. Segmentation and pose models add a 7th item,
             {"s": [x, y, x, y, ...]} (the object's outline) or {"k": [x, y, conf, x, y, conf, ...]} (its keypoints), in pixels too.
             Classifiers give their top 5 classes as (cls, prob, 0, 0, w, h), the most likely first.
    timing : {"pre": ms, "inf": ms, "post": ms}
    engine.names : {id: name}     engine.device_name : 'NVIDIA GeForce RTX 4090' | 'CPU'
    engine.task  : 'detect' | 'segment' | 'pose' | 'classify'      engine.skeleton : [[a, b], ...] keypoint pairs to join, or None
"""
import json
import sys
import time
from pathlib import Path


def _sync(device):
    try:
        import torch
        if getattr(device, "type", str(device)) != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa
        pass


# the 17 COCO body keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles), joined like Ultralytics does
COCO_SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10],
                 [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]
MAX_POINTS = 80          # an outline is thinned to at most this many points: plenty on screen, small on the wire


def skeleton_for(nkpt):
    return COCO_SKELETON if int(nkpt or 0) == 17 else None


def outline(pts):
    """Polygon (N x 2, pixels) -> flat [x, y, ...] with at most MAX_POINTS points, or None when it is too small."""
    import numpy as np
    a = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(a) < 3:
        return None
    if len(a) > MAX_POINTS:
        import cv2
        per = float(cv2.arcLength(a.reshape(-1, 1, 2), True))
        eps = max(0.5, per * 0.002)
        for _ in range(8):
            b = cv2.approxPolyDP(a.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
            if len(b) <= MAX_POINTS:
                break
            eps *= 1.8
        a = b if len(b) >= 3 else a[np.linspace(0, len(a) - 1, MAX_POINTS).astype(int)]
    return [round(float(v), 1) for v in a.reshape(-1)]


def mask_outlines(masks):
    """Binary masks (N x H x W, torch or numpy) -> the largest outline of each, in the masks' own pixels."""
    import cv2
    import numpy as np
    m = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
    out = []
    for k in range(m.shape[0]):
        cs, _ = cv2.findContours((m[k] > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out.append(max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) if cs else None)
    return out


def unletterbox(pts, net_hw, img_hw):
    """Points in the letterboxed network input -> points in the original picture (what scale_boxes does for boxes)."""
    import numpy as np
    a = np.asarray(pts, dtype=np.float32).reshape(-1, 2).copy()
    g = min(net_hw[0] / img_hw[0], net_hw[1] / img_hw[1])
    px, py = (net_hw[1] - img_hw[1] * g) / 2, (net_hw[0] - img_hw[0] * g) / 2
    a[:, 0] = ((a[:, 0] - px) / g).clip(0, img_hw[1])
    a[:, 1] = ((a[:, 1] - py) / g).clip(0, img_hw[0])
    return a


def _names(n):
    return {int(k): v for k, v in n.items()} if isinstance(n, dict) else dict(enumerate(n))


def _device_name(device):
    try:
        import torch
        if getattr(device, "type", str(device)) != "cpu" and torch.cuda.is_available():
            return torch.cuda.get_device_name(device)
    except Exception:  # noqa
        pass
    return "CPU"


# --------------------------------------------------------------------------------------------- YOLOv12 area attention
# The YOLOv12 authors changed their attention layer after the first release: V1.0 computes q, k, v with one convolution
# (`qkv`), the later code (and the segmentation weights) with two (`qk` and `v`). A checkpoint keeps the layer's parts but
# runs the forward() of whatever code is installed, so a model saved by one version fails in the other ('AAttn' object has
# no attribute 'qkv'). These two forwards follow the authors' code for each layout; the right one is attached to every
# layer whose installed forward does not match its parts.
def _aattn_qk(self, x):
    import torch.nn.functional as F
    B, C, H, W = x.shape
    N, a, h = H * W, self.area, self.num_heads
    qk = self.qk(x).flatten(2).transpose(1, 2)
    v = self.v(x)
    pp = self.pe(v)
    v = v.flatten(2).transpose(1, 2)
    if a > 1:
        qk, v = qk.reshape(B * a, N // a, C * 2), v.reshape(B * a, N // a, C)
    b, n, _ = qk.shape
    q, k = qk.split([C, C], dim=2)
    q, k, v = (t.reshape(b, n, h, C // h).transpose(1, 2) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, C)
    if a > 1:
        o = o.reshape(b // a, n * a, C)
    return self.proj(o.reshape(B, H, W, C).permute(0, 3, 1, 2) + pp)


def _aattn_qkv(self, x):
    import torch.nn.functional as F
    B, C, H, W = x.shape
    N, a, h = H * W, self.area, self.num_heads
    qkv = self.qkv(x).flatten(2).transpose(1, 2)
    if a > 1:
        qkv = qkv.reshape(B * a, N // a, C * 3)
    b, n, _ = qkv.shape
    q, k, v = qkv.view(b, n, h, (C // h) * 3).split([C // h] * 3, dim=3)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    if a > 1:
        o, v = o.reshape(b // a, n * a, C), v.reshape(b // a, n * a, C)
    o = o.reshape(B, H, W, C).permute(0, 3, 1, 2)
    v = v.reshape(B, H, W, C).permute(0, 3, 1, 2)
    return self.proj(o + self.pe(v))


def area_attention_mismatch(net):
    """-> number of YOLOv12 attention layers saved by another version of the authors' code than the one installed."""
    import inspect
    n = 0
    for m in net.modules():
        if type(m).__name__ != "AAttn":
            continue
        try:
            src = inspect.getsource(type(m).forward)
        except (OSError, TypeError):
            src = ""
        if (hasattr(m, "qk") and "self.qk(" not in src) or (hasattr(m, "qkv") and not hasattr(m, "qk") and "self.qkv(" not in src):
            n += 1
    return n


def match_area_attention(net):
    """-> number of YOLOv12 attention layers whose forward had to be swapped (0 for every other model)."""
    import inspect
    import types
    n = 0
    for m in net.modules():
        if type(m).__name__ != "AAttn":
            continue
        try:
            src = inspect.getsource(type(m).forward)
        except (OSError, TypeError):
            src = ""
        if hasattr(m, "qk") and hasattr(m, "v") and "self.qk(" not in src:
            m.forward = types.MethodType(_aattn_qk, m)
            n += 1
        elif hasattr(m, "qkv") and not hasattr(m, "qk") and "self.qkv(" not in src:
            m.forward = types.MethodType(_aattn_qkv, m)
            n += 1
    return n


# --------------------------------------------------------------------------------------------- Ultralytics
class UltraEngine:
    def __init__(self, job):
        for p in reversed(job.get("pythonpath") or []):
            sys.path.insert(0, p)
        from ultralytics import YOLO
        cls = YOLO
        if job.get("arch") == "rtdetr":
            from ultralytics import RTDETR
            cls = RTDETR
        elif job.get("arch") == "nas":             # YOLO-NAS: Ultralytics' wrapper around super-gradients
            from ultralytics import NAS
            cls = NAS
        w = str(job["weights"])
        if w.endswith(".pt"):
            self.model = cls(w)
        else:                                       # exported ONNX / TensorRT files: the task comes from AllYolo's note next to them
            task = job.get("task")
            try:
                task = task or json.loads(Path(w + ".json").read_text()).get("task")
            except (OSError, ValueError):
                pass
            stem = Path(w).stem
            task = task or ("segment" if "-seg" in stem else "pose" if "-pose" in stem else "classify" if "-cls" in stem else "detect")
            self.model = cls(w, task=task)
        if hasattr(self.model, "model") and hasattr(self.model.model, "modules"):
            k = match_area_attention(self.model.model)
            if k:
                print(f"[allyolo] YOLOv12 weights from another version of the authors' code: {k} attention layers adapted", flush=True)
        self.names = _names(self.model.names)
        self.task = self.model.task if self.model.task in ("segment", "pose", "classify") else "detect"
        kshape = None
        try:
            kshape = (getattr(self.model.model, "yaml", None) or {}).get("kpt_shape") or getattr(self.model.model, "kpt_shape", None)
        except Exception:  # noqa
            pass
        self.skeleton = skeleton_for(kshape[0]) if self.task == "pose" and kshape else (COCO_SKELETON if self.task == "pose" else None)
        dev = job.get("device")
        self.device = str(dev if dev not in (None, "") else "0")
        try:
            import torch
            first = self.device.split(",")[0]
            self.device_name = torch.cuda.get_device_name(int(first)) if first.isdigit() and torch.cuda.is_available() else "CPU"
        except Exception:  # noqa
            self.device_name = "CPU"

    def providers(self):
        """ONNX Runtime's execution providers once the model is loaded (None for anything else)."""
        try:
            s = getattr(getattr(getattr(self.model, "predictor", None), "model", None), "session", None)
            return list(s.get_providers()) if s is not None else None
        except Exception:  # noqa
            return None

    def predict(self, img, conf, iou, classes, imgsz):
        kw = dict(imgsz=int(imgsz), conf=float(conf), iou=float(iou), device=self.device, verbose=False)
        if classes:
            kw["classes"] = list(classes)
        if self.task == "classify":
            kw.pop("classes", None)
            kw["imgsz"] = int(imgsz) if int(imgsz) <= 320 else 224     # classifiers work at their own small size
            r = self.model.predict(img, **kw)[0]
            sp = getattr(r, "speed", None) or {}
            dets = top_classes(r.probs.data.float().cpu().numpy(), img.shape, conf, classes)
            return dets, {"pre": float(sp.get("preprocess", 0.0)), "inf": float(sp.get("inference", 0.0)),
                          "post": float(sp.get("postprocess", 0.0))}
        r = self.model.predict(img, **kw)[0]
        dets = []
        b = r.boxes
        if b is not None and len(b):
            xyxy = b.xyxy.cpu().tolist()
            cf = b.conf.cpu().tolist()
            cl = b.cls.cpu().tolist()
            dets = [(int(c), float(s), *map(float, x)) for c, s, x in zip(cl, cf, xyxy)]
            if self.task == "segment" and getattr(r, "masks", None) is not None:
                for i, poly in enumerate(r.masks.xy):
                    o = outline(poly) if i < len(dets) else None
                    if o:
                        dets[i] = dets[i] + ({"s": o},)
            elif self.task == "pose" and getattr(r, "keypoints", None) is not None:
                k = r.keypoints.data.cpu().numpy()
                for i in range(min(len(dets), len(k))):
                    pts = k[i]
                    if pts.shape[-1] == 2:
                        pts = [[x, y, 1.0] for x, y in pts]
                    dets[i] = dets[i] + ({"k": [round(float(v), 2 if j % 3 == 2 else 1) for j, v in enumerate(x for p in pts for x in p)]},)
        sp = getattr(r, "speed", None) or {}
        return dets, {"pre": float(sp.get("preprocess", 0.0)), "inf": float(sp.get("inference", 0.0)),
                      "post": float(sp.get("postprocess", 0.0))}


# --------------------------------------------------------------------------------------------- YOLOv5 / YOLOv9 / GELAN
class V5Engine:
    """Original repositories with the YOLOv5-style API (models.common.DetectMultiBackend)."""

    def __init__(self, job):
        sys.path.insert(0, str(Path.cwd()))
        import torch
        from models.common import DetectMultiBackend
        from utils.general import check_img_size, non_max_suppression
        try:
            from utils.general import scale_boxes
        except ImportError:                          # older code (YOLOv7 u7/seg) calls it scale_coords
            from utils.general import scale_coords as scale_boxes
        from utils.augmentations import letterbox
        from utils.torch_utils import select_device
        self.torch, self.check_img_size, self.nms, self.scale, self.letterbox = torch, check_img_size, non_max_suppression, scale_boxes, letterbox
        dev = str(job.get("device") if job.get("device") not in (None, "") else "0")
        self.device = select_device(dev)
        half = self.device.type != "cpu"
        if str(job["weights"]).endswith((".onnx", ".engine")):          # an exported network has its precision built in
            try:
                half = half and bool(json.loads(Path(str(job["weights"]) + ".json").read_text()).get("half"))
            except (OSError, ValueError):
                pass
        self.model = DetectMultiBackend(job["weights"], device=self.device, dnn=False, data=None, fp16=half)
        self.stride, self.pt = self.model.stride, self.model.pt
        self.names = _names(self.model.names)
        self.device_name = _device_name(self.device)
        size = check_img_size(int(job.get("imgsz") or 640), s=self.stride)
        self.model.warmup(imgsz=(1, 3, size, size))
        self.task, self.skeleton, self.process_mask = "detect", None, None
        with torch.no_grad():                        # a segmentation network also returns 32 mask prototypes: look for them
            z = torch.zeros(1, 3, size, size, device=self.device)
            out = self.model(z.half() if self.model.fp16 else z)
        if self._proto(out) is not None:
            from utils.segment.general import process_mask
            self.task, self.process_mask = "segment", process_mask

    @staticmethod
    def _proto(out):
        """The (1, 32, h, w) mask prototypes inside whatever a segmentation network returns, or None."""
        found = None
        stack = list(out[1:]) if isinstance(out, (list, tuple)) else []
        while stack:
            x = stack.pop(0)
            if isinstance(x, (list, tuple)):
                stack.extend(x)
            elif hasattr(x, "dim") and x.dim() == 4 and x.shape[1] == 32:
                found = x
        return found

    def predict(self, img, conf, iou, classes, imgsz):
        if self.task == "segment":
            return self._predict_seg(img, conf, iou, classes, imgsz)
        torch = self.torch
        size = self.check_img_size(int(imgsz), s=self.stride)
        t0 = time.perf_counter()
        im = self.letterbox(img, size, stride=self.stride, auto=self.pt)[0]
        im = im.transpose((2, 0, 1))[::-1]
        im = torch.from_numpy(im.copy()).to(self.device)
        im = (im.half() if self.model.fp16 else im.float()) / 255.0
        im = im[None]
        _sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            pred = self.model(im)
            if isinstance(pred, (list, tuple)) and len(pred) and isinstance(pred[0], (list, tuple)):
                pred = pred[0][1] if len(pred[0]) > 1 else pred[0]
            _sync(self.device)
            t2 = time.perf_counter()
            pred = self.nms(pred, float(conf), float(iou), classes=list(classes) if classes else None, max_det=1000)
        det = pred[0]
        out = []
        if len(det):
            det[:, :4] = self.scale(im.shape[2:], det[:, :4], img.shape).round()
            a = det.cpu().numpy()
            out = [(int(d[5]), float(d[4]), float(d[0]), float(d[1]), float(d[2]), float(d[3])) for d in a]
        t3 = time.perf_counter()
        return out, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


    def _predict_seg(self, img, conf, iou, classes, imgsz):
        torch = self.torch
        size = self.check_img_size(int(imgsz), s=self.stride)
        t0 = time.perf_counter()
        im = self.letterbox(img, size, stride=self.stride, auto=self.pt)[0]
        im = im.transpose((2, 0, 1))[::-1]
        im = torch.from_numpy(im.copy()).to(self.device)
        im = (im.half() if self.model.fp16 else im.float()) / 255.0
        im = im[None]
        _sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            out = self.model(im)
            pred, proto = out[0], self._proto(out)
            if isinstance(pred, (list, tuple)):
                pred = pred[1] if len(pred) > 1 else pred[0]
            _sync(self.device)
            t2 = time.perf_counter()
            det = self.nms(pred, float(conf), float(iou), classes=list(classes) if classes else None, max_det=1000, nm=32)[0]
            res = []
            if len(det):
                masks = self.process_mask(proto[0], det[:, 6:], det[:, :4], im.shape[2:], upsample=True)
                polys = mask_outlines(masks)
                det[:, :4] = self.scale(im.shape[2:], det[:, :4], img.shape).round()
                a = det[:, :6].cpu().numpy()
                for d, poly in zip(a, polys):
                    r = (int(d[5]), float(d[4]), float(d[0]), float(d[1]), float(d[2]), float(d[3]))
                    o = outline(unletterbox(poly, im.shape[2:], img.shape[:2])) if poly is not None else None
                    res.append(r + ({"s": o},) if o else r)
        t3 = time.perf_counter()
        return res, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


# --------------------------------------------------------------------------------------------- YOLOv7
class V7Engine:
    def __init__(self, job):
        sys.path.insert(0, str(Path.cwd()))
        import torch
        from models.experimental import attempt_load
        from utils.general import check_img_size, non_max_suppression, scale_coords
        from utils.datasets import letterbox
        from utils.torch_utils import select_device
        self.torch, self.check_img_size, self.nms, self.scale, self.letterbox = torch, check_img_size, non_max_suppression, scale_coords, letterbox
        dev = str(job.get("device") if job.get("device") not in (None, "") else "0")
        self.device = select_device(dev)
        self.half = self.device.type != "cpu"
        self.model = attempt_load(job["weights"], map_location=self.device)
        self.stride = int(self.model.stride.max())
        if self.half:
            self.model.half()
        self.names = _names(self.model.module.names if hasattr(self.model, "module") else self.model.names)
        self.device_name = _device_name(self.device)
        y = getattr(self.model, "yaml", None) or {}
        self.nkpt = int(y.get("nkpt") or 0)          # yolov7-w6-pose: 17 body keypoints
        self.task, self.skeleton = ("pose", skeleton_for(self.nkpt)) if self.nkpt else ("detect", None)
        if self.nkpt:
            from utils.general import non_max_suppression_kpt
            self.nms_kpt, self.nc = non_max_suppression_kpt, int(y.get("nc") or len(self.names))
        size = check_img_size(int(job.get("imgsz") or 640), s=self.stride)
        self.model(torch.zeros(1, 3, size, size).to(self.device).type_as(next(self.model.parameters())))

    def predict(self, img, conf, iou, classes, imgsz):
        torch = self.torch
        size = self.check_img_size(int(imgsz), s=self.stride)
        t0 = time.perf_counter()
        im = self.letterbox(img, size, stride=self.stride)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)
        im = torch.from_numpy(im.copy()).to(self.device)
        im = (im.half() if self.half else im.float()) / 255.0
        im = im[None]
        _sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            pred = self.model(im, augment=False)[0]
            _sync(self.device)
            t2 = time.perf_counter()
            if self.nkpt:
                pred = self.nms_kpt(pred, float(conf), float(iou), classes=list(classes) if classes else None, nc=self.nc, nkpt=self.nkpt, kpt_label=True)
            else:
                pred = self.nms(pred, float(conf), float(iou), classes=list(classes) if classes else None, agnostic=False)
        det = pred[0]
        out = []
        if len(det):
            a = det.float().cpu().numpy()
            boxes = unletterbox(a[:, :4].reshape(-1, 2), im.shape[2:], img.shape[:2]).reshape(-1, 4)
            for d, b in zip(a, boxes):
                r = (int(d[5]), float(d[4]), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                if self.nkpt and len(d) >= 6 + 3 * self.nkpt:
                    k = d[6:6 + 3 * self.nkpt].reshape(-1, 3)
                    xy = unletterbox(k[:, :2], im.shape[2:], img.shape[:2])
                    r = r + ({"k": [round(float(v), 2 if j % 3 == 2 else 1) for j, v in enumerate(x for p, c in zip(xy, k[:, 2]) for x in (p[0], p[1], c))]},)
                out.append(r)
        t3 = time.perf_counter()
        return out, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


# --------------------------------------------------------------------------------------------- YOLOv6
class V6Engine:
    """meituan/YOLOv6: DetectBackend + its own letterbox / NMS.  Trained on RGB, frames arrive as BGR."""

    def __init__(self, job):
        sys.path.insert(0, str(Path.cwd()))
        import numpy as np
        import torch
        from yolov6.layers.common import DetectBackend
        from yolov6.data.data_augment import letterbox
        from yolov6.utils.nms import non_max_suppression
        from yolov6.core.inferer import Inferer
        self.np, self.torch, self.letterbox, self.nms, self.inferer = np, torch, letterbox, non_max_suppression, Inferer
        dev = str(job.get("device") if job.get("device") not in (None, "") else "0")
        self.device = torch.device("cuda:" + dev.split(",")[0] if dev not in ("cpu", "-1") and torch.cuda.is_available() else "cpu")
        self.model = DetectBackend(job["weights"], device=self.device)
        self.stride = int(self.model.stride)
        self.half = self.device.type != "cpu"
        if self.half:
            self.model.model.half()
        else:
            self.model.model.float()
        names = getattr(self.model.model, "names", None)
        if not names:
            import yaml
            names = yaml.safe_load(open(Path.cwd() / "data" / "coco.yaml"))["names"]
        self.names = _names(names)
        self.device_name = _device_name(self.device)
        size = self._size(job.get("imgsz") or 640)
        self.model(torch.zeros(1, 3, *size).to(self.device).type_as(next(self.model.model.parameters())))

    def _size(self, imgsz):
        n = -(-int(imgsz) // self.stride) * self.stride     # up to a multiple of the stride
        return [n, n]

    def predict(self, img, conf, iou, classes, imgsz):
        torch = self.torch
        size = self._size(imgsz)
        t0 = time.perf_counter()
        im = self.letterbox(img, size, stride=self.stride)[0]
        im = im[:, :, ::-1].transpose((2, 0, 1))
        im = torch.from_numpy(self.np.ascontiguousarray(im)).to(self.device)
        im = (im.half() if self.half else im.float()) / 255.0
        im = im[None]
        _sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad():
            pred = self.model(im)
            _sync(self.device)
            t2 = time.perf_counter()
            pred = self.nms(pred, float(conf), float(iou), list(classes) if classes else None, False, max_det=1000)
        det = pred[0]
        out = []
        if len(det):
            det[:, :4] = self.inferer.rescale(im.shape[2:], det[:, :4], img.shape).round()
            a = det.cpu().numpy()
            out = [(int(d[5]), float(d[4]), float(d[0]), float(d[1]), float(d[2]), float(d[3])) for d in a]
        t3 = time.perf_counter()
        return out, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


# --------------------------------------------------------------------------------------------- Darknet (YOLOv2 / v3 / v4)
class DarknetEngine:
    """The authors' original .cfg + .weights files.  On a GPU they run as a PyTorch module (darknet_torch.py); without one,
    through OpenCV's DNN module.  Files sit side by side: name.weights, name.cfg and coco.names."""

    def __init__(self, job):
        w = Path(job["weights"])
        cfg = w.with_suffix(".cfg")
        names = w.parent / "coco.names"
        for f in (w, cfg, names):
            if not f.is_file():
                raise FileNotFoundError(f"{f} is missing. Install the model again from the Models page.")
        self.names = {i: n.strip() for i, n in enumerate(names.read_text().splitlines()) if n.strip()}
        self.size = 0
        dev = str(job.get("device") if job.get("device") not in (None, "") else "0")
        self.torch_net = None
        try:
            import torch
            gpu = dev not in ("cpu", "-1") and torch.cuda.is_available()
            if gpu or job.get("darknet_backend") == "torch":          # "torch" forces the PyTorch path (used by the tests)
                try:
                    import darknet_torch as DT
                except ImportError:
                    from allyolo.runners import darknet_torch as DT
                self.torch = torch
                self.device = torch.device("cuda:" + dev.split(",")[0]) if gpu else torch.device("cpu")
                self.half = self.device.type == "cuda"
                self.torch_net = DT.DarknetNet(str(cfg), str(w)).to(self.device).eval()
                if self.half:
                    self.torch_net.half()
                self.device_name = torch.cuda.get_device_name(self.device) if gpu else "CPU (PyTorch)"
        except ImportError:
            pass
        import cv2
        self.cv2 = cv2
        if self.torch_net is None:
            net = cv2.dnn.readNetFromDarknet(str(cfg), str(w))
            self.device_name = "CPU (OpenCV)"
            self.model = cv2.dnn_DetectionModel(net)
        self._set_size(int(job.get("imgsz") or 608))
        if self.torch_net is not None:                 # warm-up: the first pass on a GPU is slow
            z = self.torch.zeros(1, 3, self.size, self.size, device=self.device)
            self.torch_net(z.half() if self.half else z)

    def _set_size(self, imgsz):
        n = max(32, -(-int(imgsz) // 32) * 32)        # Darknet networks need multiples of 32
        if n != self.size:
            self.size = n
            if self.torch_net is None:
                self.model.setInputParams(scale=1 / 255.0, size=(n, n), swapRB=True, crop=False)

    def predict(self, img, conf, iou, classes, imgsz):
        t0 = time.perf_counter()
        self._set_size(imgsz)
        if self.torch_net is not None:
            torch, cv2 = self.torch, self.cv2
            h, w = img.shape[:2]
            im = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]      # BGR -> RGB, plain resize like Darknet
            x = torch.from_numpy(im.transpose(2, 0, 1).copy()).to(self.device)
            x = (x.half() if self.half else x.float()).div_(255).unsqueeze(0)
            _sync(self.device)
            t1 = time.perf_counter()
            det = self.torch_net.detect(x, float(conf), float(iou), list(classes) if classes else None)[0]
            _sync(self.device)
            t2 = time.perf_counter()
            out = []
            for x1, y1, x2, y2, sc, c in det.cpu().tolist():
                out.append((int(c), float(sc), max(0.0, x1 * w), max(0.0, y1 * h), min(float(w), x2 * w), min(float(h), y2 * h)))
            t3 = time.perf_counter()
            return out, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}
        t1 = time.perf_counter()
        ids, scores, boxes = self.model.detect(img, confThreshold=float(conf), nmsThreshold=float(iou))
        t2 = time.perf_counter()
        out = []
        keep = set(classes) if classes else None
        for c, sc, b in zip(list(ids), list(scores), list(boxes)):
            c = int(c)
            if keep is not None and c not in keep:
                continue
            x, y, w, h = (float(v) for v in b)
            out.append((c, float(sc), x, y, x + w, y + h))
        t3 = time.perf_counter()
        return out, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


# --------------------------------------------------------------------------------------------- torchvision detectors
class TVEngine:
    """Faster R-CNN, Mask R-CNN, Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite and Fast R-CNN through torchvision
    (tvdet.py): the official COCO weights, or a checkpoint trained by AllYolo."""

    def __init__(self, job):
        for p in reversed(job.get("pythonpath") or []):
            sys.path.insert(0, p)
        import torch
        import tvdet as TV
        self.torch, self.TV = torch, TV
        TV.set_torch_home(job.get("torch_home"))
        self.device = TV.device_of(job.get("device"))
        self.arch = job.get("arch")
        self.imgsz = int(job.get("imgsz") or 640)
        self.classify = TV.is_classifier(self.arch)
        if self.classify:                       # whole-picture classes: the official ImageNet weights or a trained checkpoint
            self.model, self.names, self.prep, meta = TV.load_classifier(job.get("weights"), self.arch)
            self.model.to(self.device).eval()
            self.amp = self.device.type == "cuda"
            self.task, self.skeleton, self.needs = "classify", None, False
            self.device_name = _device_name(self.device)
            return
        self.model, self.names, self.lab, meta = TV.load_for_inference(job.get("weights"), self.arch, imgsz=self.imgsz)
        self.arch = meta["arch"]
        self.model.to(self.device).eval()
        self.amp = self.device.type == "cuda"
        self.task = meta["task"]
        k = meta.get("kpt_shape")
        self.skeleton = skeleton_for(int(k[0])) if self.task == "pose" and k else None
        self.needs = getattr(self.model, "needs_proposals", False)
        self.cache_dir = job.get("cache_dir")
        self.device_name = _device_name(self.device)

    def predict(self, img, conf, iou, classes, imgsz):
        import numpy as np
        torch, TV = self.torch, self.TV
        if self.classify:
            return self._classify(img, conf, classes)
        if int(imgsz) != self.imgsz and self.arch not in TV.FIXED_SIZE:
            self.imgsz = int(imgsz)
            TV.set_size(self.model, self.imgsz)
        TV.set_thresholds(self.model, conf=max(0.001, float(conf)), iou=float(iou), max_det=300)
        t0 = time.perf_counter()
        props = [torch.from_numpy(TV.selective_search(img))] if self.needs else None
        x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).to(self.device).float().div_(255)
        _sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=self.amp):
            out = (self.model([x], proposals=props) if self.needs else self.model([x]))[0]
        _sync(self.device)
        t2 = time.perf_counter()
        d = TV.to_numpy(out, self.lab, float(conf), classes, self.task, with_masks=False)
        dets = []
        outs = (TV.mask_outlines_in_boxes(out["masks"], d["idx"], d["boxes"])
                if self.task == "segment" and "masks" in out and len(d["idx"]) else None)
        for j in range(len(d["cls"])):
            b = d["boxes"][j]
            r = (int(d["cls"][j]), float(d["scores"][j]), float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            if outs is not None:
                o = outline(outs[j]) if outs[j] is not None else None
                if o:
                    r = r + ({"s": o},)
            elif self.task == "pose" and "keypoints" in d:
                k = d["keypoints"][j]
                r = r + ({"k": [round(float(v), 2 if i % 3 == 2 else 1) for i, v in enumerate(k.reshape(-1))]},)
            dets.append(r)
        t3 = time.perf_counter()
        return dets, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}

    def _classify(self, img, conf, classes):
        import numpy as np
        torch, TV = self.torch, self.TV
        t0 = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).to(self.device)
        x = TV.cls_transform(x, self.prep)[None]
        _sync(self.device)
        t1 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=self.amp):
            p = torch.softmax(TV.logits_of(self.model(x)).float(), 1)[0]
        _sync(self.device)
        t2 = time.perf_counter()
        dets = top_classes(p.cpu().numpy(), img.shape, conf, classes)
        t3 = time.perf_counter()
        return dets, {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


# ------------------------------------------------------------------------------------- detection transformers (Hugging Face)
COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
          "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
          "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
          "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
          "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
          "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]


def hf_classes(id2label):
    """The labels of a Hugging Face detector -> (names {id: name}, {model label: id}). COCO models count their labels two
    ways: the 91 ids of the COCO paper with 'N/A' in the gaps (DETR, YOLOS) or the 80 used ones (RT-DETR, D-FINE, which
    also say 'sofa' for 'couch'). Both become the 80 classes of the YOLO COCO models, in the same order and spelling, so
    every model gives the same class ids. Any other label set (a fine-tuned model) is kept as it is."""
    lab = {int(k): str(v) for k, v in (id2label or {}).items()}
    used = [k for k in sorted(lab) if lab[k].strip().upper() not in ("N/A", "NA", "")]
    if len(used) == 80 and lab[used[0]].lower() == "person":
        return dict(enumerate(COCO80)), {k: i for i, k in enumerate(used)}
    return {i: lab[k] for i, k in enumerate(used)}, {k: i for i, k in enumerate(used)}


def hf_from_bin(src, config, auto):
    """A model whose weights exist only as pytorch_model.bin, with a PyTorch older than 2.6, which transformers refuses to
    torch.load (CVE-2025-32434). The file is read here with weights_only=True, which loads tensors only, never code."""
    import torch
    p = Path(src) / "pytorch_model.bin"
    if not p.is_file():
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(str(src), "pytorch_model.bin"))
    if getattr(config, "use_pretrained_backbone", False):
        config.use_pretrained_backbone = False
    model = auto.from_config(config)
    sd = torch.load(str(p), map_location="cpu", weights_only=True)
    missing, _ = model.load_state_dict(sd, strict=False)
    if len(missing) > 0.02 * max(1, len(model.state_dict())):
        raise RuntimeError(f"{src}: {len(missing)} layers of the model are not in pytorch_model.bin (first: {missing[0]}).")
    return model


class HFEngine:
    """Detection transformers through the Hugging Face `transformers` package: DETR, Deformable DETR, Conditional DETR,
    YOLOS, RT-DETRv2 and D-FINE. job['weights'] is a Hub id (fetched into job['hf_home'] the first time) or a folder saved
    with save_pretrained(). The picture is resized by the model's own image processor, to `imgsz` (the short side for the
    DETR family, the square for RT-DETR and D-FINE). They need no NMS; the IoU setting still removes the rare duplicate."""

    def __init__(self, job):
        import os
        for p in reversed(job.get("pythonpath") or []):
            sys.path.insert(0, p)
        if job.get("hf_home"):
            os.environ["HF_HOME"] = str(job["hf_home"])
        os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForObjectDetection
        self.torch = torch
        src = str(job.get("weights") or job.get("hf"))
        d = str(job.get("device") if job.get("device") not in (None, "") else "0").lower().split(",")[0].strip()
        self.device = torch.device("cpu" if d == "cpu" or not torch.cuda.is_available() else f"cuda:{int(d)}" if d.isdigit() else "cuda")
        config = AutoConfig.from_pretrained(src)
        if getattr(config, "use_pretrained_backbone", False):
            config.use_pretrained_backbone = False      # the checkpoint holds the backbone: no ImageNet weights to fetch first
        self.proc = AutoImageProcessor.from_pretrained(src)
        try:
            model = AutoModelForObjectDetection.from_pretrained(src, config=config)
        except ImportError as e:
            if "PyTorch" not in str(e):
                raise
            import transformers
            raise ImportError(f"PyTorch {torch.__version__} in this environment is too old for transformers {transformers.__version__}. "
                              "Install the Hugging Face models again on the Models page: AllYolo then takes a transformers "
                              "version that runs with this PyTorch.") from None
        except ValueError as e:
            if "torch.load" not in str(e):
                raise
            model = hf_from_bin(src, config, AutoModelForObjectDetection)      # .bin weights only, PyTorch older than 2.6
        self.model = model.to(self.device).eval()
        self.names, self.lab = hf_classes(self.model.config.id2label)
        self.amp = self.device.type == "cuda"
        self.task, self.skeleton = "detect", None
        self.size = dict(getattr(self.proc, "size", None) or {})
        self.device_name = _device_name(self.device)

    def size_for(self, imgsz):
        """The image processor's size, set to imgsz: the square of RT-DETR and D-FINE, the short side of DETR and YOLOS
        (with the long side capped in the same proportion, 800 -> 1333)."""
        s, n = self.size, int(imgsz)
        if "height" in s and "width" in s:
            return {"height": n, "width": n}
        if "shortest_edge" in s:
            le = s.get("longest_edge")
            return {"shortest_edge": n, **({"longest_edge": int(round(n * le / s["shortest_edge"]))} if le else {})}
        return None

    def predict(self, img, conf, iou, classes, imgsz):
        torch = self.torch
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        size = self.size_for(imgsz) if imgsz else None
        import numpy as np
        inputs = self.proc(images=np.ascontiguousarray(img[:, :, ::-1]), return_tensors="pt", **({"size": size} if size else {}))
        inputs = {k: v.to(self.device) for k, v in inputs.items() if hasattr(v, "to")}
        _sync(self.device)
        t1 = time.perf_counter()
        try:
            with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=self.amp):
                out = self.model(**inputs)
        except RuntimeError:
            if not self.amp:
                raise
            self.amp = False                            # a layer that does not run in half precision: full precision from now on
            with torch.no_grad():
                out = self.model(**inputs)
        for k in ("logits", "pred_boxes"):
            if getattr(out, k, None) is not None:
                setattr(out, k, getattr(out, k).float())
        _sync(self.device)
        t2 = time.perf_counter()
        r = self.proc.post_process_object_detection(out, threshold=max(0.001, float(conf)), target_sizes=[(h, w)])[0]
        scores, labels, boxes = r["scores"], r["labels"], r["boxes"]
        keep = [j for j, l in enumerate(labels.tolist()) if int(l) in self.lab]
        if len(keep) != len(labels):
            idx = torch.tensor(keep, dtype=torch.long, device=scores.device)
            scores, labels, boxes = scores[idx], labels[idx], boxes[idx]
        if len(scores) and float(iou) < 1:
            try:
                from torchvision.ops import batched_nms
                k = batched_nms(boxes.float(), scores.float(), labels, float(iou))
                scores, labels, boxes = scores[k], labels[k], boxes[k]
            except ImportError:
                pass
        allowed = set(int(c) for c in classes) if classes else None
        dets = []
        for sc, l, b in zip(scores.tolist(), labels.tolist(), boxes.tolist()):
            c = self.lab[int(l)]
            if allowed is not None and c not in allowed:
                continue
            dets.append((c, float(sc), max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])))
        dets.sort(key=lambda x: -x[1])
        t3 = time.perf_counter()
        return dets[:300], {"pre": (t1 - t0) * 1000, "inf": (t2 - t1) * 1000, "post": (t3 - t2) * 1000}


def top_classes(probs, shape, conf=0.0, classes=None, k=5):
    """Class probabilities of a whole picture -> its top k as (cls, prob, 0, 0, w, h), the most likely first. All k are
    kept (the run saves them for the Runs page); `conf` only decides which are drawn, so it is applied where they are
    drawn (overlay.draw_topk, the web app)."""
    import numpy as np
    h, w = shape[:2]
    order = [int(c) for c in np.argsort(-probs)]
    if classes:
        allowed = set(int(c) for c in classes)
        order = [c for c in order if c in allowed]
    return [(c, float(probs[c]), 0.0, 0.0, float(w), float(h)) for c in order[:k]]


def load(job):
    eng = _load(job)
    if not getattr(eng, "task", None):
        eng.task, eng.skeleton = "detect", None
    w = str(job.get("weights") or "")
    tag = {".engine": "TensorRT", ".onnx": "ONNX Runtime"}.get(Path(w).suffix)
    if tag and getattr(eng, "device_name", None):
        eng.device_name = f"{eng.device_name} · {tag}"
    return eng


def _load(job):
    if job.get("backend") == "ultralytics":
        return UltraEngine(job)
    if job.get("backend") == "darknet":
        return DarknetEngine(job)
    if job.get("backend") == "torchvision":
        return TVEngine(job)
    if job.get("backend") == "transformers":
        return HFEngine(job)
    fam = job.get("family")
    return V7Engine(job) if fam in ("yolov7", "yolov7-pose") else V6Engine(job) if fam == "yolov6" else V5Engine(job)
