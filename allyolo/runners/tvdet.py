"""
The torchvision detectors in AllYolo: Faster R-CNN, Mask R-CNN, Keypoint R-CNN, RetinaNet, FCOS, SSD, SSDlite, and a
Fast R-CNN (Girshick, 2015) built from the same parts: VGG16 features, RoI pooling and the VGG fully connected layers,
fed with Selective Search proposals.

Used by tv_runner.py (train / val / predict) and by the TVEngine of engines.py (Live page). Runs in the backend
environment, so nothing from the allyolo package is imported here.

Classes: torchvision models count class 0 as background, so AllYolo class k is model label k + 1. The official COCO
weights use the 91 ids of the COCO paper; their 80 used ids, in order, are the 80 classes of the YOLO COCO models, so a
COCO-trained R-CNN and a COCO-trained YOLO give the same class ids.

Metrics follow Ultralytics' validator (the same matching, the same 101-point AP, precision and recall at the best mean
F1), so the numbers of these models and of the YOLO models of AllYolo can be compared directly.
"""
import hashlib
import os
import random
import time
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# arch -> (task, weights enum name or None, builder name)
ARCHS = {
    "fasterrcnn_resnet50_fpn": ("detect", "FasterRCNN_ResNet50_FPN_Weights"),
    "fasterrcnn_resnet50_fpn_v2": ("detect", "FasterRCNN_ResNet50_FPN_V2_Weights"),
    "fasterrcnn_mobilenet_v3_large_fpn": ("detect", "FasterRCNN_MobileNet_V3_Large_FPN_Weights"),
    "fasterrcnn_mobilenet_v3_large_320_fpn": ("detect", "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights"),
    "maskrcnn_resnet50_fpn": ("segment", "MaskRCNN_ResNet50_FPN_Weights"),
    "maskrcnn_resnet50_fpn_v2": ("segment", "MaskRCNN_ResNet50_FPN_V2_Weights"),
    "keypointrcnn_resnet50_fpn": ("pose", "KeypointRCNN_ResNet50_FPN_Weights"),
    "retinanet_resnet50_fpn": ("detect", "RetinaNet_ResNet50_FPN_Weights"),
    "retinanet_resnet50_fpn_v2": ("detect", "RetinaNet_ResNet50_FPN_V2_Weights"),
    "fcos_resnet50_fpn": ("detect", "FCOS_ResNet50_FPN_Weights"),
    "ssd300_vgg16": ("detect", "SSD300_VGG16_Weights"),
    "ssdlite320_mobilenet_v3_large": ("detect", "SSDLite320_MobileNet_V3_Large_Weights"),
    "fast_rcnn_vgg16": ("detect", None),
}
# these work at the size they were designed for (300 / 320 px); the image size setting does not change them
FIXED_SIZE = {"ssd300_vgg16": 300, "ssdlite320_mobilenet_v3_large": 320, "fasterrcnn_mobilenet_v3_large_320_fpn": 320}
# training recipe per kind: base learning rate for 16 pictures per batch, weight decay
RECIPE = {"ssd300_vgg16": (0.004, 5e-4), "ssdlite320_mobilenet_v3_large": (0.04, 4e-5), "retinanet": (0.01, 1e-4),
          "fcos": (0.01, 1e-4), "fast_rcnn": (0.01, 5e-4), "default": (0.02, 1e-4)}
LOSS_NAMES = {"loss_box_reg": "box_loss", "bbox_regression": "box_loss", "loss_classifier": "cls_loss", "classification": "cls_loss",
              "loss_objectness": "obj_loss", "loss_rpn_box_reg": "rpn_loss", "loss_mask": "seg_loss", "loss_keypoint": "pose_loss",
              "bbox_ctrness": "ctr_loss"}
LOSS_ORDER = ["box_loss", "cls_loss", "obj_loss", "rpn_loss", "ctr_loss", "seg_loss", "pose_loss"]
OKS_SIGMA = np.array([0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89]) / 10.0
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def task_of(arch):
    if arch in CLASSIFIERS:
        return "classify"
    return ARCHS.get(arch, ("detect", None))[0]


def recipe(arch):
    for k in (arch, arch.split("_")[0], "fast_rcnn" if arch.startswith("fast_rcnn") else ""):
        if k in RECIPE:
            return RECIPE[k]
    return RECIPE["default"]


def set_torch_home(path):
    """Official weights go to <AllYolo weights>/torchvision instead of ~/.cache/torch (unless TORCH_HOME is set)."""
    if path and not os.environ.get("TORCH_HOME"):
        os.environ["TORCH_HOME"] = str(path)
        Path(path).mkdir(parents=True, exist_ok=True)


def device_of(dev):
    import torch
    d = str(dev if dev not in (None, "") else "0").lower().split(",")[0].strip()
    if d == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{int(d)}" if d.isdigit() else "cuda")


# ------------------------------------------------------------------------------------------------ models
def _weights_enum(arch):
    import torchvision.models.detection as TD
    name = ARCHS[arch][1]
    return getattr(TD, name) if name else None


def coco_names(arch):
    """(names {id: name}, label -> id list) of the official weights."""
    cats = list(_weights_enum(arch).DEFAULT.meta["categories"])      # label 0 is the background ('__background__', 'no person')
    keep = [c for c in cats[1:] if c != "N/A"]
    lab = [-1] + [keep.index(c) if c in keep else -1 for c in cats[1:]]
    return dict(enumerate(keep)), lab


def _builder(arch):
    import torchvision.models.detection as TD
    return getattr(TD, arch)


def build(arch, nc=None, nkpt=None, start="coco", imgsz=None, log=print):
    """A torchvision detector.
    start: 'coco' (official COCO weights; with nc, everything that fits the new class count is kept), 'backbone'
    (ImageNet backbone only), 'scratch' (nothing pretrained).
    -> (model, names, labelmap) where labelmap[model label] = AllYolo class id (-1: not a class)."""
    if arch not in ARCHS:
        raise ValueError(f"unknown torchvision model '{arch}'")
    if arch.startswith("fast_rcnn"):
        if start == "coco":
            start = "backbone"                  # Fast R-CNN has no official COCO weights
        if not nc:
            raise ValueError("Fast R-CNN has no ready-made weights: train it first (Train page), then use the trained weights.")
        m = FastRCNN(nc + 1, pretrained=start == "backbone")
        names = {i: str(i) for i in range(nc)}
        return _sized(m, arch, imgsz), names, [-1] + list(range(nc))
    task = task_of(arch)
    W = _weights_enum(arch)
    b = _builder(arch)
    if nc is None:                              # the official model as it is
        if start == "scratch":
            raise ValueError("a model from scratch needs a dataset (classes)")
        m = b(weights=W.DEFAULT)
        names, lab = coco_names(arch)
        return _sized(m, arch, imgsz), names, lab
    if start == "coco":                         # the official model (frozen batch norm, first layers frozen), new class layers
        m = b(weights=W.DEFAULT)
        n = new_heads(m, arch, nc + 1, int(nkpt or 17))
        log(f"Started from the COCO weights of {arch}; " + (f"new layers for {nc} class{'es' if nc != 1 else ''}: {', '.join(n)}" if n else
            "every layer fits these classes and keypoints, all kept"))
        return _sized(m, arch, imgsz), {i: str(i) for i in range(nc)}, [-1] + list(range(nc))
    kw = {"num_classes": nc + 1}
    if task == "pose":
        kw["num_keypoints"] = int(nkpt or 17)
    wb = None
    if start == "backbone":
        import inspect
        if "weights_backbone" in inspect.signature(b).parameters:
            wb = "DEFAULT"
    m = b(weights=None, weights_backbone=wb, **kw)
    return _sized(m, arch, imgsz), {i: str(i) for i in range(nc)}, [-1] + list(range(nc))


def new_heads(m, arch, num_classes, nkpt=17):
    """Replace the layers of an official COCO model whose size depends on the classes (and keypoints). -> their names."""
    import math as _m
    import torch.nn as nn
    out = []
    rh = getattr(m, "roi_heads", None)
    if rh is not None:                          # Faster / Mask / Keypoint R-CNN
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        old = rh.box_predictor
        if old.cls_score.out_features != num_classes:
            rh.box_predictor = FastRCNNPredictor(old.cls_score.in_features, num_classes)
            out.append("box predictor")
        if getattr(rh, "mask_predictor", None) is not None and rh.mask_predictor.mask_fcn_logits.out_channels != num_classes:
            from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
            mp = rh.mask_predictor
            rh.mask_predictor = MaskRCNNPredictor(mp.conv5_mask.in_channels, mp.conv5_mask.out_channels, num_classes)
            out.append("mask predictor")
        if getattr(rh, "keypoint_predictor", None) is not None and rh.keypoint_predictor.kps_score_lowres.out_channels != nkpt:
            from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor
            rh.keypoint_predictor = KeypointRCNNPredictor(rh.keypoint_predictor.kps_score_lowres.in_channels, nkpt)
            out.append(f"keypoint predictor ({nkpt} keypoints)")
        return out
    head = m.head.classification_head
    prior = 0.01
    if hasattr(head, "cls_logits"):             # RetinaNet, FCOS
        old = head.cls_logits
        a = old.out_channels // head.num_classes
        c = nn.Conv2d(old.in_channels, a * num_classes, kernel_size=3, stride=1, padding=1)
        nn.init.normal_(c.weight, std=0.01)
        nn.init.constant_(c.bias, -_m.log((1 - prior) / prior))
        head.cls_logits, head.num_classes = c, num_classes
        return ["class layer"]
    # SSD / SSDlite: one class layer per feature map
    old_n = head.num_columns
    for i, mod in enumerate(head.module_list):
        conv = mod if isinstance(mod, nn.Conv2d) else [x for x in mod.modules() if isinstance(x, nn.Conv2d)][-1]
        a = conv.out_channels // old_n
        c = nn.Conv2d(conv.in_channels, a * num_classes, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding)
        nn.init.xavier_uniform_(c.weight)
        nn.init.constant_(c.bias, 0.0)
        if isinstance(mod, nn.Conv2d):
            head.module_list[i] = c
        else:
            parent = mod
            names = [n for n, x in mod.named_modules() if x is conv][0].split(".")
            for n in names[:-1]:
                parent = getattr(parent, n)
            setattr(parent, names[-1], c)
    head.num_columns = num_classes
    return [f"{len(head.module_list)} class layers"]


def _sized(m, arch, imgsz):
    if imgsz and arch not in FIXED_SIZE:
        set_size(m, imgsz)
    return m


def set_size(m, imgsz):
    """The long side of the pictures the model sees (the short side follows), as the image size of the YOLO models."""
    t = getattr(m, "transform", None)
    if t is not None and hasattr(t, "min_size"):
        t.min_size = (int(imgsz),)
        t.max_size = int(imgsz)


def set_thresholds(m, conf=None, iou=None, max_det=None):
    for o in (m, getattr(m, "roi_heads", None)):
        if o is None:
            continue
        if conf is not None and hasattr(o, "score_thresh"):
            o.score_thresh = float(conf)
        if iou is not None and hasattr(o, "nms_thresh"):
            o.nms_thresh = float(iou)
        if max_det is not None and hasattr(o, "detections_per_img"):
            o.detections_per_img = int(max_det)


def save_ckpt(path, model, meta):
    import torch
    d = dict(meta)
    d["allyolo"] = "torchvision"
    d["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = Path(str(path) + ".part")
    torch.save(d, tmp)
    tmp.replace(path)


def is_ckpt(path):
    try:
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(d, dict) and d.get("allyolo") == "torchvision"
    except Exception:  # noqa
        return False


def load_weights(m, sd):
    """Load a trained state dict. Models fine-tuned from COCO keep torchvision's frozen batch norm, which has no
    num_batches_tracked counter; rebuilt with plain batch norm (identical in eval mode) only that counter is missing."""
    r = m.load_state_dict(sd, strict=False)
    bad = [k for k in list(r.missing_keys) + list(r.unexpected_keys) if not k.endswith("num_batches_tracked")]
    if bad:
        raise ValueError(f"the checkpoint does not fit {type(m).__name__}: {', '.join(bad[:5])}{' ...' if len(bad) > 5 else ''}")


def load_for_inference(weights, arch, imgsz=None, log=print):
    """-> (model, names, labelmap, meta). weights: a checkpoint trained by AllYolo, or None/'coco' for the official ones."""
    import torch
    w = str(weights or "")
    if w and w not in ("coco", "official") and Path(w).is_file():
        d = torch.load(w, map_location="cpu", weights_only=False)
        if not (isinstance(d, dict) and d.get("allyolo") == "torchvision"):
            raise ValueError(f"{Path(w).name} is not a torchvision model trained by AllYolo")
        a = d.get("arch") or arch
        m, _, lab = build(a, nc=int(d["nc"]), nkpt=(d.get("kpt_shape") or [None])[0], start="scratch", imgsz=imgsz or d.get("imgsz"), log=log)
        load_weights(m, d["state_dict"])
        names = {i: n for i, n in enumerate(d.get("names") or [])} or {i: str(i) for i in range(int(d["nc"]))}
        return m, names, lab, {"arch": a, "task": d.get("task") or task_of(a), "kpt_shape": d.get("kpt_shape")}
    if w and w not in ("coco", "official"):
        raise FileNotFoundError(w)
    m, names, lab = build(arch, start="coco", imgsz=imgsz, log=log)
    return m, names, lab, {"arch": arch, "task": task_of(arch), "kpt_shape": [17, 3] if task_of(arch) == "pose" else None}


# ------------------------------------------------------------------------------------------------ Fast R-CNN
def _fast_rcnn_parts():
    import torch
    import torch.nn as nn
    from torchvision.ops import roi_pool

    class RoIPool16(nn.Module):
        """RoI max pooling to 7 x 7 on the stride-16 VGG features, as in the paper (called the way RoIHeads calls its pooler)."""
        def forward(self, features, proposals, image_shapes):
            return roi_pool(features["0"], proposals, (7, 7), 1.0 / 16)

    class VGGHead(nn.Module):
        def __init__(self, fc):
            super().__init__()
            self.fc = fc

        def forward(self, x):
            return self.fc(torch.flatten(x, 1))

    return RoIPool16, VGGHead


def FastRCNN(num_classes, pretrained=True):
    """Fast R-CNN (Girshick, ICCV 2015) with VGG16: conv1-conv5 (the last max pooling removed: stride 16), RoI pooling
    7 x 7, fc6 and fc7 from VGG16, a class and a box layer. Training samples 64 RoIs per picture, a quarter of them
    objects (IoU >= 0.5); conv1 and conv2 stay frozen, as in the paper."""
    import torch
    import torch.nn as nn
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.roi_heads import RoIHeads
    from torchvision.models.detection.transform import GeneralizedRCNNTransform, resize_boxes
    RoIPool16, VGGHead = _fast_rcnn_parts()

    class _FastRCNN(nn.Module):
        needs_proposals = True

        def __init__(self):
            super().__init__()
            w = torchvision.models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
            vgg = torchvision.models.vgg16(weights=w)
            self.backbone = vgg.features[:-1]
            for p in self.backbone[:10].parameters():
                p.requires_grad_(False)
            self.transform = GeneralizedRCNNTransform(600, 1000, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            head = VGGHead(nn.Sequential(*list(vgg.classifier.children())[:6]))
            self.roi_heads = RoIHeads(RoIPool16(), head, FastRCNNPredictor(4096, num_classes),
                                      fg_iou_thresh=0.5, bg_iou_thresh=0.5, batch_size_per_image=64, positive_fraction=0.25,
                                      bbox_reg_weights=(10.0, 10.0, 5.0, 5.0), score_thresh=0.05, nms_thresh=0.3, detections_per_img=100)

        def forward(self, images, targets=None, proposals=None):
            if proposals is None:
                raise ValueError("Fast R-CNN needs region proposals for each picture")
            sizes = [tuple(im.shape[-2:]) for im in images]
            il, targets = self.transform(images, targets)
            props = [resize_boxes(p.to(il.tensors.device, torch.float32), s, n) for p, s, n in zip(proposals, sizes, il.image_sizes)]
            feats = {"0": self.backbone(il.tensors)}
            dets, losses = self.roi_heads(feats, props, il.image_sizes, targets)
            if self.training:
                return losses
            return self.transform.postprocess(dets, il.image_sizes, sizes)

    return _FastRCNN()


def selective_search(img_bgr, max_side=500, top=2000, min_px=12):
    """Selective Search (fast mode) region proposals, computed on the picture shrunk to `max_side` (about the size the
    paper used), as x1 y1 x2 y2 in the picture's pixels. Needs OpenCV's contrib build (cv2.ximgproc)."""
    import cv2
    if not hasattr(getattr(cv2, "ximgproc", None), "segmentation"):
        raise RuntimeError("Selective Search needs OpenCV's contrib build. Install Fast R-CNN on the Models page "
                           "(it adds opencv-contrib-python-headless).")
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    ss.switchToSelectiveSearchFast()
    r = ss.process().astype(np.float32)
    b = np.stack([r[:, 0], r[:, 1], r[:, 0] + r[:, 2], r[:, 1] + r[:, 3]], 1) / s if len(r) else np.zeros((0, 4), np.float32)
    keep = ((b[:, 2] - b[:, 0]) >= min_px) & ((b[:, 3] - b[:, 1]) >= min_px)
    b = b[keep][:top]
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    if not len(b):
        b = np.array([[0, 0, w, h]], np.float32)
    return b.astype(np.float32)


def cached_proposals(path, img_bgr, cache_dir):
    """Selective Search boxes of a picture file, kept in cache_dir so later epochs and runs do not compute them again."""
    if not cache_dir:
        return selective_search(img_bgr)
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|ss-fast-500-2000".encode()).hexdigest()
    f = Path(cache_dir) / key[:2] / f"{key}.npy"
    if f.is_file():
        try:
            return np.load(f)
        except Exception:  # noqa
            pass
    b = selective_search(img_bgr)
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".{os.getpid()}.part")
        with open(tmp, "wb") as fh:
            np.save(fh, b)
        tmp.replace(f)
    except OSError:
        pass
    return b


# ------------------------------------------------------------------------------------------------ data (YOLO format)
def read_data_yaml(data):
    """data.yaml -> {train, val, test: [image files], names: [..], nc, kpt_shape, flip_idx}. Ultralytics' own reader is used
    when it is installed (same path rules, and it downloads the COCO8 examples)."""
    d = None
    try:
        from ultralytics.data.utils import check_det_dataset
        d = dict(check_det_dataset(str(data)))
    except ImportError:
        pass
    if d is None:
        import yaml
        p = Path(data)
        d = yaml.safe_load(p.read_text())
        root = Path(d.get("path") or p.parent)
        if not root.is_absolute():
            root = (p.parent / root).resolve()
        for k in ("train", "val", "test"):
            v = d.get(k)
            if v:
                d[k] = [str(x if Path(x).is_absolute() else root / x) for x in (v if isinstance(v, list) else [v])]
    names = d.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    out = {"names": [str(n) for n in names], "nc": len(names), "kpt_shape": d.get("kpt_shape"), "flip_idx": d.get("flip_idx")}
    for k in ("train", "val", "test"):
        v = d.get(k)
        out[k] = [f for x in (v if isinstance(v, list) else [v] if v else []) for f in list_images(x)]
    return out


def list_images(p):
    p = Path(p)
    if p.is_file() and p.suffix == ".txt":
        out = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                q = Path(line)
                out.append(str(q if q.is_absolute() else (p.parent / q).resolve()))
        return out
    if p.is_dir():
        d = p / "images" if (p / "images").is_dir() else p
        return sorted(str(f) for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
    if p.is_file() and p.suffix.lower() in IMG_EXT:
        return [str(p)]
    return []


def label_path(img):
    s = str(img)
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    if sa in s:
        s = sb.join(s.rsplit(sa, 1))
    return os.path.splitext(s)[0] + ".txt"


def read_labels(img, w, h, task, nkpt=0, ndim=3):
    """YOLO label file -> (cls [n], boxes [n, 4] pixels xyxy, polygons [list of (k, 2) pixels] or None, keypoints [n, K, 3] or None)."""
    cls, boxes, polys, kpts = [], [], [], []
    f = label_path(img)
    if os.path.isfile(f):
        for line in open(f).read().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            v = np.array(t[1:], np.float32)
            c = int(float(t[0]))
            if task == "pose" and nkpt:
                cx, cy, bw, bh = v[:4]
                k = v[4:4 + nkpt * ndim].reshape(nkpt, ndim) if len(v) >= 4 + nkpt * ndim else np.zeros((nkpt, ndim), np.float32)
                vis = k[:, 2] if ndim == 3 else ((k[:, 0] > 0) | (k[:, 1] > 0)).astype(np.float32)
                kpts.append(np.stack([k[:, 0] * w, k[:, 1] * h, (vis > 0).astype(np.float32)], 1))
                b = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                poly = None
            elif len(v) >= 6:                       # a polygon (3 points or more)
                poly = (v[: len(v) // 2 * 2].reshape(-1, 2) * [w, h]).astype(np.float32)
                b = [poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()]
            else:
                cx, cy, bw, bh = v[:4]
                b = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                poly = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32)
            b = np.clip(np.array(b, np.float32), 0, [w, h, w, h])
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            cls.append(c)
            boxes.append(b)
            polys.append(poly)
    n = len(cls)
    return (np.array(cls, np.int64), np.array(boxes, np.float32).reshape(n, 4), polys,
            np.array(kpts, np.float32).reshape(n, nkpt, 3) if task == "pose" and nkpt else None)


def poly_masks(polys, w, h):
    import cv2
    m = np.zeros((len(polys), h, w), np.uint8)
    for i, p in enumerate(polys):
        if p is not None and len(p) >= 3:
            cv2.fillPoly(m[i], [np.round(p).astype(np.int32)], 1)
    return m


class YoloDataset:
    """Pictures and YOLO labels as torchvision detection targets (boxes, labels = class + 1, masks, keypoints)."""

    def __init__(self, files, task, nc, kpt_shape=None, flip_idx=None, train=False, proposals=False, cache_dir=None):
        self.files, self.task, self.nc, self.train = list(files), task, nc, train
        self.nkpt, self.ndim = (int(kpt_shape[0]), int(kpt_shape[1])) if kpt_shape else (0, 3)
        self.flip_idx = flip_idx if flip_idx is not None else (COCO_FLIP if self.nkpt == 17 else None)
        self.proposals, self.cache_dir = proposals, cache_dir

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import cv2
        import torch
        f = self.files[i]
        img = cv2.imread(f)
        if img is None:
            raise FileNotFoundError(f"cannot read picture {f}")
        h, w = img.shape[:2]
        cls, boxes, polys, kpts = read_labels(f, w, h, self.task, self.nkpt, self.ndim)
        props = cached_proposals(f, img, self.cache_dir) if self.proposals else None
        flip = self.train and random.random() < 0.5 and (self.task != "pose" or self.flip_idx is not None)
        if flip:
            img = img[:, ::-1]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            polys = [None if p is None else np.stack([w - p[:, 0], p[:, 1]], 1) for p in polys]
            if kpts is not None and len(kpts):
                kpts = kpts[:, self.flip_idx].copy()
                kpts[..., 0] = np.where(kpts[..., 2] > 0, w - kpts[..., 0], 0)
            if props is not None:
                props = props.copy()
                props[:, [0, 2]] = w - props[:, [2, 0]]
        t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).float().div_(255)
        tgt = {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(cls + 1)}
        if self.task == "segment":
            tgt["masks"] = torch.from_numpy(poly_masks(polys, w, h))
        if self.task == "pose":
            tgt["keypoints"] = torch.from_numpy(kpts if kpts is not None else np.zeros((0, max(1, self.nkpt), 3), np.float32))
        return t, tgt, (torch.from_numpy(props) if props is not None else None), f


def collate(batch):
    return tuple(zip(*batch))


# ------------------------------------------------------------------------------------------------ metrics (as Ultralytics)
IOUV = np.linspace(0.5, 0.95, 10)


def box_iou(a, b):
    """[n, 4], [m, 4] xyxy -> [n, m]."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    ab = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + ab[None] - inter + 1e-7)


def mask_iou(a, b):
    """[n, H*W], [m, H*W] binary float -> [n, m]."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None] - inter + 1e-7)


def kpt_iou(gt, pred, area, sigma):
    """Object keypoint similarity: gt [n, K, 3], pred [m, K, 2+], area [n] -> [n, m]."""
    if not len(gt) or not len(pred):
        return np.zeros((len(gt), len(pred)), np.float32)
    d = (gt[:, None, :, 0] - pred[None, :, :, 0]) ** 2 + (gt[:, None, :, 1] - pred[None, :, :, 1]) ** 2
    vis = gt[..., 2] != 0
    e = d / ((2 * sigma) ** 2 * (area[:, None, None] + 1e-7) * 2)
    return (np.exp(-e) * vis[:, None]).sum(-1) / (vis.sum(-1)[:, None] + 1e-7)


def match(pred_cls, true_cls, iou):
    """iou [n_true, n_pred] -> correct [n_pred, 10] at IoU 0.50:0.95 (Ultralytics' match_predictions)."""
    correct = np.zeros((len(pred_cls), len(IOUV)), bool)
    if not len(pred_cls) or not len(true_cls):
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    for i, thr in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1], i] = True
    return correct


def _smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def _ap(recall, precision):
    """Average precision of one class at one IoU. The installed Ultralytics' own function when there is one, so these models
    are scored exactly like the YOLO models of the same environment (Ultralytics changed it in 8.4: COCO's 101-point
    lookup instead of the trapezoid over the interpolated curve); else the 8.3 formula."""
    try:
        from ultralytics.utils.metrics import compute_ap
        return float(compute_ap(recall, precision)[0])
    except ImportError:
        pass
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(np.interp(x, mrec, mpre), x))


def ap_per_class(tp, conf, pred_cls, target_cls, eps=1e-16):
    """-> dict with mp, mr, map50, map, and per class p, r, ap50, ap, classes, counts."""
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    classes, nt = np.unique(target_cls, return_counts=True)
    nc = len(classes)
    x = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, tp.shape[1]))
    pc, rc = np.zeros((nc, 1000)), np.zeros((nc, 1000))
    for ci, c in enumerate(classes):
        k = pred_cls == c
        n_l, n_p = nt[ci], int(k.sum())
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[k]).cumsum(0)
        tpc = tp[k].cumsum(0)
        recall = tpc / (n_l + eps)
        rc[ci] = np.interp(-x, -conf[k], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        pc[ci] = np.interp(-x, -conf[k], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j] = _ap(recall[:, j], precision[:, j])
    f1 = 2 * pc * rc / (pc + rc + eps)
    j = int(_smooth(f1.mean(0), 0.1).argmax()) if nc else 0
    p, r = pc[:, j] if nc else np.zeros(0), rc[:, j] if nc else np.zeros(0)
    return {"mp": float(p.mean()) if nc else 0.0, "mr": float(r.mean()) if nc else 0.0,
            "map50": float(ap[:, 0].mean()) if nc else 0.0, "map": float(ap.mean()) if nc else 0.0,
            "p": p, "r": r, "ap50": ap[:, 0] if nc else np.zeros(0), "ap": ap.mean(1) if nc else np.zeros(0),
            "classes": classes.astype(int), "counts": nt}


class Evaluator:
    """Collects predictions and labels picture by picture; summary() gives Ultralytics-style metrics for boxes (B),
    masks (M) and keypoints (P)."""

    def __init__(self, task, nkpt=0):
        self.task, self.nkpt = task, nkpt
        self.kinds = ["B"] + (["M"] if task == "segment" else []) + (["P"] if task == "pose" else [])
        self.stats = {k: [] for k in self.kinds}
        self.conf, self.pcls, self.tcls = [], [], []
        self.images = 0
        self.sigma = OKS_SIGMA if nkpt == 17 else np.ones(max(1, nkpt)) / max(1, nkpt)

    def add(self, pred, target):
        """pred: dict of numpy arrays (boxes, scores, cls, [masks HxW float], [keypoints K x 3]); target: torchvision target
        (labels = class + 1)."""
        self.images += 1
        tb = target["boxes"].numpy()
        tc = target["labels"].numpy() - 1
        pb, ps, pc = pred["boxes"], pred["scores"], pred["cls"]
        self.conf.append(ps)
        self.pcls.append(pc)
        self.tcls.append(tc)
        self.stats["B"].append(match(pc, tc, box_iou(tb, pb)))
        if "M" in self.kinds:
            tm = target["masks"].numpy().astype(np.float32)
            pm = pred.get("masks")
            if pm is None or not len(pm) or not len(tm):
                self.stats["M"].append(np.zeros((len(pc), len(IOUV)), bool))
            else:
                h, w = tm.shape[1:]
                s = min(1.0, MASK_EVAL_SIDE / max(h, w))
                tm2 = _shrink(tm, s)
                pm2 = _to_size(pm.astype(np.float32), tm2.shape[1:])
                self.stats["M"].append(match(pc, tc, mask_iou(tm2.reshape(len(tm2), -1), pm2.reshape(len(pm2), -1))))
        if "P" in self.kinds:
            tk = target["keypoints"].numpy()
            pk = pred.get("keypoints")
            if pk is None or not len(pk) or not len(tk):
                self.stats["P"].append(np.zeros((len(pc), len(IOUV)), bool))
            else:
                area = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]) * 0.53
                self.stats["P"].append(match(pc, tc, kpt_iou(tk, pk, area, self.sigma)))

    def summary(self, names):
        conf = np.concatenate(self.conf) if self.conf else np.zeros(0)
        pcls = np.concatenate(self.pcls) if self.pcls else np.zeros(0, int)
        tcls = np.concatenate(self.tcls) if self.tcls else np.zeros(0, int)
        out = {"images": self.images, "instances": int(len(tcls))}
        for k in self.kinds:
            tp = np.concatenate(self.stats[k], 0) if self.stats[k] else np.zeros((0, len(IOUV)), bool)
            out[k] = ap_per_class(tp.astype(np.float64), conf, pcls, tcls)
        return out


def _shrink(m, s):
    if s >= 1:
        return (m > 0.5).astype(np.float32)
    import cv2
    h, w = m.shape[1:]
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return np.stack([cv2.resize(x, size, interpolation=cv2.INTER_LINEAR) for x in m]).__gt__(0.5).astype(np.float32) if len(m) else np.zeros((0, size[1], size[0]), np.float32)


MASK_EVAL_SIDE = 320      # masks are compared at this size (long side) in validation


def torch_index(keep, like):
    import torch
    return torch.as_tensor(np.nonzero(keep)[0], device=like.device, dtype=torch.long)


def _to_size(m, hw):
    """Probability masks -> binary masks of exactly hw (rows, cols)."""
    if not len(m):
        return np.zeros((0,) + tuple(hw), np.float32)
    if m.shape[1:] != tuple(hw):
        import cv2
        m = np.stack([cv2.resize(x, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR) for x in m])
    return (m > 0.5).astype(np.float32)


def to_numpy(out, labelmap, conf=0.0, classes=None, task="detect", with_masks=True):
    """One torchvision output -> numpy pred dict with AllYolo class ids (labels that are not classes dropped)."""
    lab = np.asarray(labelmap)
    lb = out["labels"].detach().cpu().numpy()
    sc = out["scores"].detach().float().cpu().numpy()
    cl = np.where(lb < len(lab), lab[np.clip(lb, 0, len(lab) - 1)], -1)
    keep = (cl >= 0) & (sc >= conf)
    if classes:
        keep &= np.isin(cl, list(classes))
    d = {"boxes": out["boxes"].detach().float().cpu().numpy()[keep], "scores": sc[keep], "cls": cl[keep], "idx": np.nonzero(keep)[0]}
    if task == "segment" and "masks" in out and with_masks:
        m = out["masks"][torch_index(keep, out["masks"])] if len(out["masks"]) else None
        if m is not None and len(m):
            H, W = m.shape[-2:]
            sc_ = min(1.0, MASK_EVAL_SIDE / max(H, W))       # scored at this size anyway: shrink on the GPU before copying
            if sc_ < 1:
                import torch.nn.functional as F
                m = F.interpolate(m.float(), size=(max(1, round(H * sc_)), max(1, round(W * sc_))), mode="bilinear", align_corners=False)
            d["masks"] = m[:, 0].detach().float().cpu().numpy()
        else:
            d["masks"] = np.zeros((0, 1, 1), np.float32)
    if task == "pose" and "keypoints" in out:
        k = out["keypoints"].detach().float().cpu().numpy()[keep]
        s = out.get("keypoints_scores")
        if s is not None and len(k):
            k = k.copy()
            k[..., 2] = 1.0 / (1.0 + np.exp(-s.detach().float().cpu().numpy()[keep]))
        d["keypoints"] = k
    return d


def mask_outlines_in_boxes(masks, idx, boxes, thr=0.5, pad=2):
    """Mask R-CNN gives each object a probability mask as large as the whole picture. Copying those to the CPU costs
    ~8 MB per object on a 1080p frame, so each one is cut to its box on the GPU first, thresholded there, and only that
    small piece is copied and traced. -> the largest outline of each object, in picture pixels (or None)."""
    import cv2
    H, W = masks.shape[-2:]
    out = []
    for j, b in zip(idx, boxes):
        x1, y1 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
        x2, y2 = min(W, int(np.ceil(b[2])) + pad), min(H, int(np.ceil(b[3])) + pad)
        if x2 - x1 < 2 or y2 - y1 < 2:
            out.append(None)
            continue
        crop = (masks[int(j), 0, y1:y2, x1:x2] > thr).to("cpu").numpy().astype(np.uint8)
        cs, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out.append(max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) + [x1, y1] if cs else None)
    return out


def fitness(m):
    """Ultralytics' fitness: 0.1 mAP50 + 0.9 mAP50-95, summed over boxes, masks and keypoints."""
    return sum(0.1 * m[k]["map50"] + 0.9 * m[k]["map"] for k in ("B", "M", "P") if k in m)


def fmt_secs(s):
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")



# ================================================================================================ image classification
# torchvision's ImageNet classifiers. A whole-picture model gives class probabilities; AllYolo passes its top 5 on as
# (cls, prob, 0, 0, w, h) so the rest of the app (files, replays) handles them like boxes, and draws them as a list.
CLASSIFIERS = {"alexnet", "googlenet", "inception_v3", "mobilenet_v2", "mobilenet_v3_small", "mobilenet_v3_large"}
for _p, _n in (("vgg", ["11", "13", "16", "19", "11_bn", "13_bn", "16_bn", "19_bn"]), ("resnet", ["18", "34", "50", "101", "152"]),
               ("densenet", ["121", "161", "169", "201"]), ("efficientnet_", [f"b{i}" for i in range(8)] + ["v2_s", "v2_m", "v2_l"]),
               ("regnet_y_", ["400mf", "800mf", "1_6gf", "3_2gf", "8gf", "16gf", "32gf"]), ("vit_", ["b_16", "b_32", "l_16", "l_32", "h_14"]),
               ("swin_", ["t", "s", "b", "v2_t", "v2_s", "v2_b"]), ("convnext_", ["tiny", "small", "base", "large"])):
    CLASSIFIERS.update(_p + x for x in _n)
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLS_RECIPE = {"vit": ("adamw", 1e-4, 0.05), "swin": ("adamw", 1e-4, 0.05), "convnext": ("adamw", 1e-4, 0.05)}


def is_classifier(arch):
    return str(arch) in CLASSIFIERS


def cls_recipe(arch):
    """(optimizer, learning rate for 64 pictures per batch, weight decay) for fine-tuning."""
    return CLS_RECIPE.get(str(arch).split("_")[0], ("sgd", 0.01, 1e-4))


def fixed_cls_size(arch, weights_meta=None):
    """ViT has position embeddings for one picture size only."""
    if str(arch).startswith("vit_"):
        return 518 if arch == "vit_h_14" else 224
    return None


def prep_of_weights(W):
    t = W.transforms()
    return {"crop": int(t.crop_size[0]), "resize": int(t.resize_size[0]), "mean": list(t.mean), "std": list(t.std),
            "interp": "bicubic" if "BICUBIC" in str(t.interpolation) else "bilinear"}


def prep_for(imgsz):
    s = int(imgsz)
    return {"crop": s, "resize": int(round(s / 0.875)), "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "interp": "bilinear"}


def replace_classifier(m, nc, old=1000):
    """New class layers for `nc` classes: every Linear layer that gives the `old` ImageNet classes (the main one and the
    auxiliary ones of GoogLeNet and Inception v3). -> their names."""
    import torch.nn as nn
    out = []
    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.Linear) and mod.out_features == old:
            parent = m
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            new = nn.Linear(mod.in_features, nc)
            setattr(parent, parts[-1], new)
            out.append(name)
    return out


def build_classifier(arch, nc=None, start="imagenet", log=print):
    """-> (model, names, prep). start: 'imagenet' (official weights; with nc, new class layers) or 'scratch'."""
    import torchvision.models as TM
    if arch not in CLASSIFIERS:
        raise ValueError(f"unknown classification model '{arch}'")
    W = TM.get_model_weights(arch).DEFAULT
    if nc is None:
        m = TM.get_model(arch, weights=W)
        return m, dict(enumerate(W.meta["categories"])), prep_of_weights(W)
    if start in ("imagenet", "coco"):
        m = TM.get_model(arch, weights=W)
        n = replace_classifier(m, nc)
        log(f"Started from the ImageNet weights of {arch} ({W.name}); new class layer{'s' if len(n) != 1 else ''} for {nc} classes: {', '.join(n)}")
    else:
        kw = {"num_classes": nc}
        if arch in ("googlenet", "inception_v3"):
            kw.update(aux_logits=True, init_weights=True)
        m = TM.get_model(arch, weights=None, **kw)
    return m, {i: str(i) for i in range(nc)}, prep_of_weights(W)


def load_classifier(weights, arch, log=print):
    """-> (model, names, prep, meta) for the official ImageNet weights (weights None / 'imagenet') or an AllYolo checkpoint."""
    import torch
    w = str(weights or "")
    if w and w not in ("imagenet", "coco", "official") and Path(w).is_file():
        d = torch.load(w, map_location="cpu", weights_only=False)
        if not (isinstance(d, dict) and d.get("allyolo") == "torchvision"):
            raise ValueError(f"{Path(w).name} is not a torchvision model trained by AllYolo")
        a = d.get("arch") or arch
        m, _, _ = build_classifier(a, nc=int(d["nc"]), start="scratch", log=log)
        load_weights(m, d["state_dict"])
        names = dict(enumerate(d.get("names") or [str(i) for i in range(int(d["nc"]))]))
        return m, names, d.get("prep") or prep_for(d.get("imgsz") or 224), {"arch": a, "task": "classify"}
    if w and w not in ("imagenet", "coco", "official"):
        raise FileNotFoundError(w)
    m, names, prep = build_classifier(arch, log=log)
    return m, names, prep, {"arch": arch, "task": "classify"}


def cls_transform(img_rgb_uint8_chw, prep):
    """uint8 C x H x W (RGB) tensor -> the normalised crop the classifier expects (resize short side, center crop)."""
    import torch
    import torchvision.transforms.functional as F
    from torchvision.transforms import InterpolationMode
    mode = InterpolationMode.BICUBIC if prep.get("interp") == "bicubic" else InterpolationMode.BILINEAR
    x = F.resize(img_rgb_uint8_chw, [int(prep["resize"])], interpolation=mode, antialias=True)
    x = F.center_crop(x, [int(prep["crop"])] * 2)
    x = x.to(torch.float32).div_(255)
    return F.normalize(x, prep["mean"], prep["std"])


def logits_of(out):
    """GoogLeNet / Inception v3 return (logits, aux...) while training."""
    return out.logits if hasattr(out, "logits") else out


def cls_loss(out, y, ce):
    if hasattr(out, "aux_logits1"):            # GoogLeNet: two auxiliary classifiers, weight 0.3 each (paper)
        return ce(out.logits, y) + 0.3 * (ce(out.aux_logits1, y) + ce(out.aux_logits2, y))
    if hasattr(out, "aux_logits") and out.aux_logits is not None:   # Inception v3: one, weight 0.4
        return ce(out.logits, y) + 0.4 * ce(out.aux_logits, y)
    return ce(out, y)


def cls_dataset_dirs(data):
    """A classification dataset: a folder with train/ and val/ (or valid/, test/), one sub-folder per class, or the name of
    an Ultralytics example (mnist160, imagenette160, ...), downloaded by Ultralytics. -> {train, val, test, names}."""
    p = Path(str(data)).expanduser()
    if not p.is_dir():
        try:
            from ultralytics.data.utils import check_cls_dataset
            d = check_cls_dataset(str(data))
            p = Path(d["train"]).parent
        except ImportError:
            raise FileNotFoundError(f"classification dataset '{data}' not found")
    tr = p / "train"
    if not tr.is_dir():
        raise ValueError(f"{p} has no train/ folder (classification datasets: train/<class>/*.jpg, val/<class>/*.jpg)")
    names = sorted(x.name for x in tr.iterdir() if x.is_dir())
    val = next((p / k for k in ("val", "valid", "validation", "test") if (p / k).is_dir()), None)
    test = p / "test" if (p / "test").is_dir() else None
    return {"root": str(p), "train": str(tr), "val": str(val) if val else None, "test": str(test) if test else None, "names": names}


def cls_samples(folder, names):
    """(path, class index) for every picture of a split; classes that are not in `names` are skipped."""
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for c in sorted(Path(folder).iterdir()):
        if c.is_dir() and c.name in idx:
            out += [(str(f), idx[c.name]) for f in sorted(c.rglob("*")) if f.suffix.lower() in IMG_EXT]
    return out


class ClsDataset:
    def __init__(self, samples, prep, train=False):
        self.samples, self.prep, self.train = samples, prep, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import torch
        import torchvision.transforms.functional as F
        from torchvision.io import ImageReadMode, decode_image, read_file
        f, y = self.samples[i]
        try:
            x = decode_image(read_file(f), mode=ImageReadMode.RGB)
        except Exception:  # noqa
            import cv2
            im = cv2.imread(f)
            if im is None:
                raise FileNotFoundError(f"cannot read picture {f}")
            x = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)))
        if self.train:                         # random crop of 35-100 % of the picture, random flip (Ultralytics' defaults)
            import torchvision.transforms as T
            s = int(self.prep["crop"])
            i0, j0, h, w = T.RandomResizedCrop.get_params(x, scale=(0.35, 1.0), ratio=(3 / 4, 4 / 3))
            x = F.resized_crop(x, i0, j0, h, w, [s, s], antialias=True)
            if random.random() < 0.5:
                x = F.hflip(x)
            x = F.normalize(x.to(torch.float32).div_(255), self.prep["mean"], self.prep["std"])
        else:
            x = cls_transform(x, self.prep)
        return x, y


# ------------------------------------------------------------------------------------------------ ImageNet class folders
def imagenet_wnids():
    """The 1000 ImageNet-1k WordNet ids in class order (sorted; class 0 = n01440764 tench)."""
    return (Path(__file__).with_name("imagenet_wnids.txt")).read_text().split()


def wnid_samples(folder, nc_model):
    """A folder of ImageNet class folders (n01440764/ ...), also a subset such as Imagenette, for a model with the 1000
    ImageNet classes: (picture, ImageNet class index) for every picture. None when the folders are not ImageNet ids."""
    folder = Path(folder)
    subs = [d for d in sorted(folder.iterdir()) if d.is_dir()]
    if nc_model != 1000 or not subs or not all(len(d.name) == 9 and d.name[0] == "n" and d.name[1:].isdigit() for d in subs):
        return None
    idx = {w: i for i, w in enumerate(imagenet_wnids())}
    out = []
    for d in subs:
        if d.name in idx:
            out += [(str(f), idx[d.name]) for f in sorted(d.rglob("*")) if f.suffix.lower() in IMG_EXT]
    return out
