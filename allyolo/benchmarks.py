"""
Benchmark datasets and benchmarks.

Datasets: the well-known sets the published numbers are measured on (COCO, ImageNet, Pascal VOC ...), downloaded and
converted to the YOLO layout under <AllYolo>/datasets/benchmarks/. Three ways:
  coco-val   COCO val2017 only (boxes, masks or keypoints): Ultralytics' label archive + the 5,000 COCO pictures (1 GB)
             instead of the whole 27 GB of COCO.
  voc        Pascal VOC 2007 from the original archives (the copies Ultralytics mirrors on GitHub), with the XML boxes
             converted to YOLO labels here: no Ultralytics environment needed.
  zip        the classification archives Ultralytics publishes (CIFAR, MNIST, Imagenette, Caltech ...).
  ultralytics  Ultralytics' own dataset recipe (cfg/datasets/<name>.yaml, its download and conversion code), run in the
             Ultralytics environment with the dataset folder set here; nothing is pip-installed into it (YOLO_AUTOINSTALL off).
  import     sets you must download yourself after accepting their terms (ImageNet-1k, xView): AllYolo unpacks and sorts
             the archive you downloaded.
Each finished dataset gets a .allyolo-dataset.json marker.

Benchmarks: one dataset, several models, each validated in turn with `allyolo val` (own run folder), the results gathered
in runs/benchmarks/<id>/summary.json next to the published figures (model_stats.yaml).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
COCO_VAL_IMAGES = "http://images.cocodataset.org/zips/val2017.zip"
VALPREP = "https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh"
MARK = ".allyolo-dataset.json"

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
          "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
          "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
          "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
          "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
          "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# id, title, group, task, pictures, classes, download GB, how, source, note
_D = [
    ("coco-val2017", "COCO val2017", "COCO", "detect", "5,000", 80, 0.86, "coco-val", "coco2017labels",
     "The standard detection benchmark: the published COCO mAP of every detector is measured on these 5,000 pictures."),
    ("coco-seg-val2017", "COCO val2017 masks", "COCO", "segment", "5,000", 80, 1.0, "coco-val", "coco2017labels-segments",
     "The same 5,000 pictures with the outline of every object: the published mask mAP."),
    ("coco-pose-val2017", "COCO val2017 keypoints", "COCO", "pose", "2,346", 1, 0.85, "coco-val", "coco2017labels-pose",
     "The val2017 pictures with people, with 17 body keypoints each: the published pose mAP."),
    ("coco128", "COCO128", "COCO", "detect", "128", 80, 0.007, "ultralytics", "coco128.yaml",
     "The first 128 training pictures of COCO: a quick check that a model and the pipeline work."),
    ("coco128-seg", "COCO128 masks", "COCO", "segment", "128", 80, 0.007, "ultralytics", "coco128-seg.yaml",
     "COCO128 with outlines."),
    ("coco", "COCO 2017 complete", "COCO", "detect", "164,000", 80, 27.0, "ultralytics", "coco.yaml",
     "train2017 (118k), val2017 (5k) and test-dev (41k pictures, no labels) with outlines: for training on COCO. Needs about 50 GB free."),
    ("coco-pose", "COCO 2017 keypoints complete", "COCO", "pose", "58,945", 1, 20.0, "ultralytics", "coco-pose.yaml",
     "Every COCO picture with people, train and val, with keypoints."),
    ("lvis", "LVIS v1", "COCO", "segment", "164,000", 1203, 20.0, "ultralytics", "lvis.yaml",
     "The COCO pictures relabelled with 1,203 classes, many of them rare: a long-tail benchmark."),
    ("imagenet-val", "ImageNet-1k val", "ImageNet", "classify", "50,000", 1000, 6.4, "import", "val",
     "The published top-1 / top-5 of every classifier are measured on these 50,000 pictures. ImageNet is shared only after you "
     "accept its terms: download ILSVRC2012_img_val.tar yourself, then let AllYolo sort it into class folders."),
    ("imagenet", "ImageNet-1k train + val", "ImageNet", "classify", "1,331,167", 1000, 145.0, "import", "train",
     "For training classifiers from scratch. Download ILSVRC2012_img_train.tar (138 GB) and the val tar yourself; AllYolo unpacks them."),
    ("imagenette", "Imagenette", "ImageNet", "classify", "13,394", 10, 1.56, "zip", "imagenette",
     "10 easy ImageNet classes (tench, English springer, cassette player ...) at full size. ImageNet models are scored on their "
     "1000 classes, so the numbers compare with ImageNet."),
    ("imagenette320", "Imagenette 320", "ImageNet", "classify", "13,394", 10, 0.35, "zip", "imagenette320", "Imagenette, shorter side 320 px."),
    ("imagenette160", "Imagenette 160", "ImageNet", "classify", "13,394", 10, 0.11, "zip", "imagenette160", "Imagenette, shorter side 160 px."),
    ("imagewoof", "Imagewoof", "ImageNet", "classify", "12,954", 10, 1.35, "zip", "imagewoof",
     "10 dog breeds of ImageNet that look alike: a hard subset."),
    ("imagewoof320", "Imagewoof 320", "ImageNet", "classify", "12,954", 10, 0.33, "zip", "imagewoof320", "Imagewoof, shorter side 320 px."),
    ("imagewoof160", "Imagewoof 160", "ImageNet", "classify", "12,954", 10, 0.10, "zip", "imagewoof160", "Imagewoof, shorter side 160 px."),
    ("imagenet10", "ImageNet10", "ImageNet", "classify", "20", 10, 0.001, "zip", "imagenet10", "One or two ImageNet pictures for 10 classes: a smoke test."),
    ("voc2007-test", "Pascal VOC 2007 test", "Pascal VOC", "detect", "4,952", 20, 0.44, "voc", "test",
     "The pictures the published Pascal VOC mAP (mAP@0.5, 20 classes) is measured on. Free, no registration. Boxes marked "
     "difficult are left out, as in the VOC evaluation and in Ultralytics' VOC recipe."),
    ("voc2007", "Pascal VOC 2007 trainval + test", "Pascal VOC", "detect", "9,963", 20, 0.88, "voc", "trainval+test",
     "A small detection set to train on: 5,011 trainval pictures (train) and the 4,952 test pictures (val). Free, no registration."),
    ("voc", "Pascal VOC 2007 + 2012", "Pascal VOC", "detect", "21,503", 20, 2.8, "ultralytics", "VOC.yaml",
     "The classic benchmark before COCO (R-CNN, SSD and YOLOv1 were first measured on it): trainval 2007 + 2012 to train on, "
     "test 2007 to validate. Free, no registration."),
    ("visdrone", "VisDrone2019-DET", "Other detection", "detect", "8,629", 10, 2.3, "ultralytics", "VisDrone.yaml",
     "Drone pictures, crowded with very small people and vehicles."),
    ("sku-110k", "SKU-110K", "Other detection", "detect", "11,762", 1, 13.6, "ultralytics", "SKU-110K.yaml",
     "Supermarket shelves: about 150 densely packed products per picture."),
    ("globalwheat", "Global Wheat 2020", "Other detection", "detect", "4,700", 1, 7.0, "ultralytics", "GlobalWheat2020.yaml",
     "Wheat heads in field photos from several countries."),
    ("argoverse", "Argoverse-HD", "Other detection", "detect", "66,954", 8, 31.5, "ultralytics", "Argoverse.yaml",
     "Driving video frames (cars, people, bikes, signs). The download is the Argoverse team's; their link may have moved."),
    ("objects365", "Objects365", "Other detection", "detect", "1,742,292", 365, 712.0, "ultralytics", "Objects365.yaml",
     "365 everyday classes, 1.7 million pictures: about 712 GB. Needs the faster-coco-eval package in the Ultralytics environment."),
    ("open-images-v7", "Open Images V7", "Other detection", "detect", "1,743,042", 601, 561.0, "ultralytics", "open-images-v7.yaml",
     "Google's 601 classes, 1.7 million training pictures: about 561 GB. Ultralytics fetches it with the fiftyone package, which "
     "must be installed in the Ultralytics environment first (pip install fiftyone)."),
    ("xview", "xView", "Other detection", "detect", "846", 60, 20.0, "ultralytics", "xView.yaml",
     "Satellite pictures, 60 classes. Register at xviewdataset.org, download train_images.zip, val_images.zip and xView_train.geojson "
     "into the dataset folder AllYolo shows, then press Prepare: Ultralytics converts them."),
    ("cifar10", "CIFAR-10", "Small classification", "classify", "60,000", 10, 0.15, "zip", "cifar10", "32×32 pictures of 10 classes (plane, car, bird, cat ...)."),
    ("cifar100", "CIFAR-100", "Small classification", "classify", "60,000", 100, 0.18, "zip", "cifar100", "32×32 pictures of 100 classes."),
    ("mnist", "MNIST", "Small classification", "classify", "70,000", 10, 0.03, "zip", "mnist", "Handwritten digits, 28×28."),
    ("fashion-mnist", "Fashion-MNIST", "Small classification", "classify", "70,000", 10, 0.05, "zip", "fashion-mnist", "Clothes in 10 classes, 28×28."),
    ("caltech101", "Caltech-101", "Small classification", "classify", "9,146", 101, 0.14, "zip", "caltech101", "101 object classes and a background class."),
    ("caltech256", "Caltech-256", "Small classification", "classify", "30,607", 257, 1.14, "zip", "caltech256", "256 object classes and a clutter class."),
    ("mnist160", "MNIST160", "Small classification", "classify", "160", 10, 0.001, "zip", "mnist160", "16 digits per class: a smoke test."),
]
DATASETS = [dict(zip(("id", "title", "group", "task", "images", "classes", "gb", "how", "src", "note"), d)) for d in _D]
BY_ID = {d["id"]: d for d in DATASETS}

# More about each set, for its Details window: who made it, the splits, what is reported on it, its terms and website.
_C = "https://cocodataset.org"
_COCO = dict(by="Microsoft COCO (Lin et al.)", site=_C, size="about 640 × 480",
             terms="Labels CC BY 4.0; the pictures are Flickr photos under their own licences (COCO terms of use)")
_VOC = dict(by="PASCAL VOC (Everingham et al.)", site="http://host.robots.ox.ac.uk/pascal/VOC/", size="about 500 × 375",
            terms="Flickr photos under their own licences; for research (the VOC terms)")
_INET = dict(by="ImageNet / ILSVRC 2012 (Deng, Russakovsky et al.)", site="https://image-net.org",
             terms="Non-commercial research and teaching only, after accepting the ImageNet terms")
_FAST = dict(by="fast.ai (Jeremy Howard), 2019", site="https://github.com/fastai/imagenette",
             terms="Apache-2.0 (the repository); the pictures come from ImageNet", metric="top-1 accuracy")
_MORE = {
    "coco-val2017": dict(_COCO, year=2017, splits="val2017: 5,000 pictures", metric="box mAP@0.5:0.95 (also mAP@0.5 and per object size)"),
    "coco-seg-val2017": dict(_COCO, year=2017, splits="val2017: 5,000 pictures", metric="mask mAP@0.5:0.95"),
    "coco-pose-val2017": dict(_COCO, year=2017, splits="val2017: the 2,346 pictures with people", metric="keypoint mAP@0.5:0.95 (OKS)",
                              classes_note="person, with 17 keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)"),
    "coco128": dict(_COCO, year=2017, splits="train = val: the same 128 pictures", metric="none: a smoke test, not a benchmark"),
    "coco128-seg": dict(_COCO, year=2017, splits="train = val: the same 128 pictures", metric="none: a smoke test, not a benchmark"),
    "coco": dict(_COCO, year=2017, splits="train2017 118,287 · val2017 5,000 · test-dev2017 20,288 (no labels: scored on the COCO server)",
                 metric="box and mask mAP@0.5:0.95 on val2017"),
    "coco-pose": dict(_COCO, year=2017, splits="train2017 56,599 · val2017 2,346 (pictures with people)", metric="keypoint mAP@0.5:0.95 (OKS)",
                      classes_note="person, with 17 keypoints"),
    "lvis": dict(by="Facebook AI Research (Gupta et al.)", year=2019, site="https://www.lvisdataset.org", size="about 640 × 480 (COCO pictures)",
                 splits="train 100,170 · val 19,809", metric="mask AP, also split into rare, common and frequent classes (APr, APc, APf)",
                 terms="Labels CC BY 4.0; the pictures are COCO's", classes_note="1,203 classes, most of them rare"),
    "imagenet-val": dict(_INET, year=2012, splits="val: 50,000 pictures, 50 per class", metric="top-1 and top-5 accuracy",
                         size="varied, about 400 × 350 on average", classes_note="1,000 classes (WordNet synsets): animals, objects, food ..."),
    "imagenet": dict(_INET, year=2012, splits="train 1,281,167 · val 50,000", metric="top-1 and top-5 accuracy on val",
                     size="varied, about 400 × 350 on average", classes_note="1,000 classes (WordNet synsets)"),
    "imagenette": dict(_FAST, year=2019, splits="train 9,469 · val 3,925", size="full size"),
    "imagenette320": dict(_FAST, year=2019, splits="train 9,469 · val 3,925", size="shorter side 320 px"),
    "imagenette160": dict(_FAST, year=2019, splits="train 9,469 · val 3,925", size="shorter side 160 px"),
    "imagewoof": dict(_FAST, year=2019, splits="train 9,025 · val 3,929", size="full size"),
    "imagewoof320": dict(_FAST, year=2019, splits="train 9,025 · val 3,929", size="shorter side 320 px"),
    "imagewoof160": dict(_FAST, year=2019, splits="train 9,025 · val 3,929", size="shorter side 160 px"),
    "imagenet10": dict(by="Ultralytics, from ImageNet", site="https://docs.ultralytics.com/datasets/classify/imagenet10/",
                       splits="one picture per class in train and in val", metric="none: a smoke test, not a benchmark", terms="the ImageNet terms"),
    "voc2007-test": dict(_VOC, year=2007, splits="test 4,952 pictures, 12,032 boxes (difficult ones left out)",
                         metric="mAP@0.5 (AllYolo also shows mAP@0.5:0.95)"),
    "voc2007": dict(_VOC, year=2007, splits="train: trainval 5,011 pictures, 12,608 boxes · val: test 4,952 pictures, 12,032 boxes",
                    metric="mAP@0.5 on test 2007"),
    "voc": dict(_VOC, year=2012, splits="train: trainval 2007 + 2012, 16,551 pictures · val: test 2007, 4,952 pictures",
                metric="mAP@0.5 on test 2007"),
    "visdrone": dict(by="AISKYEYE, Tianjin University (Zhu et al.)", year=2019, site="https://github.com/VisDrone/VisDrone-Dataset",
                     splits="train 6,471 · val 548 · test-dev 1,610", size="up to 2000 × 1500", metric="mAP@0.5:0.95",
                     terms="Academic research only (the VisDrone terms)"),
    "sku-110k": dict(by="Trax Retail (Goldman et al., CVPR 2019)", year=2019, site="https://github.com/eg4000/SKU110K_CVPR19",
                     splits="train 8,219 · val 588 · test 2,936", metric="mAP@0.5:0.95", terms="Academic, non-commercial use"),
    "globalwheat": dict(by="Global Wheat consortium: 9 institutes, 7 countries (David et al.)", year=2020, site="https://www.global-wheat.com",
                        splits="train 3,422 (Europe, Canada) · val 748 (ETH Zürich, also in train) · test 1,276 (Australia, Japan, China)",
                        size="1024 × 1024", metric="mAP@0.5:0.95"),
    "argoverse": dict(by="Argo AI and CMU (Li et al., streaming perception)", year=2020, site="https://www.cs.cmu.edu/~mengtial/proj/streaming/",
                      splits="train 39,384 · val 15,062 · test 12,508", size="1920 × 1200", metric="mAP@0.5:0.95", terms="CC BY-NC-SA 4.0"),
    "objects365": dict(by="Megvii (Shao et al., ICCV 2019)", year=2019, site="https://www.objects365.org",
                       splits="train 1,742,289 · val 80,000", metric="mAP@0.5:0.95", classes_note="365 everyday classes"),
    "open-images-v7": dict(by="Google", year=2022, site="https://storage.googleapis.com/openimages/web/index.html",
                           splits="train 1,743,042 · val 41,620 · test 125,436", metric="mAP@0.5 (the Open Images metric)",
                           terms="Labels CC BY 4.0; the pictures are listed as CC BY 2.0", classes_note="601 box classes"),
    "xview": dict(by="DIUx (Lam et al.)", year=2018, site="https://xviewdataset.org", size="about 3000 × 3000, 0.3 m per pixel",
                  splits="train 846 pictures, split 90 / 10 into train and val by Ultralytics", metric="mAP@0.5", terms="CC BY-NC-SA 4.0",
                  classes_note="60 classes: vehicles, aircraft, ships, buildings ..."),
    "cifar10": dict(by="Krizhevsky, Nair and Hinton, University of Toronto", year=2009, site="https://www.cs.toronto.edu/~kriz/cifar.html",
                    splits="train 50,000 · test 10,000", size="32 × 32", metric="top-1 accuracy"),
    "cifar100": dict(by="Krizhevsky, Nair and Hinton, University of Toronto", year=2009, site="https://www.cs.toronto.edu/~kriz/cifar.html",
                     splits="train 50,000 · test 10,000", size="32 × 32", metric="top-1 accuracy", classes_note="100 classes in 20 groups"),
    "mnist": dict(by="LeCun, Cortes and Burges", year=1998, site="https://yann.lecun.com/exdb/mnist/", splits="train 60,000 · test 10,000",
                  size="28 × 28, grey", metric="top-1 accuracy"),
    "fashion-mnist": dict(by="Zalando Research (Xiao et al.)", year=2017, site="https://github.com/zalandoresearch/fashion-mnist",
                          splits="train 60,000 · test 10,000", size="28 × 28, grey", metric="top-1 accuracy", terms="MIT"),
    "caltech101": dict(by="Fei-Fei, Fergus and Perona, Caltech", year=2003,
                       size="about 300 × 200", metric="top-1 accuracy"),
    "caltech256": dict(by="Griffin, Holub and Perona, Caltech", year=2007,
                       metric="top-1 accuracy"),
    "mnist160": dict(by="Ultralytics, from MNIST", site="https://docs.ultralytics.com/datasets/classify/mnist/", size="28 × 28, grey",
                     metric="none: a smoke test, not a benchmark"),
}
_NAMES = {
    "imagenette": ["tench", "English springer", "cassette player", "chain saw", "church", "French horn", "garbage truck", "gas pump",
                   "golf ball", "parachute"],
    "imagewoof": ["Australian terrier", "Border terrier", "Samoyed", "Beagle", "Shih-Tzu", "English foxhound", "Rhodesian ridgeback",
                  "Dingo", "Golden retriever", "Old English sheepdog"],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "mnist": [str(i) for i in range(10)],
    "fashion-mnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    "visdrone": ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
    "argoverse": ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light", "stop_sign"],
    "sku-110k": ["object"], "globalwheat": ["wheat_head"],
}
_FROM = {"coco-val": "Ultralytics' label archive (GitHub) and images.cocodataset.org",
         "voc": "the original VOC 2007 archives, from Ultralytics' GitHub mirror",
         "zip": "the archive Ultralytics publishes on GitHub",
         "import": "you: the archive you downloaded after accepting the terms"}


def details(d):
    """The Details window of one set: _MORE, its class names and where the download comes from."""
    m = dict(_MORE.get(d["id"], {}))
    names = (COCO80 if d["id"].startswith("coco") and d["task"] != "pose" else
             VOC20 if d["group"] == "Pascal VOC" else
             _NAMES.get(d["id"]) or _NAMES.get(re.sub(r"\d+$", "", d["id"])))
    if names:
        m["names"] = names
    m["source"] = _FROM.get(d["how"]) or f"Ultralytics' recipe {d['src']} (its own download and conversion)"
    return m
GROUPS = ["COCO", "Pascal VOC", "ImageNet", "Other detection", "Small classification"]


def root(cfg):
    return Path(cfg.root) / "datasets" / "benchmarks"


def folder(cfg, d):
    """Where a dataset lives. Ultralytics' recipes name their own folder (VOC, VisDrone ...)."""
    if d["how"] == "ultralytics":
        return root(cfg) / {"coco.yaml": "coco", "coco-pose.yaml": "coco-pose", "VOC.yaml": "VOC", "VisDrone.yaml": "VisDrone",
                            "SKU-110K.yaml": "SKU-110K", "GlobalWheat2020.yaml": "GlobalWheat2020", "Argoverse.yaml": "Argoverse",
                            "Objects365.yaml": "Objects365", "open-images-v7.yaml": "open-images-v7", "xView.yaml": "xView",
                            "lvis.yaml": "lvis", "coco128.yaml": "coco128", "coco128-seg.yaml": "coco128-seg"}.get(d["src"], d["id"])
    if d["id"] == "imagenet-val" or d["id"] == "imagenet":
        return root(cfg) / "imagenet"
    return root(cfg) / d["id"]


def ref_of(cfg, d):
    """What `--data` gets: the data.yaml (detection) or the folder (classification)."""
    f = folder(cfg, d)
    if d["task"] == "classify":
        return f
    if d["how"] == "ultralytics":
        return root(cfg) / f"{f.name}.yaml"
    return f / "data.yaml"


def marker(cfg, d):
    m = folder(cfg, d) / MARK
    try:
        info = json.loads(m.read_text())
    except (OSError, ValueError):
        return None
    if d["id"] == "imagenet" and "train" not in info.get("parts", []):
        return None
    if d["id"] == "imagenet-val" and "val" not in info.get("parts", []):
        return None
    return info


def status(cfg):
    out = []
    free = None
    try:
        r = root(cfg)
        r.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(r).free / 1e9
    except OSError:
        pass
    for d in DATASETS:
        m = marker(cfg, d)
        out.append(dict(d, more=details(d), ready=bool(m), ref=str(ref_of(cfg, d)), folder=str(folder(cfg, d)), info=m,
                        partial=not m and folder(cfg, d).exists()))
    return {"datasets": out, "groups": GROUPS, "root": str(root(cfg)), "free_gb": round(free, 1) if free is not None else None}


# --------------------------------------------------------------------------------------------- progress protocol
_last = [0.0]


def progress(frac, text, force=False):
    """One line the web job reads: '@@progress 0.4213 Downloading val2017.zip: 340 of 815 MB'."""
    now = time.time()
    if force or now - _last[0] > 0.5:
        _last[0] = now
        print(f"@@progress {max(0.0, min(1.0, frac)):.4f} {text}", flush=True)


def _mb(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def fetch(url, dest, label=None):
    """Download with resume (.part) and progress lines."""
    import urllib.request
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "AllYolo", **({"Range": f"bytes={have}-"} if have else {})})
    label = label or dest.name
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:          # the server does not resume: start again
            have = 0
        total = int(r.headers.get("Content-Length") or 0) + have
        done = have
        t0 = time.time()
        with open(part, "ab" if have else "wb") as fh:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                fh.write(b)
                done += len(b)
                rate = (done - have) / max(1e-3, time.time() - t0)
                progress(done / total if total else 0.0,
                         f"Downloading {label}: {_mb(done)}" + (f" of {_mb(total)}" if total else "") + f", {_mb(rate)}/s")
    part.replace(dest)
    progress(1.0, f"Downloaded {label}", force=True)
    return dest


def unzip(zf, dest, strip=None, keep=None, label=None):
    """Extract a zip; `strip`: a leading folder to drop; `keep(name)`: which members to extract."""
    dest = Path(dest)
    with zipfile.ZipFile(zf) as z:
        names = [n for n in z.namelist() if keep is None or keep(n)]
        for i, n in enumerate(names):
            rel = n[len(strip) + 1:] if strip and n.startswith(strip + "/") else n
            if not rel or rel.endswith("/"):
                continue
            out = dest / rel
            if not str(out.resolve()).startswith(str(dest.resolve())):
                continue                       # no path tricks
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(out, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)
            if i % 200 == 0:
                progress(i / max(1, len(names)), f"Unpacking {label or Path(zf).name}: {i:,} of {len(names):,} files")
    progress(1.0, f"Unpacked {label or Path(zf).name}", force=True)


def untar(tf, dest, label=None):
    import tarfile
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    size = Path(tf).stat().st_size
    with open(tf, "rb") as raw, tarfile.open(fileobj=raw, mode="r|*") as t:
        for i, m in enumerate(t):
            if not m.isfile():
                continue
            name = os.path.normpath(m.name).lstrip("/")
            if name.startswith(".."):
                continue
            out = dest / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as src, open(out, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)
            if i % 500 == 0:
                progress(raw.tell() / max(1, size), f"Unpacking {label or Path(tf).name}: {i:,} files, {_mb(raw.tell())} of {_mb(size)}")
    progress(1.0, f"Unpacked {label or Path(tf).name}", force=True)


def count_images(p):
    ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sum(1 for f in Path(p).rglob("*") if f.suffix.lower() in ext)


def write_marker(cfg, d, **extra):
    f = folder(cfg, d)
    m = f / MARK
    try:
        old = json.loads(m.read_text())
    except (OSError, ValueError):
        old = {}
    parts = sorted(set(old.get("parts", [])) | set(extra.pop("parts", [])))
    info = dict(old, id=d["id"], title=d["title"], task=d["task"], ref=str(ref_of(cfg, d)), date=time.strftime("%Y-%m-%d %H:%M"), parts=parts, **extra)
    f.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps(info, indent=1))
    return info


# --------------------------------------------------------------------------------------------- the ways to get a dataset
def get_coco_val(cfg, d):
    f = folder(cfg, d)
    tmp = root(cfg) / "_downloads"
    labels = fetch(f"{ASSETS}/{d['src']}.zip", tmp / f"{d['src']}.zip")
    with zipfile.ZipFile(labels) as z:
        top = z.namelist()[0].split("/")[0]
    # only the val2017 part of the labels (the archive also holds the 118k train labels)
    unzip(labels, f, strip=top, keep=lambda n: "val2017" in n, label="the labels")
    imgs = fetch(COCO_VAL_IMAGES, tmp / "val2017.zip", "val2017.zip (5,000 COCO pictures)")
    if not (f / "images" / "val2017").is_dir() or count_images(f / "images" / "val2017") < 5000:
        unzip(imgs, f / "images", label="val2017.zip")
    y = {"path": str(f), "train": "val2017.txt", "val": "val2017.txt"}
    if d["task"] == "pose":
        y.update(kpt_shape=[17, 3], flip_idx=COCO_FLIP, names={0: "person"})
    else:
        y["names"] = dict(enumerate(COCO80))
    import yaml
    (f / "data.yaml").write_text("# COCO val2017 only (benchmark): train points at the val pictures too\n" + yaml.safe_dump(y, sort_keys=False))
    n = len((f / "val2017.txt").read_text().split())
    write_marker(cfg, d, images=n, parts=["val"])
    labels.unlink(missing_ok=True)
    print(f"Ready: {n} pictures in {f}", flush=True)


VOC20 = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
         "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
VOC_ARCHIVES = {"trainval": "VOCtrainval_06-Nov-2007", "test": "VOCtest_06-Nov-2007"}


def voc_labels(xml_text):
    """YOLO label lines of one VOC annotation (class x y w h, normalized); objects marked difficult are left out."""
    import xml.etree.ElementTree as ET
    root_ = ET.fromstring(xml_text)
    size = root_.find("size")
    w, h = float(size.find("width").text), float(size.find("height").text)
    out = []
    for obj in root_.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in VOC20 or (obj.findtext("difficult") or "0").strip() == "1":
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        # VOC boxes are 1-based pixel indices, both corners inside the box
        x1, y1 = max(0.0, x1 - 1), max(0.0, y1 - 1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1 or w <= 0 or h <= 0:
            continue
        out.append(f"{VOC20.index(name)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out


def get_voc(cfg, d):
    """Pascal VOC 2007 parts (src: "test" or "trainval+test") -> images/<part>2007, labels/<part>2007, data.yaml."""
    f = folder(cfg, d)
    tmp = root(cfg) / "_downloads"
    parts = d["src"].split("+")
    n_img = {}
    for part in parts:
        name = VOC_ARCHIVES[part]
        z = fetch(f"{ASSETS}/{name}.zip", tmp / f"{name}.zip", f"{name}.zip")
        img_dir, lab_dir = f / "images" / f"{part}2007", f / "labels" / f"{part}2007"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zz:
            members = zz.namelist()
            listing = next(m for m in members if m.endswith(f"VOC2007/ImageSets/Main/{part}.txt"))
            ids = zz.read(listing).decode().split()
            by_name = {m.rsplit("/", 1)[1]: m for m in members if "VOC2007/JPEGImages/" in m or "VOC2007/Annotations/" in m}
            for i, iid in enumerate(ids):
                jpg, xml = by_name.get(f"{iid}.jpg"), by_name.get(f"{iid}.xml")
                if not jpg or not xml:
                    continue
                with zz.open(jpg) as src, open(img_dir / f"{iid}.jpg", "wb") as fh:
                    shutil.copyfileobj(src, fh, 1 << 20)
                (lab_dir / f"{iid}.txt").write_text("".join(x + "\n" for x in voc_labels(zz.read(xml))))
                if i % 200 == 0:
                    progress(i / max(1, len(ids)), f"Converting VOC 2007 {part}: {i:,} of {len(ids):,} pictures")
        n_img[part] = count_images(img_dir)
        progress(1.0, f"Converted VOC 2007 {part}: {n_img[part]:,} pictures", force=True)
        z.unlink(missing_ok=True)
    import yaml
    tr = "images/trainval2007" if "trainval" in parts else "images/test2007"
    y = {"path": str(f), "train": tr, "val": "images/test2007", "names": dict(enumerate(VOC20))}
    note = "# Pascal VOC 2007 test only (benchmark): train points at the test pictures too\n" if tr.endswith("test2007") else "# Pascal VOC 2007: trainval to train, test to validate\n"
    (f / "data.yaml").write_text(note + yaml.safe_dump(y, sort_keys=False))
    write_marker(cfg, d, images=sum(n_img.values()), parts=parts)
    print(f"Ready: {sum(n_img.values()):,} pictures in {f}", flush=True)


def get_zip(cfg, d):
    f = folder(cfg, d)
    tmp = root(cfg) / "_downloads"
    z = fetch(f"{ASSETS}/{d['src']}.zip", tmp / f"{d['src']}.zip")
    with zipfile.ZipFile(z) as zz:
        names = zz.namelist()
    strip = d["src"] if all(n.startswith(d["src"] + "/") for n in names) else None
    unzip(z, f, strip=strip, label=z.name)
    z.unlink(missing_ok=True)
    splits = {s: count_images(f / s) for s in ("train", "val", "test") if (f / s).is_dir()}
    write_marker(cfg, d, images=sum(splits.values()), splits=splits, parts=["all"])
    print(f"Ready: {splits} in {f}", flush=True)


ULTRA_SCRIPT = r'''
import os, sys, yaml
from pathlib import Path
from ultralytics.utils import ROOT
from ultralytics.data.utils import check_det_dataset
name, dest, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
src = ROOT / "cfg" / "datasets" / name
if not src.exists():
    sys.exit(f"this Ultralytics ({__import__('ultralytics').__version__}) has no recipe {name}; update Ultralytics or use ultralytics-latest")
d = yaml.safe_load(src.read_text())
d["path"] = str(dest)
out.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
print(f"Recipe {name} from Ultralytics {__import__('ultralytics').__version__}, into {dest}", flush=True)
dl = d.get("download")
if isinstance(dl, str) and dl.strip().startswith("http") and not dest.joinpath("images").is_dir():
    # an archive: Ultralytics would unpack it into its own datasets folder, so fetch it into ours
    from ultralytics.utils.downloads import download
    download(dl.strip().split()[0], dir=dest.parent, delete=True)
info = check_det_dataset(str(out), autodownload=True)
print("@@done " + str(info.get("val")), flush=True)
'''


def get_ultralytics(cfg, d, python=None):
    f = folder(cfg, d)
    f.mkdir(parents=True, exist_ok=True)
    out = ref_of(cfg, d)
    py = python or cfg.env("ultralytics")["python"]
    env = dict(os.environ, YOLO_AUTOINSTALL="false", PYTHONUNBUFFERED="1", YOLO_OFFLINE="false")
    print(f"Running Ultralytics' recipe {d['src']} with {py}", flush=True)
    r = subprocess.run([py, "-c", ULTRA_SCRIPT, d["src"], str(f), str(out)], env=env)
    if r.returncode != 0:
        raise SystemExit(f"Ultralytics' recipe {d['src']} stopped (exit {r.returncode}); see the lines above.")
    write_marker(cfg, d, images=count_images(f / "images") if (f / "images").is_dir() else None, parts=["all"])
    print(f"Ready: {out}", flush=True)


def import_imagenet(cfg, d, file):
    """ILSVRC2012_img_val.tar -> val/<wnid>/ (sorted with the published val labels); ILSVRC2012_img_train.tar -> train/<wnid>/;
    or a folder that already has val/<wnid>/ (and train/<wnid>/)."""
    f = folder(cfg, d)
    p = Path(str(file or "")).expanduser()
    if not p.exists():
        raise SystemExit(f"Choose the downloaded file: {p} does not exist")
    if p.is_dir():
        for part in ("val", "train"):
            src = p / part
            if src.is_dir() and sum(1 for x in src.iterdir() if x.is_dir() and re.match(r"^n\d{8}$", x.name)) >= 1000:
                dst = f / part
                if dst.exists() or dst.is_symlink():
                    raise SystemExit(f"{dst} exists already")
                f.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src.resolve(), target_is_directory=True)
                write_marker(cfg, d, parts=[part])
                print(f"Linked {dst} -> {src}", flush=True)
        if not marker(cfg, d):
            raise SystemExit("That folder has no val/ (or train/) with the 1000 class folders (n01440764 ...)")
        return
    name = p.name.lower()
    if "val" in name:
        dst = f / "val"
        untar(p, dst, label=p.name)
        flat = [x for x in dst.iterdir() if x.is_file() and x.suffix.upper() == ".JPEG"]
        if flat:
            import urllib.request
            progress(0.0, "Getting the val labels (valprep.sh)", force=True)
            txt = urllib.request.urlopen(VALPREP, timeout=60).read().decode()
            moves = re.findall(r"mv\s+(ILSVRC2012_val_\d+\.JPEG)\s+(n\d{8})/", txt)
            if len(moves) != 50000:
                raise SystemExit(f"valprep.sh has {len(moves)} labels, not 50000")
            for i, (img, w) in enumerate(moves):
                s = dst / img
                if s.exists():
                    (dst / w).mkdir(exist_ok=True)
                    s.replace(dst / w / img)
                if i % 2000 == 0:
                    progress(i / 50000, f"Sorting the val pictures into class folders: {i:,} of 50,000")
        n = count_images(dst)
        write_marker(cfg, d, parts=["val"], val_images=n)
        print(f"Ready: {n} val pictures in {dst}", flush=True)
    elif "train" in name:
        dst = f / "train"
        untar(p, dst, label=p.name)
        inner = sorted(dst.glob("n*.tar"))
        for i, t in enumerate(inner):
            untar(t, dst / t.stem, label=f"{t.name} ({i + 1} of {len(inner)})")
            t.unlink()
            progress((i + 1) / max(1, len(inner)), f"Unpacking the class archives: {i + 1} of {len(inner)}", force=True)
        write_marker(cfg, d, parts=["train"], train_images=count_images(dst))
        print(f"Ready: {dst}", flush=True)
    else:
        raise SystemExit("Expected ILSVRC2012_img_val.tar or ILSVRC2012_img_train.tar (or the folder with val/ and train/)")


def get(cfg, did, file=None):
    d = BY_ID.get(did)
    if d is None:
        raise SystemExit(f"unknown dataset '{did}'. Known: {', '.join(BY_ID)}")
    root(cfg).mkdir(parents=True, exist_ok=True)
    if d["how"] == "coco-val":
        get_coco_val(cfg, d)
    elif d["how"] == "voc":
        get_voc(cfg, d)
    elif d["how"] == "zip":
        get_zip(cfg, d)
    elif d["how"] == "ultralytics":
        get_ultralytics(cfg, d)
    elif d["how"] == "import":
        import_imagenet(cfg, d, file)
    progress(1.0, "Ready", force=True)


def delete(cfg, did):
    d = BY_ID[did]
    f = folder(cfg, d)
    if d["id"] in ("imagenet", "imagenet-val"):
        part = f / ("train" if d["id"] == "imagenet" else "val")
        (part.unlink() if part.is_symlink() else shutil.rmtree(part, ignore_errors=True))
        try:
            info = json.loads((f / MARK).read_text())
            info["parts"] = [p for p in info.get("parts", []) if p != part.name]
            (f / MARK).write_text(json.dumps(info, indent=1))
        except (OSError, ValueError):
            pass
        return
    shutil.rmtree(f, ignore_errors=True)
    y = ref_of(cfg, d)
    if d["how"] == "ultralytics" and y.is_file():
        y.unlink()


# --------------------------------------------------------------------------------------------- benchmarks
def bench_dir(cfg):
    return Path(cfg.runs_dir) / "benchmarks"


def published(stats, model, task):
    s = stats.get(model) or {}
    key = {"detect": "map", "segment": "mask", "pose": "pose", "classify": "top1"}[task]
    return s.get(key)


# The sets the published figures (model_stats.yaml) are measured on: elsewhere "measured minus published" means nothing.
PUBLISHED_ON = {"coco-val2017", "coco-seg-val2017", "coco-pose-val2017", "coco", "coco-pose", "imagenet-val", "imagenet"}

# COCO-trained models on another set: its classes matched to COCO's by name, so the models can be scored on it.
_ALIAS = {"aeroplane": "airplane", "diningtable": "dining table", "motorbike": "motorcycle", "pottedplant": "potted plant",
          "sofa": "couch", "tvmonitor": "tv", "tv monitor": "tv", "cellphone": "cell phone", "mobile phone": "cell phone",
          "hairdryer": "hair drier", "hair dryer": "hair drier", "sportsball": "sports ball", "teddybear": "teddy bear",
          "wineglass": "wine glass", "trafficlight": "traffic light", "stopsign": "stop sign", "firehydrant": "fire hydrant",
          "parkingmeter": "parking meter", "hotdog": "hot dog", "laptop computer": "laptop", "television": "tv", "people": "person"}


def coco_index(name):
    n = re.sub(r"[\s_\-]+", " ", str(name).strip().lower())
    n = _ALIAS.get(n, _ALIAS.get(n.replace(" ", ""), n))
    return COCO80.index(n) if n in COCO80 else None


def class_plan(names, task):
    """How COCO-trained models meet a dataset's classes. -> {"mode": "same" | "map" | "different" | "n/a", ...}"""
    if task not in ("detect", "segment") or not names:
        return {"mode": "n/a"}
    names = list(names)
    if names == COCO80:
        return {"mode": "same"}
    idx = [coco_index(n) for n in names]
    if all(i is not None for i in idx) and len(set(idx)) == len(idx):
        renamed = [f"{a} → {COCO80[i]}" for a, i in zip(names, idx) if a != COCO80[i]]
        note = (f"The models know COCO's 80 classes: the {len(names)} classes of this dataset were matched to them by name"
                + (f" ({', '.join(renamed[:6])}{' …' if len(renamed) > 6 else ''})" if renamed else "")
                + ", and only these classes are scored.")
        return {"mode": "map", "map": idx, "note": note}
    missing = [n for n, i in zip(names, idx) if i is None]
    return {"mode": "different", "missing": missing,
            "note": f"The models were trained on COCO's 80 classes, and {len(missing)} of the {len(names)} classes of this dataset are not "
                    f"COCO classes ({', '.join(map(str, missing[:6]))}{' …' if len(missing) > 6 else ''}): the scores say little until a "
                    "model is trained on this dataset."}


def coco_view(cfg, info, split, mapping):
    """The pictures of one split with their labels renumbered to COCO's class numbers, beside the dataset (hard links to the
    pictures, so no extra space): a data.yaml COCO-trained models can be validated on. Built once, reused after."""
    import hashlib
    import yaml
    from allyolo import data as D
    sp = (info.get("splits") or {}).get(split)
    if not sp:
        raise SystemExit(f"the dataset has no {split} split")
    paths = sp["path"] if isinstance(sp["path"], list) else [sp["path"]]
    key = hashlib.sha1((str(info.get("source")) + split + json.dumps(mapping)).encode()).hexdigest()[:10]
    v = bench_dir(cfg) / "_coco_views" / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', str(info.get('name') or 'data'))}-coco-classes-{key}"
    imgs = [q for p in paths for q in D.list_images(p)]
    mark = v / ".allyolo-view.json"
    try:
        if json.loads(mark.read_text()).get("images") == len(imgs):
            return v / "data.yaml"
    except (OSError, ValueError):
        pass
    shutil.rmtree(v, ignore_errors=True)
    (v / "images" / split).mkdir(parents=True)
    (v / "labels" / split).mkdir(parents=True)
    seen = set()
    for k, im in enumerate(imgs):
        stem = im.stem if im.stem not in seen else f"{im.stem}_{k}"
        seen.add(stem)
        dst = v / "images" / split / f"{stem}{im.suffix}"
        try:
            os.link(im, dst)
        except OSError:
            try:
                dst.symlink_to(im)
            except OSError:
                shutil.copy2(im, dst)
        lab = Path("/labels/".join(str(im).rsplit("/images/", 1))).with_suffix(".txt")
        if lab.exists():
            out = []
            for line in lab.read_text().splitlines():
                parts = line.split()
                if parts and parts[0].isdigit() and int(parts[0]) < len(mapping):
                    out.append(" ".join([str(mapping[int(parts[0])]), *parts[1:]]))
            (v / "labels" / split / f"{stem}.txt").write_text("\n".join(out) + ("\n" if out else ""))
        if k % 500 == 0:
            progress(k / max(1, len(imgs)) * 0.05, f"Matching the classes to COCO's: {k:,} of {len(imgs):,} pictures")
    y = {"path": str(v), "train": f"images/{split}", "val": f"images/{split}", "names": dict(enumerate(COCO80))}
    if split not in y:
        y[split] = f"images/{split}"
    (v / "data.yaml").write_text(f"# {info.get('name')} ({split}) with its classes renumbered to COCO's, for COCO-trained models\n"
                                 + yaml.safe_dump(y, sort_keys=False))
    mark.write_text(json.dumps({"images": len(imgs), "source": info.get("source"), "map": mapping}))
    return v / "data.yaml"


def run(cfg, cat, data, models, name, split="val", device=None, imgsz=None, batch=None, own_size=True):
    """Validate each model on `data`, one after the other; summary.json after each one. Failures are recorded, not fatal."""
    from allyolo import data as D
    from allyolo.web.system import model_stats
    stats = model_stats()
    _, dname, info = D.resolve(cfg, data)
    dname = next((d["title"] for d in DATASETS if str(ref_of(cfg, d)) == str(data)), dname)
    task = info.get("task") or ("pose" if info.get("kpt_shape") else "detect")
    did = next((d["id"] for d in DATASETS if str(ref_of(cfg, d)) == str(data)), None)
    out = bench_dir(cfg) / name
    out.mkdir(parents=True, exist_ok=True)
    plan = class_plan(info.get("names"), task)
    val_data = data
    if plan["mode"] == "map":
        val_data = coco_view(cfg, info, split, plan["map"])
    summ = {"id": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "data": str(data), "dataset": dname, "task": task, "split": split,
            "device": device, "imgsz": imgsz, "own_size": own_size, "models": list(models), "rows": [], "state": "running",
            "comparable": did in PUBLISHED_ON and split == "val", "classes": {k: v for k, v in plan.items() if k != "map"}}
    if val_data != data:
        summ["classes"]["data"] = str(val_data)

    def save():
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    save()
    for k, m in enumerate(models):
        spec = cat.get(m)
        if spec is None:
            summ["rows"].append({"model": m, "status": "error", "error": "unknown model"})
            save()
            continue
        size = imgsz
        if own_size and not imgsz and task != "classify":
            size = (stats.get(spec["name"]) or {}).get("size")
        progress(k / len(models), f"{spec['name']} ({k + 1} of {len(models)}): validating on {dname}", force=True)
        cmd = [sys.executable, "-m", "allyolo.cli", "val", spec["name"], "--data", str(val_data), "--split", split, "--name", name]
        if device not in (None, ""):
            cmd += ["--device", str(device)]
        if size:
            cmd += ["--imgsz", str(size)]
        if batch:
            cmd += ["--batch", str(batch)]
        t0 = time.time()
        log = out / f"{spec['name']}.log"
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
        rd = _newest_run(cfg, spec["name"], name, after=t0 - 1)
        row = {"model": spec["name"], "family": spec["family"], "title": spec.get("title"), "imgsz": size, "seconds": round(time.time() - t0, 1),
               "run": rd.name if rd else None, "published": published(stats, spec["name"], task),
               "params": (stats.get(spec["name"]) or {}).get("params"), "gflops": (stats.get(spec["name"]) or {}).get("gflops")}
        met = None
        if rd and (rd / "metrics.json").exists():
            met = json.loads((rd / "metrics.json").read_text())
        if rc == 0 and met:
            row.update(status="ok", metrics={k: met.get(k) for k in ("precision", "recall", "mAP50", "mAP50_95", "mAP75", "top1", "top5")
                                             if met.get(k) is not None},
                       mask=met.get("mask"), pose=met.get("pose"), speed_ms=met.get("speed_ms"))
            if (met.get("model_info") or {}).get("params"):
                row["params_measured"] = round(met["model_info"]["params"] / 1e6, 2)
        else:
            tail = [ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()][-4:] if log.exists() else []
            row.update(status="error", error="\n".join(tail)[-600:] or f"exit {rc}")
        summ["rows"].append(row)
        save()
        print(f"{spec['name']}: " + (json.dumps(row.get("metrics")) if row["status"] == "ok" else "failed: " + row["error"].splitlines()[-1][:200] if row.get("error") else "failed"), flush=True)
    summ["state"] = "done"
    summ["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    progress(1.0, f"{sum(r.get('status') == 'ok' for r in summ['rows'])} of {len(models)} models measured", force=True)
    return summ


def _newest_run(cfg, model, name, after=0):
    best = None
    for p in (Path(cfg.runs_dir) / "val").glob(f"*_{name}*"):
        try:
            man = json.loads((p / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if man.get("name") == name and man.get("model") == model and p.stat().st_mtime >= after:
            if best is None or p.stat().st_mtime > best.stat().st_mtime:
                best = p
    return best


def list_benches(cfg, active=()):
    out = []
    for p in sorted(bench_dir(cfg).glob("*/summary.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            s = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if s.get("state") == "running" and s.get("id") not in active:
            s["state"] = "stopped"
        out.append({k: s.get(k) for k in ("id", "created", "dataset", "task", "split", "state", "models")} |
                   {"done": len(s.get("rows", [])), "ok": sum(r.get("status") == "ok" for r in s.get("rows", []))})
    return out


def bench_detail(cfg, bid, active=()):
    p = bench_dir(cfg) / bid / "summary.json"
    s = json.loads(p.read_text())
    if s.get("state") == "running" and bid not in active:
        s["state"] = "stopped"
    return s


def delete_benches(cfg, ids):
    for i in ids:
        if re.match(r"^[\w.-]+$", str(i)):
            shutil.rmtree(bench_dir(cfg) / i, ignore_errors=True)
