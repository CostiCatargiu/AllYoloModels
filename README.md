<div align="center">

# AllYolo 2.0

**Train, test, run and compare every YOLO, and the detectors around it, from one app.**

YOLOv2 to YOLO26, RT-DETR, D-FINE, the R-CNN family and zero-shot models: one web app and one command line,
the same options and the same result files for every model.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-models-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-server-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-web%20app-61DAFB?logo=react&logoColor=black)
![Models](https://img.shields.io/badge/models-220%2B%20in%2060%20families-6d86ff)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

[Quick start](#quick-start) · [The app](#the-app-page-by-page) · [Models](#supported-models) · [Commands](#commands) · [Datasets](#datasets) · [Reference](#reference)

<img src="docs/images/hero.gif" alt="AllYolo running a detector with tracking and small-object tiles on a street scene" width="100%">

</div>

---

## Why AllYolo

- **Every model, one way of working.** Each family keeps its authors' code and runs in its own Python environment,
  so a YOLOv7 requirement never breaks your YOLOv12 setup. Installing one is a single button.
- **See it, then measure it.** Watch a model on your video with sliders that act while it runs, then score it on
  labelled data next to the figure its authors published.
- **The whole workflow.** Get or check a dataset, label it by hand or with zero-shot models, train, compare, convert
  to ONNX or TensorRT, and write the tables for the paper.
- **Nothing hidden.** Every run is a folder with its command, environment, metrics and predictions, in the same
  format for every model.

<table>
<tr>
<td colspan="2"><img src="docs/images/inference.png" alt="Inference page"><br><b>Inference.</b> Pick a model, a video, a folder, a webcam or a stream and press Start.</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/replay.png" alt="Replay of a saved run"><br><b>Saved runs.</b> Play a run back with its detections; change the filters without running the model again.</td>
<td width="50%"><img src="docs/images/autolabel.png" alt="Auto-label page"><br><b>Auto-label.</b> Name classes in words; a zero-shot model labels the pictures, checked against your labels.</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/datasets.png" alt="Datasets page"><br><b>Datasets.</b> Benchmark sets, Open Images classes, Roboflow and pictures from the web, ready to train.</td>
<td width="50%"><img src="docs/images/small-objects.png" alt="Small objects page"><br><b>Small objects.</b> Measure small-object recall, and see what 33 papers tried and what it gained.</td>
</tr>
</table>

## The whole app at a glance

<img src="docs/images/app-map.png" alt="Map of AllYolo: data, label, train, evaluate, run, analyse, deploy, and the model zoo underneath" width="100%">

<sub>Source of the map: [`docs/diagram/app-map.html`](docs/diagram/app-map.html) (render with `python docs/diagram/render.py`).</sub>

## Quick start

**Linux**

```bash
git clone https://github.com/CostiCatargiu/AllYoloModels.git && cd AllYoloModels
./install.sh          # checks Python, git, ffmpeg and the GPU, builds .venv, offers the Ultralytics models
./start.sh            # opens http://127.0.0.1:8000
```

**Windows 10 / 11**: download the repository (*Code → Download ZIP*, or `git clone`), then double-click
**`install.bat`**. It offers to install the missing programs (Python, Git, FFmpeg) with winget, builds `.venv`, writes
`start.bat` and a desktop shortcut. Start AllYolo with the shortcut or `start.bat`.

<details>
<summary>Installer options, and installing by hand</summary>

| Linux | Windows | What it does |
|---|---|---|
| `./install.sh --yes` | `install.bat -Yes` | no questions: the web app and the Ultralytics models |
| `./install.sh --no-models` | `install.bat -NoModels` | only the web app; install model families later on the Models page |
| `./install.sh --system` | `install.bat -Programs` | also install missing programs (apt on Linux, winget on Windows) |
| `./install.sh --desktop` | `install.bat -Shortcut` | a menu entry (Linux) or a desktop shortcut (Windows) |

Both installers only touch this folder (`.venv/`, `start.sh` / `start.bat`, and `envs/` for the models), so
running them again is safe. By hand, in any Python 3.8+ environment:

```bash
pip install -e ".[web,pretty]" opencv-python-headless   # the `allyolo` command and the web app
allyolo serve
```

What a computer needs: Python 3.8 or newer (3.10+ for the zero-shot models), git (the YOLOv5, YOLOv7 and YOLOv9 code
is cloned), an NVIDIA driver for the GPU, and optionally ffmpeg (Utilities page). Each model family then gets its own
environment from the Models page, with a PyTorch build the driver can run.

**Windows support is new.** AllYolo is developed and tested on Ubuntu; on Windows the installer, the web app and the
Ultralytics and torchvision models are expected to work, and some parts are Linux-only (restarting the server from the
browser; TensorRT conversion needs NVIDIA's TensorRT for Windows). If something fails, the most reliable route on a
Windows PC is WSL 2 (`wsl --install`, then `./install.sh` inside Ubuntu; the GPU works there with the normal Windows
NVIDIA driver). Please report what breaks.

</details>

In the browser, open **Models** and press *Install* on a family: it builds that family's environment (code,
PyTorch, weights). Then go to **Inference**, pick the model and a video, and press *Start*.

The same runs from the command line:

```bash
allyolo doctor                                                                   # what is ready, what is missing
allyolo train yolo12x --data weapons --epochs 80 --name paper
allyolo val   last --split test
allyolo val   yolov8m yolo11m yolo12m yolov9-c --data weapons --split test     # several models, one table
allyolo compare --data weapons --split test --out results/weapons_test.tex
```

Copy [`allyolo.example.yaml`](allyolo.example.yaml) to `allyolo.yaml` to point AllYolo at your own environments and
datasets (optional; without it everything lives inside the project folder).

## The app, page by page

| Page | What you do there |
|---|---|
| **Inference** | Run any detector, segmenter, pose or classification model on a video, folder, webcam or stream. Confidence, classes, image size and the whole overlay change while it runs; tracking (SORT, ByteTrack) and small-object tiles (SAHI); live FPS and timing; every run saved and replayable. *Compare models* runs two side by side. |
| **Train** | Any trainable family, boxes, masks, pose or classes; from pretrained weights, from scratch or from your own model. Live epochs, charts, files; import models trained elsewhere. |
| **Compare** | The report of two saved runs on the same video: conclusions in words, speed, per-class counts, confidence spread and the frames where they disagree. |
| **Models** | One *Install* button per family, weights per model, *Add weights from a link*, and our own paper models. |
| **Convert** | ONNX and TensorRT conversion, with a speed test of each format. |
| **Manual label** | Draw and fix boxes with the keyboard; model suggestions to accept; review queues; export an upload-ready dataset. |
| **Auto-label** | Zero-shot labelling from words (LLMDet, Grounding DINO, YOLOE, YOLO-World, OWLv2, SAM 3), metrics against your labels, model comparisons and label checks. |
| **Small objects** | What share of the small objects each model finds, by size; and an overview of 33 papers on small-object detection. |
| **Luggage** | The unattended-luggage pipeline of our paper: bags, people, owners and alarms, with re-ID or SORT / ByteTrack. |
| **Datasets** | Your datasets (overview, pictures, details, health and leakage check, edit and export), downloads and the benchmark of many models on one dataset. |
| **Utilities** | Preview, cut, join or tile videos (needs ffmpeg). |
| **Guide** | How the model families differ and what each setting does. |

---

# Reference

- [Supported models](#supported-models)
- [Install and configuration](#install)
- [Commands](#commands) · [Runs](#runs-what-you-get)
- [Web app in detail](#web-app-in-detail)
- [Datasets](#datasets) · [Auto-label](#auto-label-zero-shot-models)
- [Small objects (SAHI)](#small-objects-sliced-inference-sahi) · [Our models and unattended luggage](#our-models-and-unattended-luggage)
- [Live view on the command line](#live-view-and-display-options-allyolo-predict) · [Tables for papers](#comparison-tables-for-papers)
- [Adding a model family](#adding-a-model-family) · [Tests](#tests) · [Legacy (v1)](#legacy-v1)

## Supported models

**Detection**

| Family | Models | Runs through | Env |
|---|---|---|---|
| YOLOv2, YOLOv3, YOLOv4 | `yolov2`, `yolov2-tiny`, `yolov3`, `-tiny`, `-spp`, `yolov4`, `-tiny` | the authors' Darknet files, run with PyTorch (web app only) | `ultralytics` |
| YOLOv3u | `yolov3u`, `yolov3-tinyu`, `yolov3-sppu` | Ultralytics | `ultralytics` |
| YOLOv5 | `yolov5n … yolov5x` | original repo (v7.0) | `yolov5` |
| YOLOv6 | `yolov6n … yolov6l`, `yolov6n6 … yolov6l6` | original repo | `yolov6` |
| YOLOv7 | `yolov7, yolov7-tiny, yolov7x, -w6, -e6, -d6, -e6e` | original repo | `yolov7` |
| YOLOv8 | `yolov8n … yolov8x` | Ultralytics | `ultralytics` |
| YOLOv9 / GELAN | `yolov9-t … yolov9-e`, `gelan-t … gelan-e` | original repo | `yolov9` |
| YOLOv10 | `yolov10n … yolov10x` | Ultralytics | `ultralytics` |
| YOLO11 | `yolo11n … yolo11x` | Ultralytics | `ultralytics` |
| YOLOv12 | `yolo12n … yolo12x` | Ultralytics (any fork/version you point it to) | `yolov12` |
| YOLO26 | `yolo26n … yolo26x` | Ultralytics | `ultralytics` |
| RT-DETR | `rtdetr-l, rtdetr-x` | Ultralytics | `ultralytics` |
| DETR, Deformable / Conditional DETR, YOLOS, RT-DETRv2, D-FINE | see below | Hugging Face `transformers` | `transformers` |
| YOLO-NAS | `yolo_nas_s`, `_m`, `_l` | Ultralytics + super-gradients (no training) | `yolonas` |
| YOLOv1, YOLO27 | – | *YOLOv1: its Darknet-1 layers load nowhere; YOLO27: not released yet* | – |

**Segmentation and pose** (masks and keypoints drawn on the Inference page, in recordings and in replays):

| Family | Models | Runs through | Env |
|---|---|---|---|
| YOLOv5 segmentation | `yolov5n-seg … yolov5x-seg` | original repo (v7.0) | `yolov5` |
| YOLOv7 segmentation | `yolov7-seg` | original repo, branch `u7` (cloned to `repos/yolov7-u7`) | `yolov7` |
| YOLOv7 pose | `yolov7-w6-pose` (17 keypoints, best at 960 px) | original repo | `yolov7` |
| YOLOv8 / YOLO11 / YOLO26 segmentation | `yolov8n-seg …`, `yolo11n-seg …`, `yolo26n-seg …` | Ultralytics | `ultralytics` |
| YOLOv8 / YOLO11 / YOLO26 pose | `yolov8n-pose …`, `yolo11n-pose …`, `yolo26n-pose …` | Ultralytics | `ultralytics` |
| YOLOv9 segmentation | `gelan-c-seg`, `yolov9-c-seg` | original repo | `yolov9` |
| YOLOv12 segmentation | `yolo12n-seg … yolo12x-seg` (authors' weights) | Ultralytics / the authors' fork | `yolov12` |

<details>
<summary>Notes on segmentation and pose</summary>

They share the environment of their detection family, except YOLO26 segmentation and pose: their heads (`Segment26`,
`Pose26`) need Ultralytics 8.4 or newer, so they run in `ultralytics-latest`, which is the `ultralytics` environment's
Python plus a current official Ultralytics in `libs/ultralytics-latest` (a few MB, `pip install --target`), put first on the
import path. A customised Ultralytics in the `ultralytics` environment stays as it is. *Install* on the Models page (or
`allyolo setup ultralytics-latest --yes`) adds it. AllYolo downloads the official weights itself, so an older
Ultralytics that does not know a name (YOLO26 seg/pose) still works. YOLOv12 has no pose weights anywhere. Its attention layer
exists in two versions (V1.0 / official Ultralytics: one `qkv` convolution; the authors' later code and the segmentation
weights: `qk` + `v`); AllYolo adapts the layer when weights from one version meet code from the other, with identical results. Your own trained segmentation or pose weights work too: the
app recognises the kind of network when it loads it. Training and validation of the original-repository segmentation and
pose models through AllYolo are not set up yet (Ultralytics ones train as usual, with box metrics).

</details>

**R-CNN family, SSD, RetinaNet, FCOS** (through torchvision: Inference, Train and validation, on YOLO-format datasets):

| Family | Models | COCO weights | Env |
|---|---|---|---|
| R-CNN (2014) | listed for reference only (CNN + SVMs on cropped proposals, ~1 min per picture) | – | – |
| Fast R-CNN (2015) | `fast-rcnn-vgg16`: VGG16, RoI pooling 7×7, Selective Search proposals | none: train it (starts from ImageNet VGG16) | `fast-rcnn` |
| Faster R-CNN (2015) | `faster-rcnn-r50`, `-r50-v2`, `-mnv3`, `-mnv3-320` | torchvision | `torchvision` |
| SSD (2016) | `ssd300-vgg16`, `ssdlite320-mnv3` | torchvision | `torchvision` |
| Mask R-CNN (2017) | `mask-rcnn-r50`, `-r50-v2` (masks) | torchvision | `torchvision` |
| Keypoint R-CNN (2017) | `keypoint-rcnn-r50` (17 body keypoints) | torchvision | `torchvision` |
| RetinaNet (2017) | `retinanet-r50`, `-r50-v2` | torchvision | `torchvision` |
| FCOS (2019) | `fcos-r50` | torchvision | `torchvision` |

<details>
<summary>Notes on the torchvision models</summary>

`torchvision` is the `ultralytics` environment under another name (it only needs PyTorch and torchvision); give it its own
under `envs:` in `allyolo.yaml` if you like. `fast-rcnn` adds OpenCV's contrib build (Selective Search) in
`libs/fast-rcnn` (*Install* on the Models page). Official weights are downloaded by torchvision into `weights/torchvision`.
The COCO weights' 91 category ids are mapped to the 80 YOLO COCO ids, so class ids match the YOLO models. Image size sets the
long side (the COCO weights were made at 800-1333 px; SSD300, SSDlite320 and the 320 Faster R-CNN keep their fixed size).
Training (`runners/tv_runner.py`): SGD with momentum, linear warm-up and cosine decay, AMP, horizontal flips; fine-tuning
from COCO replaces only the class layers (and the keypoint layer when the count differs). Validation uses the matching and AP
of the installed Ultralytics (same IoU 0.50:0.95 rule, same AP, precision and recall at the best mean F1), so the mAP of these
models and of the YOLO models are directly comparable; results.csv, best.pt / last.pt and the console lines have the
Ultralytics names. Fast R-CNN caches its Selective Search proposals in `cache/selective-search`. Not available for them:
ONNX / TensorRT conversion.

</details>

**Detection transformers from Hugging Face** (Inference, Compare, Small objects, label suggestions and speed tests; no
training or validation in AllYolo):

| Family | Models | Hugging Face Hub id | Trained at |
|---|---|---|---|
| DETR (2020) | `detr-r50`, `detr-r101` | `facebook/detr-resnet-50`, `-101` | 800 px short side |
| Deformable DETR (2020) | `deformable-detr-r50` | `SenseTime/deformable-detr` | 800 px short side |
| Conditional DETR (2021) | `conditional-detr-r50` | `microsoft/conditional-detr-resnet-50` | 800 px short side |
| YOLOS (2021) | `yolos-tiny`, `-small`, `-base` (a plain ViT, no CNN) | `hustvl/yolos-*` | 512 (tiny) / 800 px |
| RT-DETRv2 (2024) | `rtdetrv2-r18`, `-r34`, `-r50`, `-r101` | `PekingU/rtdetr_v2_r*vd` | 640 × 640 |
| D-FINE (2024) | `dfine-n`, `-s`, `-m`, `-l`, `-x` | `ustc-community/dfine-*-coco` | 640 × 640 |

<details>
<summary>Notes on the Hugging Face models</summary>

They run with the Hugging Face `transformers` package (and `timm` for the DETR backbones) in the `transformers`
environment: the `ultralytics` environment's Python plus, in `libs/transformers`, only the packages it lacks (pip works
them out against that environment; PyTorch is never copied). *Install* on the Models page, or `allyolo setup transformers
--yes`. The weights come from the Hub, into `weights/huggingface/` (HF_HOME): from the Models page, or by themselves the
first time a model starts. All are COCO models; their labels (the 91 COCO paper ids of DETR and YOLOS, the 80 of RT-DETRv2 and
D-FINE) become the 80 YOLO COCO ids and names, so class filters and comparisons match the YOLO models. The image size sets
the short side (DETR, YOLOS; the long side follows, 800 → 1333) or the square (RT-DETRv2, D-FINE). They need no NMS; the
IoU setting still removes the rare duplicate box. A model fine-tuned with `transformers` (a `save_pretrained()` folder)
runs too: give the folder as the weights. The Ultralytics RT-DETR (`rtdetr-l`, `rtdetr-x`) stays in the `ultralytics`
environment and trains as before.

</details>

**Image classification** (Inference: the top 5 classes of each frame; Train and validation on folder-per-class datasets):

| Group | Families (ImageNet-1k weights) | Runs through | Env |
|---|---|---|---|
| YOLO | `yolov8n-cls … x-cls`, `yolo11n-cls …`, `yolo26n-cls …` | Ultralytics | `ultralytics` (YOLO26: `ultralytics-latest`) |
| Classic CNNs | `alexnet`, `vgg11 … vgg19` (`-bn`), `googlenet`, `inception-v3`, `resnet18 … resnet152`, `densenet121 … 201` | torchvision | `torchvision` |
| Efficient CNNs | `mobilenet-v2`, `mobilenet-v3-small/large`, `efficientnet-b0 … b7`, `efficientnet-v2-s/m/l`, `regnet-y-400mf … 32gf`, `convnext-tiny … large` | torchvision | `torchvision` |
| Vision transformers | `vit-b16`, `vit-b32`, `vit-l16`, `vit-l32`, `vit-h14`, `swin-t/s/b`, `swin-v2-t/s/b` | torchvision | `torchvision` |

<details>
<summary>Notes on classification</summary>

A classification dataset is a folder with `train/` and `val/` (or `valid/`, else `test/`), one sub-folder of pictures per class
(Ultralytics' layout); `mnist160` and `imagenette160` are downloaded by Ultralytics as examples. torchvision classifiers are
fine-tuned from ImageNet with a new class layer (GoogLeNet and Inception v3 with their auxiliary classifiers), SGD (CNNs) or AdamW
(ViT, Swin, ConvNeXt), label smoothing 0.1, random resized crops and flips; results.csv uses the Ultralytics names
(`metrics/accuracy_top1`, `metrics/accuracy_top5`), plus `confusion_matrix.png`. ViT works at its own size (224, h14: 518),
Inception v3 at 299 px or more.

</details>

The model menu groups the families by lineage (YOLO, detection transformers, two-stage, one-stage, classic CNNs, efficient
CNNs, vision transformers), switches between boxes, masks, pose and classes, and shows the published accuracy, parameters and
GFLOPs of each model (`allyolo/model_stats.yaml`, with its sources).

`allyolo models` prints the live list. Spelling is forgiving: `yolov12x` = `yolo12x`, `yolov9c` = `yolov9-c`.

## Install

The installers of the [quick start](#quick-start) do all of this. By hand:

```bash
cd AllYoloModels
pip install -e ".[pretty]"        # the `allyolo` command (only needs pyyaml; rich for nicer tables)
allyolo doctor                    # what is ready, what is missing
```

Ultralytics models need an environment with `ultralytics` and `torch`. Point to an existing venv in `allyolo.yaml`
or let AllYolo build one:

```bash
allyolo setup ultralytics --yes
allyolo setup yolov7 --python python3.10 --torch-index https://download.pytorch.org/whl/cu121 --yes
```

`setup` without `--yes` only prints the plan. For an original repository it clones the code into `repos/`,
creates `envs/<name>`, and installs the requirements together with the pins the old code needs
(`torch<2.6` because newer torch refuses to load those checkpoints, `numpy<1.24` for YOLOv7).

## Configuration: `allyolo.yaml`

```yaml
defaults: {imgsz: 640, batch: 16, device: "0", epochs: 100, val_conf: 0.001, val_iou: 0.7}

envs:                                   # which Python runs which backend
  ultralytics: {python: /path/to/venv/bin/python}
  yolov12:
    python: /path/to/venv/bin/python
    pythonpath: /path/to/YoloV12        # use this Ultralytics source tree first (patched forks)

datasets:                               # short names for data.yaml files
  weapons: /data/GunDataset/data.yaml
```

Environments without an entry are looked up in `envs/<name>/bin/python`. New model families or overrides can
be added under `families:` with the same fields as [`allyolo/catalog.yaml`](allyolo/catalog.yaml).

## Commands

| Command | What it does |
|---|---|
| `allyolo models` / `info <model>` | catalog / details of one model (weights, config, interpreter) |
| `allyolo datasets` | configured datasets with image counts per split |
| `allyolo doctor` | checks each environment: interpreter, torch, GPU, Ultralytics version, repository |
| `allyolo setup <env> [--yes]` | clone the repository and build the environment |
| `allyolo train <model…> --data D` | train (pretrained start by default; `--weights run/file`, `--scratch`) |
| `allyolo val <model…> --split test` | mAP50, mAP50-95, P, R, per class, speed, params, GFLOPs |
| `allyolo predict <model> --source S` | images / folder / video → `preds.jsonl` (+ `--save` annotated output) |
| `allyolo export <model> --format onnx` | onnx, engine (TensorRT), torchscript, … |
| `allyolo runs` / `show <run>` | run history / one run in detail |
| `allyolo compare [runs…]` | comparison table; `--out x.md / x.csv / x.tex`, `--per-class` |
| `allyolo check-data <dataset>` | counts per split and class, and a health check (broken labels, unknown classes, leaks, duplicates …); `--list N` |
| `allyolo export-data spec.json` | a copy with classes renamed / merged / dropped, cleaned, or split again (the Datasets page writes the spec) |
| `allyolo get-data [dataset]` | list / download a benchmark dataset (COCO val2017, VOC, CIFAR …); `--file` for the ImageNet tars, `--delete` |
| `allyolo bench-models <model…> --data D` | validate several models on one dataset, one table with the published figures (`--same-size --imgsz N` to use one size) |

Common options: `--imgsz`, `--device`, `--batch`, `--name` (tag in the run name), `--dry-run` (print the exact
command, run nothing), `--set key=value` (any backend option, e.g. `--set cos_lr=true --set mosaic=0.5`) and
`-- …` (everything after `--` is passed verbatim to the original script).

**Referring to a model:** a catalog name (`yolo12x` uses the pretrained weights), a weights file
(`best.pt`; add `--arch yolo12x` if the file name doesn't say what it is), a train run id or a unique part of it,
or `last` (the most recent train run).

## Runs: what you get

```
runs/val/20261201-141526_yolo12x_weapons_paper/
├── manifest.json   command, model, weights, dataset (+ hash, split sizes), params, interpreter,
│                   torch / CUDA / Ultralytics versions, GPU, repo commit, start/end, status
├── metrics.json    precision, recall, mAP50, mAP50_95, per_class{…}, speed_ms{…}, model_info{params, gflops}
├── per_class.csv
├── data.yaml       the resolved dataset file used for this run (absolute paths)
├── logs/backend.log
├── weights -> backend/weights        (train runs)
├── preds.jsonl     (predict runs: one line per image, [cls, conf, x1, y1, x2, y2] in pixels)
└── backend/        raw output of the original tool
```

The metrics files have the same format for every model family, so `compare` and any other script can read
them without caring which repository produced them.

### Evaluation is split-safe

The test split is chosen with each tool's own switch (`split=test` / `--task test`). Your `data.yaml` is
**never edited**: every run works on its own resolved copy. (v1 swapped the `val:` and `test:` lines inside
`data.yaml`, and for YOLOv5 the swap happened after the evaluation.)

## Web app in detail

A browser front end for live inference: choose a model, weights and video, press Start, and change the
detection threshold, class filter, image size and the whole overlay (fonts, boxes, counts) **while it runs**.

```bash
pip install -e ".[web]"        # FastAPI + uvicorn, once
allyolo serve                  # opens http://127.0.0.1:8000
```

### Everywhere

- **Any model family**: each session runs in the model's own environment (YOLOv5 in `envs/yolov5`, YOLOv12 with the patched Ultralytics ...), so switching models never needs a reinstall.
- **Every session is a normal run** in `runs/predict/` (manifest, `preds.jsonl`, log, optional annotated video).
- A session with no browser attached is stopped after a minute, so a closed tab never leaves a model running. A reload reattaches.
- **Dark theme**: the moon/sun button in the top bar switches themes and remembers the choice. Printing always uses the light colours.
- **Local only**: it binds to 127.0.0.1, refuses foreign `Host` headers and cross-site WebSockets, and can only open files under `web.roots` (default: your home folder; set it in `allyolo.yaml`):

```yaml
web:
  roots: [~/Doctorat, /data/videos]
```

### Inference and saved runs

- **Live controls**: confidence, IoU, class chips, image size, preview size and quality, pause, seek (click the scrubber), loop, real-time or full speed. While paused, moving a slider re-runs the same frame.
- **Overlay is drawn in the browser**, so font size, weight, line spacing, box thickness, label size, counts and the info panel change instantly. Settings are remembered.
- **Live metrics**: FPS, ms per frame split into prep / model / NMS, detections per class over time, class table, GPU load / memory / temperature. The scrubber under the video is a record of the run: one bar per frame, taller = more detections.
- **Masks and keypoints**: segmentation models draw each object's outline filled in its class colour, pose models draw the keypoints and skeleton. *Masks* / *Keypoints and skeleton* switches sit under *Overlay* (live and replay); the outlines and keypoints are kept in `preds.jsonl` (7th item of a detection, `{"s": [x, y, …]}` or `{"k": [x, y, conf, …]}`, pixels) and in the recorded video. The model menu has *All · Boxes · Masks · Pose* to find them.
- **Compare two models** side by side on the same video.
- **Inference page, Saved runs**: under the live view (as on the Luggage page) every saved run — from this page or from `allyolo predict` — is listed with a thumbnail; filter it (from this page / from `allyolo predict` / failed, or by model and video), select and delete runs (their detections and recordings; the videos stay), or open one to play the video back with its detections drawn on top, then change the confidence, hide classes, change the fonts, step frame by frame, click the charts to jump, all without running the model again. Space plays, arrow keys step (shift = 10 frames). If the browser cannot decode the video's codec, frames are fetched one at a time instead.
- **Auto-stop**: with the loop switched off, a run ends by itself when the video does. It shows *Finished* and is saved under Saved runs on the Inference page. The old `#/live` and `#/runs/<id>` addresses still open the Inference page and the run.

### Train

- **Train page**: pick a model (any family that AllYolo can train: Ultralytics ones, YOLOv5, YOLOv7, YOLOv9/GELAN; boxes, masks or pose), where to start from (official pretrained weights, from scratch, or one of your trained models to fine-tune), a dataset (the named ones from `allyolo.yaml`, any other `data.yaml`, or the tiny COCO8 / COCO8-seg / COCO8-pose examples Ultralytics downloads by itself, handy for a 1-epoch check), epochs, image size, batch and device, and press *Train*. It runs `allyolo train` as a server job, so closing the tab does not stop it; *Stop* does. The card shows the epoch it is in and the live output; the list below has every training in `runs/train` with its state, epochs done and accuracy (box, mask or pose mAP50-95), and a click opens the epoch table, accuracy and loss charts, the weights and *Open in Inference*. A dataset without validation pictures (a Roboflow export with only `train/`) is caught before anything starts; the page offers to set aside a share of the training pictures (10 % by default, the same fixed pick every time) as picture lists in the run folder, without touching the dataset (`allyolo train … --holdout 0.1` on the command line). A model whose task does not match the dataset (a segmentation model on a boxes-only dataset) is caught before it starts. YOLOv7-tiny trains from `yolov7-tiny.pt` (no `_training` checkpoint was published) and YOLOv9-T from its converted checkpoint; GELAN-T is not listed because no weights were published. YOLOv12 weights saved by another version of the authors' code than the one in the `yolov12` environment run fine for prediction, but training rebuilds the network with the installed code, so the attention layers start untrained: the Train page says so in a warning.
- **Training details**: when a training ends, its card closes and the details open (one place per training): *Results* (best validation, accuracy and loss per epoch), *Files* (every file the training wrote: results.csv and per_class.csv as tables, the charts and sample batches as a gallery with a full-size viewer, args.yaml and logs, the weights with *Open in Inference*; each one can be downloaded) and *Output* (the log, with the progress updates folded into one line per epoch).
- **Deleting trainings**: the bin at the end of a row, *Delete* in a training's details, or tick several trainings in the list and press *Delete*; confirm, and their folders in `runs/train` are removed for good. A running training cannot be deleted (stop it first). *All · Finished · Failed* filters the list.
- **Importing trained models**: *Import trained models…* takes a model trained outside AllYolo (the luggage paper's `.pt` files, an Ultralytics `runs/detect/train*` folder, or a folder holding several of either) and adds it to the Trainings list, marked *imported*, to look at its numbers, charts and files, open it in Inference or fine-tune it. The checkpoint is read without PyTorch and without running code from it (`allyolo/ptinfo.py`): its training settings, class names, final precision / recall / mAP and, in newer Ultralytics versions, its table of every epoch, so a bare `.pt` still gets its charts; a training folder adds its `results.csv`, `args.yaml` and charts. The architecture is guessed from the settings or the file name and can be changed before importing. Nothing is copied or changed: the imported training keeps a copy of the results and links to the weights, so deleting it never removes the original files.
- **Small datasets**: *Make a 200-picture version* on a dataset with more than 250 training pictures writes `datasets/<name>-mini200/` (data.yaml + train.txt/val.txt picture lists: 160 training pictures and 40 validation pictures, a fixed random pick; validation comes from the dataset's own val split when it has one). Nothing is copied. Every `datasets/*/data.yaml` of the project is listed on the Train page.

### Compare and Small objects

- **Compare report**: open two runs (or press *Open the report* on the Inference page after a two-model run) to see them side by side on the same frames: a written list of conclusions, speed table, per-class counts, confidence spread, and a frame viewer that jumps between the frames where the models disagree. Change the confidence and overlap threshold live. Download it as Markdown or print it. It shows how the models differ, not which is more accurate: for that, use `allyolo val` on labelled data.
- **Small objects**: pick two runs and decide what "small" means (default up to 32 px across). The page shows what share of the small objects each model finds, how that changes with the size limit, which classes are small, and where the two differ in the video. Because a box only one model found may be a false alarm, it also shows a random sample of those boxes as zoomed crops: mark each *Real* or *Not real* and it estimates how many real small objects each model finds, with a range. Your marks are kept in the browser.

### Models page

- **Models page**: install a model family from the browser. For YOLOv5, YOLOv7, YOLOv9 and GELAN one button downloads the authors' code, creates a private Python environment under `envs/`, installs PyTorch and the requirements, checks that PyTorch loads (and sees the GPU), and downloads the weights you tick, with a pop-up that shows each step, a progress bar and the live output. It runs on the server, so you can hide the pop-up or close the tab. Cancel stops it and removes half-downloaded files, and running it again skips what is already done. Each weights file has its own *Download* button, there is *Add weights from a link*, and *Open in Inference* opens the Inference page with that model selected. The Live page also offers *Install* when you pick a model that is not set up. YOLOv7 needs Python 3.10 or older; the installer looks for one and otherwise asks for a path. The same install steps are what `allyolo setup <env> --yes` runs.

### Manual label

- **Manual label page** (called Label before): draw bounding boxes by hand on any folder of pictures and save them as YOLO label files. It needs no model, no existing labels and no queue: open a folder (or a `data.yaml`, or a Roboflow / Ultralytics dataset with `train/valid/test`), add your own classes, and start drawing. Drag to draw, `Shift`-drag draws inside a box, click to select, drag the corners to resize, `1`-`9` set the class, `Del` removes, arrows move between pictures, `Enter` or `Space` saves, marks the picture reviewed and moves on, scroll zooms, right-drag or `Alt`-drag pans, `Ctrl+Z` undoes, `?` lists every key. It saves by itself, refuses to overwrite a file that changed on disk, and keeps polygon lines it does not edit. Classes can be added and renamed, never removed, because label files refer to them by number; they are stored in `data.yaml` (a `.allyolo-bak` copy is made once) or `classes.txt`. A class you never want to draw (for example a placeholder class `1`) can be hidden from the class list and the number keys.

<details>
<summary>Where edits go, review files, suggestions, export</summary>

- **Where edits go**: *Keep the dataset untouched* (the default for a dataset that already has labels) writes edited labels to a separate folder (`.allyolo/edits` by default, or any folder you choose), logs every change in `edits.jsonl`, keeps progress in `state.json`, and reads pictures you did not change from the dataset. *Change the label files where they are* edits in place and copies each original once to `.allyolo/label-backups`. A folder that already has the flat layout `labels/<name>.txt` + `state.json` (as written by the standalone relabel tool) is continued as it is.
- **Find my review files**: the gear button opens *Review files*, which searches the browsable folders (depth 8, about 12 s at most, skipping `venv`, `images`, `labels`, `runs` and similar) for CSV review lists and `.jsonl` prediction files that name pictures of the open split, best match first. *Use* imports one. Choosing a file by hand is under *More options*.
- **Run a model right there**: *Review files* also has *Run a model on this dataset*: one choice for the model (your trained weights first, then the official ones), which pictures (default all of the split, which is what shows where a model disagrees with your labels), and *Run the model*. The boxes are saved next to the dataset in `.allyolo/proposals/<id>/preds.jsonl` (path shown, with a copy button), added as suggestions and opened in the *Suggested* tab. A suggestion set is selected automatically when you open a dataset that has one. *Accept N & next* takes every suggestion on the picture, saves and moves on.
- **Review queue (optional)**: a CSV with an `image` column (also `img`) decides which pictures to visit and in which order; optional `priority` / `review_score` / `conf`, `reasons` (separated by `|`), `type` and `detail` columns show why each picture is there. *Strongest first* sorts by priority; *Add the pictures that are not in the queue* appends the rest.
- **Suggestions (optional)**: let a model propose boxes (*Suggest boxes*, any installed model, your trained weights or a converted file), read a folder of YOLO `.txt` predictions (`class cx cy w h [confidence]`), or a `preds.jsonl` file (`{"img","w","h","preds":[[class,conf,x1,y1,x2,y2],...]}` in pixels). They are drawn dashed next to your labels, never applied by themselves: `A` accepts (a suggestion that overlaps a label by IoU 0.5 or more sets its class, otherwise it adds a box), `Shift+A` accepts all, `Del` dismisses. Suggestions that only repeat a label are hidden; the *Suggested* tab lists the pictures where they differ. Classes are matched by name, so a COCO model only proposes the classes you have.
- **Export**: *Export* builds an upload-ready dataset (`<split>/images`, `<split>/labels`, `data.yaml`, `EXPORT_INFO.txt`) of either the full dataset or only the edited pictures. Pictures are hard-linked, so it takes no extra disk space.

</details>

### For developers

- **Restarting the web app**: `POST /api/server/restart` restarts `allyolo serve` with the code on disk (same command, folder and terminal). An update can also leave a `.allyolo-restart` file in the project; the next Live session then restarts the server instead of running, for servers too old to have the request.

The built frontend ships in `allyolo/web/static/`, so Node is not needed to use it. To change the UI:

```bash
cd web && npm install
npm run dev        # http://localhost:5173, proxies to `allyolo serve --dev`
npm run build      # writes into allyolo/web/static/
```

Architecture: `React (web/)  <-WebSocket->  FastAPI (allyolo/web/)  <-TCP->  live_worker.py (one per session, in the model's env)`.
Frames travel as JPEG plus a small JSON of detections and timings; the server only keeps the newest frame per viewer, so a slow browser never slows the model.

## Datasets

### My datasets (Datasets page)

The **My datasets** tab of the Datasets page lists the datasets of `allyolo.yaml`, the copies made here, the small
copies and the downloaded benchmark sets; **Open a dataset folder…** adds any other one. Each dataset is read once
(picture headers and label files; kept in `.allyolo/dscache/` until a file changes) and shown in four parts:

- **Overview**: pictures per split (with objects, background, without a label file), objects or pictures per class
  split by train / val / test, object sizes (with COCO's small / medium / large), objects per picture, box shapes and
  picture sizes. Clicking a class or a split opens its pictures.
- **Pictures**: every picture with its boxes, outlines or keypoints, filtered by split, class or problem, sorted by
  name, number of objects, smallest object or problems; a large view shows the label file.
- **Details** (`allyolo/dsdetails.py`): what stands out in plain words (uneven classes, a validation split with another
  class mix, objects too small at the training size, pictures shared by two splits …), a sortable class table
  (objects, pictures, spread over the splits, size in the picture and at a training size you choose, share under
  16 px, share touching the border), a map of where the objects lie, which classes appear together, and file
  formats and sizes. The class table can be saved as CSV and the report copied as Markdown.
- **Health check**: pictures that cannot be opened, unreadable label lines, class numbers outside the class list
  (these three make Ultralytics drop the labels), boxes outside the picture, tiny boxes, the same object labelled
  twice, the same picture in two splits or twice in one, classes missing from val / test, rare classes, label files
  without a picture.
- **Leakage check** (Health check, `allyolo/dsleak.py`): near-identical pictures across the splits — frames of one
  video, re-encoded or slightly shifted copies, which the file check above cannot see. Every picture is reduced to a
  64-bit difference hash (dHash); pictures whose hashes differ in at most N bits (0–12, default 5, as in the
  LuggageDataset v6i paper) are grouped with union-find, and a group with pictures in two splits is a leak. It shows how
  many groups cross a split, how many val / test pictures have a near-copy in an earlier split, which pairs of splits
  share pictures, and examples; **Show the pictures** lists every val / test picture with a near-copy in an earlier
  split on the Pictures tab (Problem: near-copy). The hashes are stored per picture
  (`.allyolo/dscache/<dataset>.dhash.json.gz`), so a second check, also with another N, is quick. From the command
  line: `allyolo check-data <dataset> --near [BITS] [--list N]`.
- **Edit and export**: rename classes, merge them (give two the same name), drop them; take a random part of the
  pictures (a number or a share, every class kept; with the splits kept, the same share is taken from every split);
  keep the splits or mix and split again (fixed seed, stratified by class) — optionally **leakage-free**, with every
  group of near-identical pictures placed whole in one split (largest groups first, each into the split furthest below
  its share of pictures and classes); drop broken lines, clip boxes, remove double boxes and duplicate pictures, leave
  out the val / test copies of training pictures and, with the splits kept, their near-identical copies. After writing,
  the new dataset is audited: the job log says how many groups of near-identical pictures still span two splits
  (0 = leakage-free). The result is written to `datasets/exports/<name>/` with its own data.yaml (pictures hard-linked,
  so it takes no extra space on the same disk) and appears on the Train page.

The dataset itself is never changed.

Random subsample (Edit and export): take only a number or a share of the pictures, picked at random with a seed (the same seed gives the same pictures), optionally with every class in at least N pictures, and set the train / val / test split of the result (80/10/10, 70/20/10 ... with every class kept in each part in proportion). In a spec file: `"sample": {"n": 500, "seed": 1, "balanced": true, "min_per_class": 10}` and `"split": {"mode": "resplit", "train": 0.8, "val": 0.1, "test": 0.1, "seed": 1, "stratify": true}`.

### Benchmark datasets (Datasets page, `get-data`, `bench-models`)

The **Datasets** page of the web app downloads the datasets the published numbers come from, into
`datasets/benchmarks/` (each one gets a `.allyolo-dataset.json` marker; a half-finished download resumes):

| Group | Datasets |
|---|---|
| COCO | val2017 (boxes, masks, keypoints), COCO128 (+ masks), the full COCO 2017, COCO keypoints, LVIS |
| Pascal VOC | VOC 2007 test (4,952 pictures, the published VOC mAP; 440 MB), VOC 2007 trainval + test (a small set to train on; 880 MB), VOC 2007 + 2012 (2.8 GB). Free, no registration; the 2007 sets are downloaded from the original archives (Ultralytics' GitHub mirror) and converted here, boxes marked *difficult* left out, so no Ultralytics environment is needed |
| ImageNet | ImageNet-1k val and train (you download the tars from image-net.org after accepting its terms; AllYolo sorts val into the 1000 class folders), Imagenette, Imagewoof, ImageNet10 |
| Other detection | VisDrone, SKU-110K, Global Wheat, Argoverse, Objects365, Open Images V7, xView |
| Small classification | CIFAR-10/100, MNIST, Fashion-MNIST, Caltech-101/256, MNIST160 |

The **Benchmark** tab takes one dataset and any number of models of the same kind, runs `allyolo val` on each
in turn (every model keeps its own run) and shows one sortable table: measured mAP50-95 (or top-1), the
figure the authors published, the difference, mAP50 / top-5, precision, recall, ms per picture and params, with
a CSV export. By default each model runs at the size its published figure used (640, 1280 for the P6 models,
800 for the R-CNNs). Subsets of ImageNet (Imagenette, ImageNet10 …) are scored on the 1000 ImageNet classes, so
the pretrained classifiers work on them unchanged. The published figure is compared only on the dataset it was
measured on (COCO val2017, ImageNet val); elsewhere it is shown for reference.

The official detection and segmentation weights know COCO's 80 classes, numbered COCO's way. On a dataset whose
classes are all COCO classes under other numbers or names (Pascal VOC: aeroplane → airplane, sofa → couch,
tvmonitor → tv …; Argoverse; your own set of person / car / suitcase …) `bench-models` and `allyolo val` match the
classes by name and score the models on a copy of the split with COCO's class numbers (hard links to the pictures,
in `runs/benchmarks/_coco_views/`), so only the dataset's own classes are scored. Without it a COCO model on VOC
scores near zero (80 VOC test pictures, YOLO11n: mAP50 9.9 % with the raw numbers, 84.3 % matched). When some
classes are not COCO classes (VisDrone's *pedestrian*, SKU-110K's *object* …) the table says that the scores mean
little until a model is trained on the dataset. Weights you trained yourself are always scored on the dataset as it is.

```bash
allyolo get-data coco-val2017
allyolo get-data voc2007-test
allyolo bench-models yolov8n yolo11n yolo26n faster-rcnn-r50-v2 --data coco-val2017
```

Summaries are kept in `runs/benchmarks/<id>/summary.json`.

### Open Images: only the classes you choose (Datasets page, `get-openimages`, `import-oid`)

[Open Images V7](https://storage.googleapis.com/openimages/web/index.html) ([github.com/openimages/dataset](https://github.com/openimages/dataset))
has 600 classes with boxes (1.9 M pictures) and about 20,000 classes of image-level labels. The **Open Images** section of the
Download tab (or the CLI) downloads the pictures of a few classes only, like the
[OIDv4 ToolKit](https://github.com/EscVM/OIDv4_ToolKit), but writes YOLO labels and a `data.yaml` straight away (or
`train/<class>/`, `val/<class>/` folders for classification), into `datasets/openimages/<name>/`; the result appears on the
Train page and under *My datasets*.

- Detection uses the boxes; classification the human-verified picture labels (a picture showing two of the chosen classes is
  left out). Options: at most N pictures per class and split (rarest class first; a picture counts for every chosen class in
  it), leave out group-of boxes (one box over a crowd) or depictions (drawings, toys).
- Google's annotation list of a split is read once per class (train: about 2.3 GB of boxes, streamed, not saved) and only the
  rows of the chosen classes are kept in `datasets/openimages/_index/`, so asking again, or for more pictures, reads nothing.
  The pictures come from the public `open-images-dataset` bucket (the copy the official `downloader.py` uses). A stopped
  download resumes; a run with a smaller limit removes the pictures it no longer chose.
- A folder the OIDv4 ToolKit already downloaded (`OID/Dataset/<split>/<class>/` with `Label/*.txt`, "name left top right bottom"
  in pixels) is converted from the command line with `allyolo import-oid` (pictures hard-linked; a picture under
  several class folders gets all its boxes once).
- Licence: the annotations are CC BY 4.0 (Google), the pictures are listed as CC BY 2.0. Boxes are complete only for the classes
  verified in each picture, so an object of a chosen class can be unboxed in a picture chosen for another class.

```bash
allyolo get-openimages --list suit                                    # find class names
allyolo get-openimages Suitcase Backpack Handbag --limit 500          # train + validation, detection
allyolo get-openimages Cat Dog --labels --split train validation      # classification folders
allyolo import-oid ~/OIDv4_ToolKit/OID --name luggage-oid
```

### Roboflow datasets

Datasets page, Download tab, "Roboflow": paste the link of a Roboflow Universe dataset (or `workspace/project/version`), your API key, and choose what to train: detection, segmentation, classification, or Auto (the project's own type). AllYolo asks Roboflow for the YOLOv8 export (boxes or outlines) or the folder export (classification), unpacks it in `<AllYolo>/datasets/roboflow/<workspace>-<project>-v<version>/` and fixes its `data.yaml`. It then appears under "From Roboflow" in My datasets and on the Train page. A project can only be downloaded as the type it was made for; asking for another gives a clear message.

The key is kept (if you tick the box) in `<AllYolo>/.allyolo/roboflow.json`, readable only by you, and is never put on a command line or in a log.

    allyolo get-roboflow https://universe.roboflow.com/workspace/project/3 --task auto

### Pictures from the web

*Datasets → Download → Pictures from the web* (Auto-label's step 1 links there: *No pictures yet? Get them from the web…*;
or `allyolo web-images spec.json`) builds a dataset of
openly licensed pictures for the classes you name, through the services' own APIs:

| Source | Key | What |
|---|---|---|
| Openverse | none | openly licensed pictures from Flickr, Wikimedia Commons, museums …; anonymous use: 20 a page, a few hundred per search |
| Wikimedia Commons | none | free pictures only (public domain, CC0, CC BY, CC BY-SA) |
| Pexels | free | photos under the Pexels licence (200 requests an hour) |

Search engines (Google, Bing images) are not used: their terms forbid it, and their pictures come without a licence one could
cite. Pixabay is left out because its API terms forbid systematic mass downloads. The licence filter keeps *any open licence*,
*commercial use and changes allowed* or *public domain only*. Each class is searched with each of its search words in turn,
a page at a time, until it has the pictures asked for; copies (dHash, 4 bits), pictures under the minimum size and dead links
are skipped, and pictures are scaled to the longest side chosen. The first results can be looked at (and left out) before.

The dataset (`datasets/exports/<name>/`) has `train/images/<class>/<source>-<id>.jpg`, a `data.yaml` with the classes and no
labels yet, `credits.csv` (file, class, title, author, licence, licence link, page, source, search words), `CREDITS.md` (the
licences counted, and what crediting means) and `webimages.json`; adding to it later downloads nothing it already has.
*Label with Auto-label* opens Auto-label with the dataset and its classes in place. API keys stay in the browser and reach the
download through the environment, never a file. Code: `allyolo/webimages.py`.

## Auto-label: zero-shot models

Name classes in plain words; a zero-shot (open-vocabulary) detector finds them without any training, and the result becomes
labels. Try the words on 12 pictures, run on all of them, then set the confidence of each class with a slider (weak boxes are
kept, so the model does not run again) and save.

| Family | Runs through | Good for |
|---|---|---|
| LLMDet tiny / base / large | transformers | labelling: the best first choice |
| Grounding DINO tiny / base | transformers | names and short descriptions |
| YOLOE-26 s / m / l / x | Ultralytics | speed, outlines |
| YOLO-World v2 s / m / l / x | Ultralytics | speed, plain names |
| OWLv2 base / large | transformers | a second opinion |
| SAM 3 | transformers | precise outlines (Meta asks for approval on Hugging Face first) |

- **Classes**: typing a name suggests the 80 COCO classes (with words that help the model) and a few more common ones;
  *Quick start* fills a preset (unattended luggage, weapons, people and vehicles, site safety, all of COCO) or the dataset's own classes.
- **Words**: a class can have several ("suitcase, trolley bag"); they all count for that class.
- **Metrics after a run**: objects found, pictures with objects, boxes just above the threshold ("worth a look"), speed per
  picture, a confidence histogram under each slider, and per class: count, mean confidence, typical box size, small/medium/large.
  When a class has the same name as a class of the dataset, the boxes are checked against the dataset's labels (IoU 0.5):
  precision, recall and F1 at the sliders, AP50 and mAP50 independent of them. Pictures without a label file are not checked.
- **Compare models**: any models, and sizes of the same model, run one after the other on the same sampled pictures (one
  model failing, for example SAM 3 without approval, does not stop the others). The scoreboard shows mAP50, F1, precision,
  recall (when there are labels), how many of a model's boxes another model also found, objects, speed; a slider per model,
  per-class counts and AP50, how far each pair agrees, and the pictures side by side with the labels, worst first.
- **Compare results** (button next to *Showing*, or *Compare with…* on a result): tick any results on the same pictures,
  also ones run separately, the same model with other words, members of earlier comparisons. They are compared on the
  pictures they share; a class a result was not asked for does not count against it. The comparison adds a summary in words
  (most accurate, fewest mistakes, fastest, which results are almost the same), F1-by-confidence and precision-recall curves,
  each model's best-F1 confidence (one click sets the sliders there), and a table of how each was run with the differences marked.
- **Suggested confidence**: on a result checked against labels, each class shows the confidence with its best F1.
- **Check your labels** (a tab of a result checked against labels): where the model is sure (50 % by default) and the labels
  disagree: *possibly missing labels* (no label of any class overlaps the box by 0.3), *possibly wrong class* (it overlaps a label of
  another class by 0.5), *possibly loose boxes* (same class, overlap only 0.3 to 0.5). A second box on an object already found is
  the model's mistake and is left out. Each case opens large, or on the Manual label page at that picture with the model's boxes as
  suggestions (*Fix*); *Not a mistake* hides it (remembered in the browser). Code: `autometrics.label_check`.
- **Tips** on a result: per class what to try (a better slider, more words, tiles for small objects), with one click each;
  "try again" puts the result's settings back in the form with the change.
- **Time estimates** before a run, from the last run of the same model; **your own class lists** in *Quick start*
  (saved in the browser); the browser tab's title says when a run finished in the background.

- **Combine results** (in a comparison): a new result with the boxes enough of them agree on (*2 of 3*, *all 3*…), each at the
  confidence of its slider. Same-class boxes overlapping by 0.55 are grouped (one per result, as weighted boxes fusion); the box is
  their confidence-weighted mean and its confidence the sum of their confidences / the number of results, so its slider asks for
  stronger agreement. A class only some results looked for needs that many of those. It is compared, checked and saved like any result.
- **Download** a comparison as CSV (every number, per class too) or as a LaTeX table (booktabs, best values in bold, at the sliders).
- In *Side by side*, a click opens the picture large with every model's boxes, class names and confidences (arrow keys: next picture).
- A result opened from a comparison starts at the confidence it had there. Moving a slider on 5,000 pictures and four results
  takes about 0.3 s (the matching against the labels is kept between moves).
  Code: `allyolo/autometrics.py`.
- **Small objects** are searched for in tiles (`runners/slicing.py`); **one object gets one class** removes double boxes between classes.
- **Saving** writes a new dataset to `datasets/exports/<name>/` (pictures hard-linked, a validation part set aside when there are no
  splits), as boxes or outlines; or sends the boxes to the Manual label page as suggestions. The original pictures and labels are not changed.
- The models run in `envs/zeroshot` (the Install button on the page builds it); weights go to `weights/zeroshot`, results to
  `runs/autolabel/`. Code: `allyolo/autolabel.py`, `allyolo/runners/zeroshot_runner.py`.
- **Manage results** (next to *Compare results…*): every result and comparison in one list, with *Trials* and *Did not run* filters, to tick and delete the ones not needed any more. Datasets saved from them are separate folders and stay. A result still running cannot be ticked.
- **Words to look for**: each class can have several words, looked for one by one; whatever is found for any of them gets the class. Pictures from the web keep the search words they were downloaded with, and *Label with Auto-label* fills them in.
- Auto-made labels contain mistakes. Check them before training, and never use them as the test set of a comparison.


## Small objects: sliced inference (SAHI)

A model sees a picture at one fixed size (`imgsz`, 640 by default). In a large picture a small object ends up a few pixels wide and is missed. Sliced inference (SAHI, Slicing Aided Hyper Inference) cuts the picture into overlapping tiles, runs the model on every tile, moves the boxes back to the picture and joins the duplicates along the tile borders. AllYolo does this itself, so it needs no extra package and works with every model family in the web app's Live view.

- **Web app, Inference page:** open *Small objects (SAHI)* in the controls and switch it on. Tile size, overlap, the joining method and the "same object" share can be changed while the video runs; the tiles can be drawn on the picture. Running time is about the number of tiles times one pass.
- **Command line (Ultralytics models):** `allyolo predict last --source big.jpg --save --slice 640 --slice-overlap 0.2`. Also `--slice-full` (one more pass on the whole picture, so large objects are not cut by the tiles), `--slice-merge greedy_nmm|nmm|nms`, `--slice-metric ios|iou` and `--slice-thr 0.5`.
- **Joining boxes:** `greedy_nmm` (SAHI's default) goes from the most to the least confident box and joins each one to the kept box it matches best; `nmm` joins everything that matches the most confident box; `nms` keeps the best box and drops the rest. `ios` compares the overlap with the smaller box (a box cut by a tile border still matches the whole object), `iou` with both boxes together. A joined box covers all its parts, so masks and keypoints of joined boxes are dropped.
- Classification models ignore it. At most 400 tiles per picture.

## Our models and unattended luggage

**Models page, "Our models"** lists the weights trained for the papers: four luggage detectors
(YOLO12s/x, YOLO26s/x with the modified architecture and loss) and four weapon detectors
(stock or global-context, default or TAL assigner). They also appear under "Our models (paper)" in the
Weights list on the Inference page. Missing files are shown as "file not found". Add your own weights with
"Add a model"; the paths of the defaults are in `allyolo/ours.py`.

**Luggage page** runs the unattended-luggage pipeline (`allyolo/pipeline/unattended_luggage.py`, with OSNet
re-identification in `person_reid.py`) on a video: detect bags and people, elect the owner, raise an alarm
when the owner stays away longer than the set time (video time, default 10 s). You get the annotated video,
a table of alarms (`events.json`) and a live preview while it runs. Runs are kept in `<runs>/luggage/`.

Needs, in the environment of the chosen architecture (`yolov12` or `ultralytics`): `scipy`, `opencv-python`,
`gdown` (re-ID weights) and, for the custom luggage weights, the patched Ultralytics they were trained with.
`ffmpeg` is used, when present, to make a copy the browser can play.

**Tracking method.** The Luggage page can run the same video with the pipeline's own tracking (appearance + re-ID, the
paper's method), with **ByteTrack** or with **SORT** (`allyolo/pipeline/simple_trackers.py`: Kalman filter + IoU
Hungarian matching; ByteTrack adds a second round with the weak detections). Only the association step changes; the
ownership and alarm logic is the same, and the identity recovery of our method (re-ID revival, fragment and duplicate
suppression) is off for SORT/ByteTrack, so the runs are comparable. Each run lists its method.

Paper code, dataset and trained weights: [abandoned-luggage-detection-yolov12](https://github.com/CostiCatargiu/abandoned-luggage-detection-yolov12).

## Live view and display options (`allyolo predict`)

The same window, panel and options work for **every** model (Ultralytics models, YOLOv5, YOLOv7, YOLOv9/GELAN).

```bash
allyolo predict yolov5s --source video.mp4 --show                       # live window
allyolo predict yolo11m --source video.mp4 --show --save                # window + annotated video in the run folder
allyolo predict yolov8m --source video.mp4 --show --classes knife pistol --count all
allyolo predict yolov7  --source video.mp4 --show --font-size 1.5 --font-thickness 3 --box-thickness 4 --hide-conf
```

| option | meaning |
|---|---|
| `--show` | live window. Keys: `q` / Esc quit, `space` pause, `i` toggle the info panel |
| `--save` | write the annotated video (or images) to `runs/predict/<run>/backend/` |
| `--classes A B` | draw / detect only these classes (names or ids) |
| `--count A B` or `--count all` | live per-class counts + total in the panel |
| `--no-info` | hide the panel (device, model, frames i/N, FPS, ms/frame) |
| `--font-size`, `--font-thickness`, `--line-spacing`, `--top` | panel text size (1.0 = 1280 px wide frame, scales with resolution), thickness, line distance, offset |
| `--box-thickness`, `--label-size`, `--hide-labels`, `--hide-conf` | box drawing |
| `--conf`, `--iou`, `--imgsz`, `--device` | as before |

The run ends with the average ms/frame and FPS of the model. `--set native=true` runs a YOLOv5/v7/v9 repository's own `detect.py` instead.

## Comparison tables for papers

```bash
allyolo val yolov8x yolo11x yolo12x yolo26x --data weapons --split test
allyolo compare --data weapons --split test --per-class --out results/weapons_test.tex --caption "Test split"
```

The best value in each metric column is set in bold. By default only the latest run per
(model, dataset, split) is used; `--all` lists every run.

## Adding a model family

Add a block to `families:` in `allyolo.yaml` (or `allyolo/catalog.yaml`): an Ultralytics-compatible model needs only
`backend: ultralytics`, `name`, `sizes`, `weights`. An original repository additionally gets `repo` and
command templates for `train / val / predict / export`. See the YOLOv9 block for a full example.

## Tests

```bash
pip install -e ".[dev]" && pytest -q tests
```

## Legacy (v1)

The v1 shell scripts (`YoloModels*.sh`, `InferenceScripts/`, …) still work. To tidy the root folder:

```bash
python tools/move_legacy.py            # dry run
python tools/move_legacy.py --apply    # moves them into legacy/  (--undo reverts)
```

Their README is kept in [`docs/README_v1.md`](docs/README_v1.md); the experimental results from v1 stay in
`legacy/ExperimentalResults`.

---

<div align="center">

Constantin Catargiu · Gheorghe Asachi Technical University of Iași

</div>
