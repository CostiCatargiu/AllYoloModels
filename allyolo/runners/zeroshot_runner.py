#!/usr/bin/env python3
"""
Auto-label: a zero-shot (open-vocabulary) detector over a list of pictures. The classes are given as words.
Executed with the `zeroshot` environment's interpreter, so it must not import anything from allyolo.

Input: a job.json with
  engine   yoloe | world | gdino | owl | sam3          weights   a .pt file, or {"repo": Hugging Face name, "cache": folder}
  classes  [{"name": ..., "prompts": [...]}, ...]       conf      the lowest confidence kept (the page filters further)
  imgsz    image size for the YOLO ones                 slice     settings of slicing.py, or null
  exclusive  one object gets one class                  masks     keep outlines (yoloe, sam3)
  list     a text file, <key> TAB <picture path>        out       a folder
Writes <out>/preds.jsonl, one line per picture:
  {"i": key, "w": px, "h": px, "d": [[class, conf, cx, cy, w, h], ...], "s": {index: [x, y, ...]}}        (0..1)
and prints '@@start', '@@fetch', '@@loaded', '@@progress' and '@@done' lines.
"""
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

SAME_IOU = 0.6           # two boxes of one class that overlap this much are the same object
OTHER_IOU = 0.8          # and two boxes of different classes, when one object may only have one class
OWL_TEMPLATE = "a photo of a {}"
MAX_TOKENS = 200         # Grounding DINO reads 256 tokens at most: longer class lists are split over several passes


def say(kind, **kw):
    print("@@" + kind + " " + json.dumps(kw), flush=True)


# ------------------------------------------------------------------------------------------------- box clean-up
def _iou_matrix(b):
    import numpy as np
    x1, y1 = np.maximum(b[:, None, 0], b[None, :, 0]), np.maximum(b[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(b[:, None, 2], b[None, :, 2]), np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(a[:, None] + a[None, :] - inter, 1e-9)


def clean(dets, exclusive=True, same=SAME_IOU, other=OTHER_IOU):
    """Keeps the surest box of every object. dets: (class, conf, x1, y1, x2, y2[, extra]); order: surest first."""
    import numpy as np
    dets = sorted(dets, key=lambda d: -d[1])
    if len(dets) < 2:
        return dets
    iou = _iou_matrix(np.array([d[2:6] for d in dets], dtype=float))
    keep = []
    for i, d in enumerate(dets):
        if not any(iou[i, j] > (same if dets[j][0] == d[0] else (other if exclusive else 2.0)) for j in keep):
            keep.append(i)
    return [dets[i] for i in keep]


def outline(mask):
    """The largest outline of a 0/1 mask as [x, y, x, y, ...] in pixels, or None."""
    import cv2
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return simplify(max(cs, key=cv2.contourArea)) if cs else None


def simplify(pts):
    import cv2
    import numpy as np
    c = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    if len(c) < 3:
        return None
    a = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1)
    return [round(float(v), 1) for v in a] if len(a) >= 6 else None


# ------------------------------------------------------------------------------------------------- the models
# Every engine: predict(picture BGR, conf, iou, classes, imgsz) -> ([(prompt number, conf, x1, y1, x2, y2[, {"s": outline}])], times),
# the shape slicing.py works with.
class Ultra:
    """YOLO-World and YOLOE, through Ultralytics."""

    def __init__(self, job, prompts, device):
        from ultralytics import YOLOE, YOLOWorld
        self.masks, self.device = bool(job.get("masks")) and job["engine"] == "yoloe", device
        self.model = (YOLOE if job["engine"] == "yoloe" else YOLOWorld)(job["weights"])
        if device != "cpu":
            self.model.to(f"cuda:{device}")
        self.model.set_classes(prompts)

    def predict(self, img, conf, iou, classes, imgsz):
        r = self.model.predict(img, conf=conf, iou=iou, imgsz=imgsz, device=self.device, max_det=300, verbose=False, retina_masks=self.masks)[0]
        b = r.boxes
        if b is None or not len(b):
            return [], {}
        xy, cf, cl = b.xyxy.cpu().tolist(), b.conf.cpu().tolist(), b.cls.cpu().tolist()
        segs = r.masks.xy if self.masks and r.masks is not None else None
        out = []
        for i, (p, s, c) in enumerate(zip(xy, cf, cl)):
            poly = simplify(segs[i]) if segs is not None and len(segs[i]) > 2 else None
            out.append((int(c), float(s), *p) + (({"s": poly},) if poly else ()))
        return out, {}


def _pil(img):
    from PIL import Image
    return Image.fromarray(img[:, :, ::-1].copy())


def _hf(cls, w, **kw):
    """Loads from the files fetch() put in the cache, without asking the network again."""
    return cls.from_pretrained(w["repo"], cache_dir=w.get("cache"), local_files_only=True, **kw)


class GroundingDino:
    """Grounding DINO and LLMDet (same architecture family in transformers)."""

    def __init__(self, job, prompts, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.dev = "cpu" if device == "cpu" else f"cuda:{device}"
        self.proc = _hf(AutoProcessor, job["weights"])
        self.model = _hf(AutoModelForZeroShotObjectDetection, job["weights"]).to(self.dev).eval()
        self.groups = self._groups(prompts)

    def _encode(self, words):
        """"a. b. c." -> (token ids, for every word the positions of its tokens)."""
        text, spans = "", []
        for p in words:
            p = p.lower().replace(".", " ").strip()
            spans.append((len(text), len(text) + len(p)))
            text += p + ". "
        enc = self.proc.tokenizer(text.strip(), return_tensors="pt", return_offsets_mapping=True)
        off = enc.pop("offset_mapping")[0].tolist()
        where = [[i for i, (a, b) in enumerate(off) if b > a and a >= s and b <= e] for s, e in spans]
        return enc, where

    def _groups(self, prompts):
        out, cur = [], []
        for i, p in enumerate(prompts):
            if cur and self._encode([prompts[k] for k in cur] + [p])[0]["input_ids"].shape[1] > MAX_TOKENS:
                out.append(cur)
                cur = []
            cur.append(i)
        out.append(cur)
        res = []
        for ids in out:
            enc, where = self._encode([prompts[k] for k in ids])
            res.append((ids, {k: v.to(self.dev) for k, v in enc.items()}, where))
        return res

    def predict(self, img, conf, iou, classes, imgsz):
        torch = self.torch
        h, w = img.shape[:2]
        pix = self.proc.image_processor(images=_pil(img), return_tensors="pt")
        pix = {k: v.to(self.dev) for k, v in pix.items() if k in ("pixel_values", "pixel_mask")}
        dets = []
        for ids, enc, where in self.groups:
            with torch.inference_mode():
                o = self.model(**pix, **enc)
            prob = o.logits[0].float().sigmoid()
            # a word's score is the mean over its tokens, so "bus" alone does not pass for "double-decker bus"
            score = torch.stack([prob[:, t].mean(-1) if t else prob.new_zeros(len(prob)) for t in where], -1)
            q, k = (score >= conf).nonzero(as_tuple=True)
            box = o.pred_boxes[0].float()[q].cpu().tolist()
            for (cx, cy, bw, bh), s, n in zip(box, score[q, k].cpu().tolist(), k.cpu().tolist()):
                dets.append((ids[n], s, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        return clean(dets, exclusive=False), {}


class Owl:
    """OWLv2."""

    def __init__(self, job, prompts, device):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.dev = "cpu" if device == "cpu" else f"cuda:{device}"
        self.proc = _hf(Owlv2Processor, job["weights"])
        self.model = _hf(Owlv2ForObjectDetection, job["weights"]).to(self.dev).eval()
        t = self.proc(text=[[OWL_TEMPLATE.format(p) for p in prompts]], return_tensors="pt", truncation=True)
        self.text = {k: t[k].to(self.dev) for k in ("input_ids", "attention_mask")}

    def predict(self, img, conf, iou, classes, imgsz):
        h, w = img.shape[:2]
        pix = self.proc(images=_pil(img), return_tensors="pt")["pixel_values"].to(self.dev)
        with self.torch.inference_mode():
            o = self.model(pixel_values=pix, **self.text)
        score = o.logits[0].float().sigmoid()
        q, k = (score >= conf).nonzero(as_tuple=True)
        m = max(w, h)                              # the picture is padded to a square before it goes in
        dets = [(int(n), float(s), (cx - bw / 2) * m, (cy - bh / 2) * m, (cx + bw / 2) * m, (cy + bh / 2) * m)
                for (cx, cy, bw, bh), s, n in zip(o.pred_boxes[0].float()[q].cpu().tolist(), score[q, k].cpu().tolist(), k.cpu().tolist())]
        return clean(dets, exclusive=False), {}


class Sam3:
    """SAM 3: every object a short phrase names, with its outline. One pass over the picture, then one per phrase."""

    def __init__(self, job, prompts, device):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.masks = torch, bool(job.get("masks"))
        self.dev = "cpu" if device == "cpu" else f"cuda:{device}"
        self.proc = _hf(Sam3Processor, job["weights"])
        self.model = _hf(Sam3Model, job["weights"]).to(self.dev).eval()
        self.text = []
        for p in prompts:
            t = self.proc(text=p, return_tensors="pt")
            self.text.append({k: t[k].to(self.dev) for k in ("input_ids", "attention_mask")})

    def predict(self, img, conf, iou, classes, imgsz):
        import numpy as np
        h, w = img.shape[:2]
        pix = self.proc(images=_pil(img), return_tensors="pt")["pixel_values"].to(self.dev)
        dets = []
        with self.torch.inference_mode():
            vis = self.model.get_vision_features(pixel_values=pix)
            for n, t in enumerate(self.text):
                o = self.model(vision_embeds=vis, **t)
                r = self.proc.post_process_instance_segmentation(o, threshold=conf, mask_threshold=0.5, target_sizes=[(h, w)])[0]
                box, sc = r["boxes"].float().cpu().tolist(), r["scores"].float().cpu().tolist()
                for i, (b, s) in enumerate(zip(box, sc)):
                    poly = outline(r["masks"][i].cpu().numpy().astype(np.uint8)) if self.masks else None
                    dets.append((n, s, *b) + (({"s": poly},) if poly else ()))
        return dets, {}


ENGINES = {"yoloe": Ultra, "world": Ultra, "gdino": GroundingDino, "owl": Owl, "sam3": Sam3}


# ------------------------------------------------------------------------------------------------- weights from Hugging Face
def fetch(w):
    """Downloads a Hugging Face model into the project (once), with progress lines. Raises SystemExit with what to do."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError
    repo, cache = w["repo"], Path(w["cache"])
    ok = cache / (repo.replace("/", "--") + ".ok")
    if ok.exists():
        return
    say("fetch", done=0, total=0, name=repo)
    try:
        files = {s.rfilename: s.size or 0 for s in HfApi().model_info(repo, files_metadata=True).siblings}
        st = [f for f in files if f.endswith(".safetensors")]
        want = [f for f in files if f in st or (f.endswith((".json", ".txt", ".model", ".bin")) and not (st and f.endswith(".bin")))]
        total = sum(files[f] for f in want)
        stop = threading.Event()
        home = cache / ("models--" + repo.replace("/", "--")) / "blobs"

        def watch():
            while not stop.wait(0.7):
                try:
                    say("fetch", done=sum(f.stat().st_size for f in home.iterdir()), total=total, name=repo)
                except OSError:
                    pass
        threading.Thread(target=watch, daemon=True).start()
        try:
            snapshot_download(repo, cache_dir=str(cache), allow_patterns=want)
        finally:
            stop.set()
    except GatedRepoError:
        hf = Path(sys.executable).parent / "hf"
        raise SystemExit(f"{repo} needs approval from its authors. Open https://huggingface.co/{repo}, accept the terms with your account, "
                         f"then sign in once on this computer by running in a terminal:  {hf} auth login")
    except RepositoryNotFoundError:
        raise SystemExit(f"{repo} was not found on Hugging Face, or your account has no access to it.")
    except (LocalEntryNotFoundError, OSError) as e:
        raise SystemExit(f"Could not download {repo} from Hugging Face: {str(e).splitlines()[0][:200]}")
    ok.write_text(str(total))


# ------------------------------------------------------------------------------------------------- the run
def prompts_of(classes):
    """-> (every prompt, the class each belongs to)"""
    words, owner = [], []
    for c, k in enumerate(classes):
        for p in k["prompts"]:
            words.append(p)
            owner.append(c)
    return words, owner


def line(key, w, h, dets):
    d, s = [], {}
    for x in dets:
        x1, y1, x2, y2 = max(0.0, x[2]), max(0.0, x[3]), min(float(w), x[4]), min(float(h), x[5])
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        if len(x) > 6 and x[6].get("s"):
            s[str(len(d))] = [round(min(1.0, max(0.0, v / (w if i % 2 == 0 else h))), 5) for i, v in enumerate(x[6]["s"])]
        d.append([x[0], round(float(x[1]), 4), round((x1 + x2) / 2 / w, 6), round((y1 + y2) / 2 / h, 6), round((x2 - x1) / w, 6), round((y2 - y1) / h, 6)])
    return dict({"i": key, "w": w, "h": h, "d": d}, **({"s": s} if s else {}))


def read_picture(path):
    """BGR, turned the way its EXIF data says (as browsers and Ultralytics show it)."""
    import cv2
    import numpy as np
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    except Exception:  # noqa
        return None


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    items = [x.rstrip("\n").split("\t", 1) for x in Path(job["list"]).read_text().splitlines() if "\t" in x]
    words, owner = prompts_of(job["classes"])
    say("start", images=len(items))
    t0 = time.time()
    if isinstance(job["weights"], dict):
        fetch(job["weights"])
    import torch
    dev = str(job.get("device") or "0")
    if dev != "cpu" and not torch.cuda.is_available():
        raise SystemExit(f"GPU {dev} was chosen, but PyTorch {torch.__version__} in this environment cannot see a GPU. Choose the CPU, or install the environment again.")
    if job.get("cwd"):
        os.chdir(job["cwd"])                     # Ultralytics looks for its text encoder in the current folder
    engine = ENGINES[job["engine"]](job, words, dev)
    import slicing
    cfg = slicing.config(job.get("slice"))
    device = "CPU" if dev == "cpu" else torch.cuda.get_device_name(int(dev))
    load_s = round(time.time() - t0, 1)
    say("loaded", seconds=load_s, device=device)
    stats = Path(job["out"]) / "stats.json"
    stats.write_text(json.dumps({"device": device, "load_s": load_s}))
    n_box = bad = 0
    t1 = time.time()
    with open(Path(job["out"]) / "preds.jsonl", "w") as fh:
        for n, (key, path) in enumerate(items):
            img = read_picture(path)
            if img is None:
                bad += 1
                print(f"cannot read {path}", flush=True)
                continue
            h, w = img.shape[:2]
            if cfg and max(w, h) > cfg["size"]:
                dets, _ = slicing.predict(engine, img, job["conf"], 0.7, None, job["imgsz"], cfg)
            else:
                dets, _ = engine.predict(img, job["conf"], 0.7, None, job["imgsz"])
            dets = clean([(owner[d[0]],) + tuple(d[1:]) for d in dets], job.get("exclusive", True))
            r = line(key, w, h, dets)
            n_box += len(r["d"])
            fh.write(json.dumps(r) + "\n")
            if n % 5 == 0 or n == len(items) - 1:
                fh.flush()
                say("progress", done=n + 1, of=len(items), boxes=n_box)
    run_s = round(time.time() - t1, 2)
    stats.write_text(json.dumps({"device": device, "load_s": load_s, "run_s": run_s, "images": len(items) - bad, "unreadable": bad}))
    say("done", images=len(items) - bad, boxes=n_box, unreadable=bad, seconds=run_s)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            say("error", message=e.code)
            sys.exit(1)
        raise
    except Exception as e:  # noqa
        traceback.print_exc()
        msg = f"{type(e).__name__}: {e}"
        if "out of memory" in msg.lower():
            msg = "The GPU ran out of memory. Choose a smaller model or image size, or close other programs that use the GPU."
        elif isinstance(e, OSError) and any(w in msg for w in ("urlopen", "Tunnel connection", "Name or service not known", "Temporary failure in name resolution", "Connection refused", "timed out")):
            # YOLO-World and YOLOE fetch their text encoder (CLIP / MobileCLIP) on first use
            msg = f"Could not download a file the model needs on first use. Check the internet connection (or the proxy), then try again. ({msg[:200]})"
        say("error", message=msg[:500])
        sys.exit(1)
