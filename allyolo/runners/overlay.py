"""
Live view shared by every AllYolo predict runner (Ultralytics models, YOLOv5, YOLOv7, YOLOv9/GELAN).
Only needs cv2 + numpy, so it can run inside any backend environment.

What it draws (all optional, see `allyolo predict --help`):
  * boxes with class labels / confidences, thickness and label size adjustable
  * an info panel:  device | model      Frames i/N | FPS | ms/frame      per-class counts + total
  * live window with keys   q / Esc quit   space pause   i toggle the panel
  * annotated video / images saved into the run folder
Sizes are relative to a 1280 px wide frame (font_size 1.0) and scale with the real resolution.
"""
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VID_EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".mpg", ".mpeg", ".wmv", ".m4v"}

# BGR; same family of colours Ultralytics uses, so boxes look alike across all models
_HEX = ("FF3838", "FF9D97", "FF701F", "FFB21D", "CFD231", "48F90A", "92CC17", "3DDB86", "1A9334", "00D4BB",
        "2C99A8", "00C2FF", "344593", "6473FF", "0018EC", "8438FF", "520085", "CB38FF", "FF95C8", "FF37C7")
PALETTE = [tuple(int(h[i:i + 2], 16) for i in (4, 2, 0)) for h in _HEX]


def color(i):
    return PALETTE[int(i) % len(PALETTE)]


def text_on(bg):
    b, g, r = bg
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else (255, 255, 255)


def resolve_classes(tokens, names):
    """['knife', 'pistol'] or ['1', '3'] -> [ids]. Raises ValueError listing the valid names."""
    if not tokens:
        return None
    by_name = {str(n).lower(): int(i) for i, n in names.items()}
    out = []
    for t in tokens:
        for part in str(t).replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            if part.lower() in by_name:
                out.append(by_name[part.lower()])
            elif part.lstrip("-").isdigit() and int(part) in names:
                out.append(int(part))
            else:
                raise ValueError(f"unknown class '{part}'. Classes: " + ", ".join(f"{i}={n}" for i, n in names.items()))
    return sorted(set(out))


def draw_label(img, text, x, y, scale, thick, fg, bg, pad=4):
    """Text on a filled box whose top-left corner is (x, y). Returns the box height."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (x, y), (x + w + 2 * pad, y + h + base + 2 * pad), bg, -1)
    cv2.putText(img, text, (x + pad, y + h + pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)
    return h + base + 2 * pad


COCO_SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10],
                 [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]


def draw_shapes(img, dets, line_width=None, skeleton=None, kpt_conf=0.5):
    """Masks (filled outlines, 40 % opacity) and keypoints with their skeleton, for segmentation and pose models."""
    extra = [(int(d[0]), d[6]) for d in dets if len(d) > 6 and isinstance(d[6], dict)]
    if not extra:
        return img
    h, w = img.shape[:2]
    k = max(w, h) / 1280.0
    polys = [(c, np.asarray(e["s"], dtype=np.float32).reshape(-1, 2).round().astype(np.int32)) for c, e in extra if e.get("s")]
    if polys:
        layer = img.copy()
        for c, pts in polys:
            cv2.fillPoly(layer, [pts], color(c))
        cv2.addWeighted(layer, 0.4, img, 0.6, 0, dst=img)
        for c, pts in polys:
            cv2.polylines(img, [pts], True, color(c), max(1, round(1.2 * k)), cv2.LINE_AA)
    r = max(2, round(3 * k))
    lw = int(line_width) if line_width else max(2, round(2 * k))
    for c, e in extra:
        kp = e.get("k")
        if not kp:
            continue
        pts = np.asarray(kp, dtype=np.float32).reshape(-1, 3)
        sk = skeleton if skeleton is not None else (COCO_SKELETON if len(pts) == 17 else [])
        for a, b in sk:
            if a < len(pts) and b < len(pts) and pts[a, 2] >= kpt_conf and pts[b, 2] >= kpt_conf:
                cv2.line(img, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])), color(c), lw, cv2.LINE_AA)
        for x, y, v in pts:
            if v >= kpt_conf:
                cv2.circle(img, (int(x), int(y)), r, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), r, color(c), max(1, r // 2), cv2.LINE_AA)
    return img


def draw_boxes(img, dets, names, line_width=None, label_size=None, hide_labels=False, hide_conf=False, skeleton=None):
    """dets: iterable of (cls, conf, x1, y1, x2, y2[, {"s": outline} | {"k": keypoints}]) in pixels of img."""
    draw_shapes(img, dets, line_width, skeleton)
    h, w = img.shape[:2]
    k = max(w, h) / 1280.0
    lw = int(line_width) if line_width else max(2, round(2 * k))
    ls = float(label_size) if label_size else max(0.45, 0.6 * k)
    lt = max(1, round(ls * 2))
    for d in dets:
        c, conf, x1, y1, x2, y2 = d[:6]
        col = color(c)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, col, lw, cv2.LINE_AA)
        if hide_labels and hide_conf:
            continue
        txt = ""
        if len(d) > 6 and isinstance(d[6], dict) and d[6].get("id") is not None:
            txt = f"#{d[6]['id']} "
        if not hide_labels:
            txt += str(names.get(int(c), c))
        if not hide_conf:
            txt = (txt + " " if txt and not txt.endswith(" ") else txt) + f"{conf:.2f}"
        txt = txt.strip()
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, ls, lt)
        bh = th + base + 4
        y0 = p1[1] - bh if p1[1] - bh >= 0 else p1[1]
        cv2.rectangle(img, (p1[0], y0), (p1[0] + tw + 6, y0 + bh), col, -1)
        cv2.putText(img, txt, (p1[0] + 3, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, ls, text_on(col), lt, cv2.LINE_AA)
    return img


def draw_topk(img, dets, names, label_size=None, conf=0.0):
    """Classifiers: the top classes of the picture as a list with bars, in the top right corner (the most likely one
    always, the others from `conf`)."""
    h, w = img.shape[:2]
    k = max(w, h) / 1280.0
    ls = float(label_size) if label_size else max(0.5, 0.7 * k)
    lt = max(1, round(ls * 2))
    rows = [(int(d[0]), float(d[1])) for i, d in enumerate(dets) if i == 0 or float(d[1]) >= float(conf or 0)]
    if not rows:
        return img
    texts = [f"{names.get(c, c)}  {p * 100:.1f}%" for c, p in rows]
    (tw, th), base = cv2.getTextSize(max(texts, key=len), cv2.FONT_HERSHEY_SIMPLEX, ls, lt)
    pad = max(4, int(th * 0.45))
    bw = tw + 2 * pad
    rh = th + base + 2 * pad
    x0 = max(0, w - bw - pad * 2)
    y = pad * 2
    for (c, p), t in zip(rows, texts):
        col = color(c)
        cv2.rectangle(img, (x0, y), (x0 + bw, y + rh), (255, 255, 255), -1)
        cv2.rectangle(img, (x0, y + rh - max(3, pad // 2)), (x0 + int(bw * max(0.0, min(1.0, p))), y + rh), col, -1)
        cv2.putText(img, t, (x0 + pad, y + pad + th), cv2.FONT_HERSHEY_SIMPLEX, ls, (20, 20, 20), lt, cv2.LINE_AA)
        y += rh + max(2, pad // 2)
    return img


class Options:
    """Display options coming from the CLI (all have defaults, None = automatic)."""

    def __init__(self, d=None):
        d = d or {}
        self.show = bool(d.get("show"))
        self.save = bool(d.get("save"))
        self.info = d.get("info", True) is not False
        self.classes = d.get("classes") or None          # tokens, resolved once the names are known
        self.count = d.get("count") or None              # tokens or ['all']
        self.font_size = float(d.get("font_size") or 1.0)
        self.font_thickness = int(d.get("font_thickness") or 0)      # 0 = automatic
        self.line_spacing = int(d.get("line_spacing") or 0)          # 0 = automatic
        self.top = int(d["top"]) if d.get("top") is not None else 20
        self.box_thickness = d.get("box_thickness")
        self.label_size = d.get("label_size")
        self.hide_labels = bool(d.get("hide_labels"))
        self.hide_conf = bool(d.get("hide_conf"))

    @property
    def draws(self):
        return self.show or self.save


class View:
    def __init__(self, opts, names, model_label, device_label, source, out_dir, total=None, is_video=True, fps_window=100):
        self.o = opts
        self.names = names
        self.model_label = model_label
        self.device_label = device_label
        self.skeleton = None            # set by the caller for pose models with their own keypoint layout
        self.task = None                # 'classify': dets are the picture's top classes, drawn as a list
        self.out_dir = Path(out_dir)
        self.total = total
        self.is_video = is_video
        self.stem = (Path(str(source)).stem if not str(source).isdigit() and "://" not in str(source) else "stream")
        self.count_ids = None
        if opts.count:
            self.count_ids = sorted(names) if [str(t).lower() for t in opts.count] == ["all"] else resolve_classes(opts.count, names)
        self.times = deque(maxlen=fps_window)
        self.all_ms = []
        self.n = 0
        self.writer = None
        self.writer_path = None
        self.src_fps = 30.0
        self.win = None
        self.paused = False
        self.info_on = opts.info
        self.quit = False
        self.last_saved = None

    def set_source_fps(self, fps):
        if fps and fps > 1:
            self.src_fps = float(fps)

    # ------------------------------------------------------------------ drawing
    def _panel(self, img, dets, ms):
        o = self.o
        h, w = img.shape[:2]
        k = max(0.5, w / 1280.0) * o.font_size
        thick = o.font_thickness or max(1, round(1.6 * k))
        (_, th), base = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, k, thick)
        step = o.line_spacing or int((th + base + 8) * 1.25)
        x, y = max(5, int(o.top)), max(5, int(o.top))
        fps = 1.0 / (sum(self.times) / len(self.times)) if self.times else 0.0
        draw_label(img, f"{self.device_label} | Model: {self.model_label}", x, y, k, thick, (170, 90, 20), (255, 255, 255))
        y += step
        frames = f"Frames: {self.n}/{self.total}" if self.total and self.total > 0 else f"Frames: {self.n}"
        draw_label(img, f"{frames} | FPS: {fps:0.1f} | Time: {ms:0.1f} ms/frame", x, y, k, thick, (17, 85, 204), (255, 255, 255))
        if self.count_ids is not None:
            counts = {c: 0 for c in self.count_ids}
            for d in dets:
                if int(d[0]) in counts:
                    counts[int(d[0])] += 1
            for c in self.count_ids:
                y += step
                draw_label(img, f"{self.names.get(c, c)}: {counts[c]}", x, y, k, thick, color(c), (255, 255, 255))
            y += step
            draw_label(img, f"total: {sum(counts.values())}", x, y, k, thick, (237, 149, 100), (255, 255, 255))

    def frame(self, img0, dets, ms, name=None):
        """Count the frame, draw if needed, show / save. Returns False when the user asked to stop."""
        self.n += 1
        self.times.append(max(ms, 1e-3) / 1000.0)
        self.all_ms.append(ms)
        if not self.o.draws:
            return True
        img = img0.copy()
        if self.task == "classify":
            draw_topk(img, dets, self.names, self.o.label_size, getattr(self, "min_prob", 0.0))
        else:
            draw_boxes(img, dets, self.names, self.o.box_thickness, self.o.label_size, self.o.hide_labels, self.o.hide_conf, self.skeleton)
        if self.info_on:
            self._panel(img, dets, ms)
        if self.o.save:
            self._save(img, name)
        if self.o.show:
            return self._show(img)
        return True

    # ------------------------------------------------------------------ output
    def _save(self, img, name):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.is_video:
            if self.writer is None:
                h, w = img.shape[:2]
                self.writer_path = self.out_dir / f"{self.stem}.mp4"
                self.writer = cv2.VideoWriter(str(self.writer_path), cv2.VideoWriter_fourcc(*"mp4v"), self.src_fps, (w, h))
            self.writer.write(img)
        else:
            p = self.out_dir / (Path(name).name if name else f"{self.n:06d}.jpg")
            cv2.imwrite(str(p), img)
            self.last_saved = str(self.out_dir)

    def _show(self, img):
        title = f"AllYolo - {self.model_label}   [q quit | space pause | i info]"
        if self.win is None:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            h, w = img.shape[:2]
            s = min(1.0, 1280.0 / w, 800.0 / h)
            cv2.resizeWindow(title, int(w * s), int(h * s))
            self.win = title
        cv2.imshow(self.win, img)
        wait = 1 if self.is_video else 0          # images: any key = next image
        while True:
            key = cv2.waitKey(wait) & 0xFF
            if key in (ord("q"), 27):
                self.quit = True
                return False
            if key == ord("i"):
                self.info_on = not self.info_on
            elif key == ord(" "):
                self.paused = not self.paused
            if not self.paused:
                return True
            wait = 50

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.win is not None:
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except Exception:  # noqa
                pass

    def summary(self):
        if not self.all_ms:
            return {}
        ms = sum(self.all_ms) / len(self.all_ms)
        return {"frames": self.n, "avg_ms": round(ms, 2), "avg_fps": round(1000.0 / ms, 1) if ms > 0 else None,
                "output": str(self.writer_path) if self.writer_path else self.last_saved}


# ---------------------------------------------------------------------- sources (used by the repo runners)
def count_frames(source):
    p = Path(str(source))
    if p.is_file() and p.suffix.lower() in VID_EXT:
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n
    if p.is_dir():
        return len([f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT])
    return 1 if p.is_file() else None


def is_video_source(source):
    s = str(source)
    if s.isdigit() or "://" in s:
        return True
    return Path(s).suffix.lower() in VID_EXT


def iter_source(source):
    """Yield (frame_bgr, name, index, fps). Image, folder of images, video file, webcam index or stream url."""
    s = str(source)
    p = Path(s)
    if p.is_dir() or (p.is_file() and p.suffix.lower() in IMG_EXT):
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
        for i, f in enumerate(files):
            im = cv2.imread(str(f))
            if im is not None:
                yield im, f.name, i, None
        return
    cap = cv2.VideoCapture(int(s) if s.isdigit() else s)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open source: {s}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    i = 0
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            yield im, f"{p.stem if not s.isdigit() else 'cam'}_{i:06d}.jpg", i, fps
            i += 1
    finally:
        cap.release()
