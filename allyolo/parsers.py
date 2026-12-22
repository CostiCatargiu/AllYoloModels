"""Turn the outputs of the original repositories (console tables, results.csv/txt, detect.py labels) into the
standard AllYolo format (metrics.json, preds.jsonl)."""
import csv
import json
import re
from pathlib import Path

_NUM = re.compile(r"^-?\d+(\.\d+)?(e-?\d+)?$")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean_log(text):
    text = _ANSI.sub("", text)
    lines = []
    for raw in text.split("\n"):
        lines.append(raw.split("\r")[-1] if "\r" in raw else raw)
    return lines


def _is_header(line):
    return "Class" in line and re.search(r"\bP\b", line) and re.search(r"mAP", line)


def parse_val_table(text):
    """Last 'Class Images Instances/Labels P R mAP50 mAP50-95' table in a log -> metrics dict or None."""
    lines = clean_log(text)
    heads = [i for i, l in enumerate(lines) if _is_header(l)]
    for h in reversed(heads):
        rows = {}
        for l in lines[h + 1:]:
            t = l.split()
            if len(t) >= 7 and all(_NUM.match(x) for x in t[-6:]):
                name = " ".join(t[:-6])
                imgs, inst, p, r, m50, m = t[-6:]
                rows[name] = {"images": int(float(imgs)), "instances": int(float(inst)), "precision": float(p),
                              "recall": float(r), "mAP50": float(m50), "mAP50_95": float(m)}
            elif rows:
                break
            elif l.strip() and not l.strip().startswith(("Class", "all")) and "%" not in l and "it/s" not in l:
                break
        if "all" in rows:
            a = rows.pop("all")
            out = {k: a[k] for k in ("precision", "recall", "mAP50", "mAP50_95")}
            out["images"] = a["images"]
            out["instances"] = a["instances"]
            out["per_class"] = {k: {kk: v[kk] for kk in ("precision", "recall", "mAP50", "mAP50_95", "instances")}
                                for k, v in rows.items()}
            sp = parse_speed(text)
            if sp:
                out["speed_ms"] = sp
            return out
    return None


def parse_speed(text):
    m = re.findall(r"Speed:\s*([\d.]+)ms pre-process,\s*([\d.]+)ms inference,\s*([\d.]+)ms NMS", text)
    if m:
        a, b, c = map(float, m[-1])
        return {"preprocess": a, "inference": b, "postprocess": c}
    m = re.findall(r"Speed:\s*([\d.]+)/([\d.]+)/([\d.]+) ms inference/NMS/total", text)
    if m:
        a, b, c = map(float, m[-1])
        return {"inference": a, "postprocess": b, "total": c}
    return None


def _col(cols, *pats):
    for p in pats:
        for c in cols:
            if re.search(p, c.strip()):
                return c
    return None


def parse_results_csv(path):
    """Best epoch (fitness = 0.1*mAP50 + 0.9*mAP50-95) from a results.csv of Ultralytics, YOLOv5 or YOLOv9."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    cols = list(rows[0].keys())
    c50 = _col(cols, r"mAP50\(B\)$", r"mAP_0\.5$", r"mAP@?\.?5$")
    c95 = _col(cols, r"mAP50-95\(B\)$", r"mAP_0\.5:0\.95$", r"mAP.*0?\.5:\.?95")
    cp = _col(cols, r"precision")
    cr = _col(cols, r"recall")
    ce = _col(cols, r"^epoch$")
    if not (c50 and c95):
        return None

    def f(r, c):
        try:
            return float(str(r[c]).strip())
        except (TypeError, ValueError):
            return float("nan")
    best = max(rows, key=lambda r: 0.1 * f(r, c50) + 0.9 * f(r, c95))
    return {"precision": f(best, cp) if cp else None, "recall": f(best, cr) if cr else None,
            "mAP50": f(best, c50), "mAP50_95": f(best, c95),
            "best_epoch": int(f(best, ce)) if ce else None, "epochs_run": len(rows), "source": path.name}


def parse_results_txt_v7(path):
    """YOLOv7 results.txt: epoch mem box obj cls total labels img P R mAP50 mAP50-95 vbox vobj vcls."""
    path = Path(path)
    if not path.exists():
        return None
    rows = []
    for l in path.read_text().splitlines():
        t = l.split()
        if len(t) >= 12:
            try:
                rows.append((int(t[0].split("/")[0]), float(t[8]), float(t[9]), float(t[10]), float(t[11])))
            except ValueError:
                continue
    if not rows:
        return None
    e, p, r, m50, m = max(rows, key=lambda x: 0.1 * x[3] + 0.9 * x[4])
    return {"precision": p, "recall": r, "mAP50": m50, "mAP50_95": m, "best_epoch": e, "epochs_run": len(rows),
            "source": path.name}


def yolo_txt_to_preds(labels_dir, source, out_file):
    """detect.py --save-txt --save-conf labels -> preds.jsonl (same format as the Ultralytics runner)."""
    labels_dir, source = Path(labels_dir), Path(source)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    imgs = {}
    if source.is_dir():
        for p in source.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                imgs[p.stem] = p
    n = 0
    txts = {t.stem: t for t in labels_dir.glob("*.txt")}
    stems = sorted(imgs) if imgs else sorted(txts)      # images without detections get an empty record too
    with open(out_file, "w") as fo:
        for stem in stems:
            t = txts.get(stem)
            ip = imgs.get(stem)
            w = h = None
            if ip is not None and Image is not None:
                with Image.open(ip) as im:
                    w, h = im.size
            preds = []
            for line in (t.read_text().splitlines() if t else []):
                v = line.split()
                if len(v) < 6:
                    continue
                c, x, y, bw, bh, cf = int(float(v[0])), *map(float, v[1:6])
                if w:
                    preds.append([c, round(cf, 4), round((x - bw / 2) * w, 1), round((y - bh / 2) * h, 1),
                                  round((x + bw / 2) * w, 1), round((y + bh / 2) * h, 1)])
                else:
                    preds.append([c, round(cf, 4), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2])
            rec = {"img": ip.name if ip else stem, "w": w or 1, "h": h or 1, "preds": preds}
            if not w:
                rec["normalized"] = True
            fo.write(json.dumps(rec) + "\n")
            n += 1
    return n
