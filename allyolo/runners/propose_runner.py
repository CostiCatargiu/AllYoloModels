#!/usr/bin/env python3
"""
Suggested boxes for the labeling page: one model over a list of pictures.
Executed with the model's own environment's interpreter, so it must not import anything from allyolo.
Input: a job.json with the keys of the other runners plus `list` (a text file: <key> TAB <picture path> per line) and `out` (a folder).
Writes <out>/raw.jsonl (one line per picture: {"i": key, "d": [[class, conf, cx, cy, w, h], ...]}) and <out>/names.json,
prints '@@start', '@@progress' and '@@done' lines.
"""
import json
import sys
import time
import traceback
from pathlib import Path


def say(kind, **kw):
    print("@@" + kind + " " + json.dumps(kw), flush=True)


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for p in reversed(job.get("pythonpath") or []):
        sys.path.insert(0, p)
    if job.get("repo"):
        sys.path.insert(0, job["repo"])
    import cv2
    import engines as EN
    items = [l.rstrip("\n").split("\t", 1) for l in Path(job["list"]).read_text().splitlines() if "\t" in l]
    out = Path(job["out"])
    say("start", images=len(items))
    t0 = time.time()
    engine = EN.load(job)
    say("loaded", seconds=round(time.time() - t0, 1), device=getattr(engine, "device_name", ""))
    (out / "names.json").write_text(json.dumps({str(k): v for k, v in engine.names.items()}))
    boxes = bad = 0
    with open(out / "raw.jsonl", "w") as fh:
        for n, (key, path) in enumerate(items):
            img = cv2.imread(path)
            if img is None:
                bad += 1
                print(f"cannot read {path}", flush=True)
                fh.write(json.dumps({"i": key, "d": []}) + "\n")
                continue
            h, w = img.shape[:2]
            dets, _ = engine.predict(img, job["conf"], job["iou"], None, job["imgsz"])
            d = []
            for c, conf, x1, y1, x2, y2 in (x[:6] for x in dets):
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                d.append([int(c), round(float(conf), 4), round((x1 + x2) / 2 / w, 6), round((y1 + y2) / 2 / h, 6), round((x2 - x1) / w, 6), round((y2 - y1) / h, 6)])
            boxes += len(d)
            fh.write(json.dumps({"i": key, "d": d}) + "\n")
            if n % 5 == 0 or n == len(items) - 1:
                say("progress", done=n + 1, of=len(items), boxes=boxes)
    say("done", images=len(items), boxes=boxes, unreadable=bad, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa
        traceback.print_exc()
        say("error", message=f"{type(e).__name__}: {e}"[:400])
        sys.exit(1)
