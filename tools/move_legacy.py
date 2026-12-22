#!/usr/bin/env python3
"""
Move the v1 shell-script version of AllYoloModels into legacy/ (nothing is deleted).

  python tools/move_legacy.py            # dry run: shows what would move
  python tools/move_legacy.py --apply    # move, writes legacy/_moved.json
  python tools/move_legacy.py --undo     # move everything back using legacy/_moved.json

The old scripts keep working from inside legacy/ (they use the current folder as their base):
  cd legacy && ./YoloModelsInference.sh yolov8m ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEGACY = ROOT / "legacy"
LOG = LEGACY / "_moved.json"
ITEMS = ["DownloadModel.sh", "YoloModelsTrain.sh", "YoloModelsEval.sh", "YoloModelsInference.sh", "YoloModelsExport.sh",
         "UtilFunctions.sh", "parameters.yaml", "InstallPlease.txt", "test.py", "testttt.sh", "testtttt.py",
         "InferenceScripts", "Utils", "ExperimentalResults", "YoloModels"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--undo", action="store_true")
    a = ap.parse_args()

    if a.undo:
        if not LOG.exists():
            sys.exit(f"nothing to undo ({LOG} not found)")
        moves = json.loads(LOG.read_text())["moves"]
        for m in reversed(moves):
            src, dst = ROOT / m["to"], ROOT / m["from"]
            if dst.exists():
                print(f"SKIP  {m['from']} already exists again")
                continue
            os.rename(src, dst)
            print(f"back  {m['to']} -> {m['from']}")
        LOG.rename(LOG.with_name(f"_moved.undone-{time.strftime('%Y%m%d-%H%M%S')}.json"))
        return

    todo = []
    for it in ITEMS:
        src, dst = ROOT / it, LEGACY / it
        if not src.exists():
            continue
        if dst.exists():
            print(f"SKIP  {it}: legacy/{it} already exists")
            continue
        todo.append((src, dst))
    if not todo:
        print("nothing to move")
        return
    for src, dst in todo:
        print(f"{'move' if a.apply else 'would move'}  {src.relative_to(ROOT)}  ->  {dst.relative_to(ROOT)}")
    if not a.apply:
        print("\ndry run only; add --apply to move. In git, afterwards: git add -A && git commit -m 'Move v1 scripts to legacy/'")
        return
    LEGACY.mkdir(exist_ok=True)
    done = []
    for src, dst in todo:
        os.rename(src, dst)
        done.append({"from": str(src.relative_to(ROOT)), "to": str(dst.relative_to(ROOT))})
    LOG.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "moves": done}, indent=1))
    print(f"\nmoved {len(done)} items; undo with: python tools/move_legacy.py --undo")


if __name__ == "__main__":
    main()
