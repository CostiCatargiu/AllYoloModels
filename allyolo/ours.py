"""Our models: the weights trained for the luggage and weapon papers, listed in one place so they can be picked in
the Live page, used by the luggage pipeline and found again later. The list below is a start; models can be added
(and the added ones removed) from the Models page, and they are kept in <root>/.allyolo/our-models.json."""
import json
import os
import re
from pathlib import Path

_D = "~/Doctorat"
_LUG = f"{_D}/PaperLugageRepo/NewLuggageDataset/TrainedWeights"
_WEA = f"{_D}/YoloLib/YoloModels/YoloV12/Weapons/runs/PaperFInalGunDatasetNoAugSplit/paper_final/main_2x2"

# The paper's changed Ultralytics files (v12 / v26 sub-folders, each holding an "ultralytics" folder).
PATCHES = f"{_D}/PaperLugageRepo/luggage-yolo-release/ultralytics_patches"

# The code bases the patches were made for (same repositories and commits as ultralytics_patches/setup_env.sh).
PATCH_GIT = {
    "v12": {"repo": "https://github.com/sunsmarterjie/yolov12.git", "commit": "2db2baea0f62e896ac85d4c412925a03136ddda7"},
    "v26": {"repo": "https://github.com/ultralytics/ultralytics.git", "commit": "12d61b806db2860e4209b5a86ab634e5a4954d88"},
}

DEFAULTS = [
    {"id": "luggage-yolo12s", "group": "Luggage", "title": "YOLOv12s · architecture + loss", "model": "yolo12s",
     "path": f"{_LUG}/Yolov12s_Arch+loss.pt",
     "note": "Luggage paper, YOLOv12s with the added P2 branch and the area-weighted loss. Needs the patched Ultralytics in the yolov12 environment."},
    {"id": "luggage-yolo12x", "group": "Luggage", "title": "YOLOv12x · architecture + loss", "model": "yolo12x",
     "path": f"{_LUG}/Yolov12x_Arch+loss.pt", "note": "The x scale of the same design."},
    {"id": "luggage-yolo26s", "group": "Luggage", "title": "YOLO26s · architecture + loss", "model": "yolo26s",
     "path": f"{_LUG}/Yolo26s_Arch+loss.pt", "note": "Luggage paper, YOLO26s with the P2 branch and stride 32 removed."},
    {"id": "luggage-yolo26x", "group": "Luggage", "title": "YOLO26x · architecture + loss", "model": "yolo26x",
     "path": f"{_LUG}/Yolo26x_Arch+loss.pt", "note": "The x scale of the same design."},
    {"id": "weapons-stock-default", "group": "Weapons", "title": "YOLOv12s · stock, default loss", "model": "yolo12s",
     "path": f"{_WEA}/stock_full_default7/weights/best.pt", "note": "Weapon paper, 2 × 2 study: unchanged network, default loss."},
    {"id": "weapons-stock-tal", "group": "Weapons", "title": "YOLOv12s · stock, tuned alignment", "model": "yolo12s",
     "path": f"{_WEA}/stock_full_besttal/weights/best.pt", "note": "Unchanged network, best task-alignment setting."},
    {"id": "weapons-global-default", "group": "Weapons", "title": "YOLOv12s · global context, default loss", "model": "yolo12s",
     "path": f"{_WEA}/globalctx_full_default/weights/best.pt", "note": "Network with the global-context block, default loss. Needs the patched Ultralytics."},
    {"id": "weapons-global-tal", "group": "Weapons", "title": "YOLOv12s · global context, tuned alignment", "model": "yolo12s",
     "path": f"{_WEA}/globalctx_full_besttal/weights/best.pt", "note": "Global-context network with the best task-alignment setting."},
]
GROUPS = ("Luggage", "Weapons", "Other")


class OursError(ValueError):
    pass


def _file(cfg):
    return Path(cfg.root) / ".allyolo" / "our-models.json"


def _user(cfg):
    try:
        v = json.loads(_file(cfg).read_text())
        return v if isinstance(v, list) else []
    except (OSError, ValueError):
        return []


def _row(x, user):
    p = Path(os.path.expanduser(str(x["path"])))
    ok = p.is_file()
    return {"id": x["id"], "group": x.get("group") or "Other", "title": x["title"], "model": x.get("model"), "path": str(p),
            "note": x.get("note") or "", "exists": ok, "size": p.stat().st_size if ok else None, "user": user}


def listing(cfg):
    return [_row(x, False) for x in DEFAULTS] + [_row(x, True) for x in _user(cfg)]


def weights_items(cfg):
    """The same models as entries of the weights list (the Live page's picker)."""
    return [{"label": f"{r['title']} ({r['group'].lower()})", "path": r["path"], "model": r["model"], "kind": "ours", "size": r["size"]}
            for r in listing(cfg) if r["exists"]]


def add(cfg, title, path, model, group="Other", note=""):
    title = (title or "").strip()
    p = Path(os.path.expanduser(str(path or "").strip()))
    if not title:
        raise OursError("Give the model a name.")
    if p.suffix.lower() not in (".pt", ".onnx", ".engine"):
        raise OursError("The file has to be a .pt (or an exported .onnx / .engine) file.")
    if not p.is_file():
        raise OursError(f"{p} does not exist.")
    if group not in GROUPS:
        group = "Other"
    mid = re.sub(r"[^a-z0-9]+", "-", f"{group}-{title}".lower()).strip("-")
    if any(r["id"] == mid for r in listing(cfg)):
        raise OursError("There is a model with that name already.")
    cur = _user(cfg)
    cur.append({"id": mid, "group": group, "title": title, "model": (model or "").strip() or None, "path": str(p), "note": (note or "").strip()})
    f = _file(cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cur, indent=1))
    return mid


def delete(cfg, mid):
    cur = _user(cfg)
    new = [x for x in cur if x["id"] != mid]
    if len(new) == len(cur):
        raise OursError("Only models you added yourself can be removed from the list.")
    _file(cfg).write_text(json.dumps(new, indent=1))
