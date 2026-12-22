"""The Datasets page: plans for the jobs that download a benchmark dataset and that benchmark several models on one."""
import os
import shutil
import sys
import time
from pathlib import Path

from allyolo import benchmarks as B
from allyolo.web.installer import PlanError


def plan_dataset(cfg, cat, req):
    d = B.BY_ID.get(str(req.get("id") or ""))
    if d is None:
        raise PlanError("Unknown dataset.")
    warnings = []
    cmd = [sys.executable, "-m", "allyolo.cli", "get-data", d["id"]]
    if d["how"] == "import":
        f = str(req.get("file") or "").strip()
        if not f:
            raise PlanError("Choose the file you downloaded (ILSVRC2012_img_val.tar or ILSVRC2012_img_train.tar), or the folder with val/ and train/.")
        if not Path(f).expanduser().exists():
            raise PlanError(f"{f} does not exist.")
        cmd += ["--file", f]
    if d["how"] == "ultralytics":
        env = cfg.env("ultralytics")
        if not Path(env["python"]).exists() and not shutil.which(env["python"]):
            raise PlanError("Ultralytics' recipes run in the Ultralytics environment, which is not set up: allyolo setup ultralytics --yes")
    try:
        B.root(cfg).mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(B.root(cfg)).free / 1e9
        need = d["gb"] * (1.0 if d["how"] == "import" else 2.2)          # the archive and what is unpacked from it
        if free < need:
            warnings.append(f"About {need:.0f} GB are needed and {free:.0f} GB are free in {B.root(cfg)}.")
    except OSError:
        pass
    verb = "Prepare" if d["how"] == "import" else "Download"
    step = {"key": "get", "title": f"{verb} {d['title']}", "kind": "cmd", "detail": f"{d['images']} pictures, {d['classes']} classes",
            "env_extra": {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1"}, "cmds": [(cmd, str(cfg.root))]}
    return [step], warnings, f"{verb} {d['title']}", {"id": d["id"]}


def plan_benchmark(cfg, cat, req):
    models = [m for m in (req.get("models") or []) if m]
    if not models:
        raise PlanError("Choose at least one model.")
    data = str(req.get("data") or "").strip()
    if data in B.BY_ID:
        d = B.BY_ID[data]
        if not B.marker(cfg, d):
            raise PlanError(f"{d['title']} is not downloaded yet.")
        data = str(B.ref_of(cfg, d))
    if not data:
        raise PlanError("Choose a dataset.")
    unknown = [m for m in models if cat.get(m) is None]
    if unknown:
        raise PlanError("Unknown model: " + ", ".join(unknown))
    name = "bench-" + time.strftime("%Y%m%d-%H%M%S")
    cmd = [sys.executable, "-m", "allyolo.cli", "bench-models", *models, "--data", data, "--bench-name", name, "--split", str(req.get("split") or "val")]
    if req.get("device") not in (None, ""):
        cmd += ["--device", str(req["device"])]
    if req.get("imgsz"):
        cmd += ["--imgsz", str(int(req["imgsz"]))]
    if req.get("batch"):
        cmd += ["--batch", str(int(req["batch"]))]
    if req.get("same_size"):
        cmd.append("--same-size")
    warnings = []
    try:
        from allyolo import data as D
        _, _, info = D.resolve(cfg, data)
        task = info.get("task") or ("pose" if info.get("kpt_shape") else "detect")
        plan = B.class_plan(info.get("names"), task)
        if plan.get("note"):
            warnings.append(plan["note"])
    except (Exception, SystemExit):  # noqa: the benchmark itself reports a dataset it cannot read
        pass
    not_ready = [m for m in models if not _ready(cfg, cat, m)]
    if not_ready:
        warnings.append("Not installed yet, these will fail: " + ", ".join(not_ready) + ". Install them on the Models page first.")
    step = {"key": "bench", "title": f"Benchmark {len(models)} model{'s' if len(models) != 1 else ''}", "kind": "cmd",
            "detail": f"on {Path(data).name if '/' in data else data}",
            "env_extra": {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1"}, "cmds": [(cmd, str(cfg.root))]}
    return [step], warnings, f"Benchmark on {Path(data).stem if data.endswith('.yaml') else Path(data).name}", {"bench": name, "models": models}


def _ready(cfg, cat, model):
    try:
        from allyolo.web.system import models as fams
        spec = cat.get(model)
        return next((f["ready"] for f in fams(cfg, cat) if f["family"] == spec["family"]), True)
    except Exception:  # noqa
        return True


def plan_roboflow(cfg, cat, req):
    from allyolo import roboflow as RF
    ref = str(req.get("ref") or "").strip()
    try:
        ws, proj, ver = RF.parse_ref(ref)
    except RF.RoboflowError as e:
        raise PlanError(str(e))
    task = str(req.get("task") or "auto")
    if task not in ("auto", "detect", "segment", "classify"):
        raise PlanError("Choose detection, segmentation, classification or Auto.")
    key = str(req.get("key") or "").strip() or RF.saved_key(cfg)
    if not key:
        raise PlanError("Paste your Roboflow API key (Roboflow: Settings, then API keys).")
    version = req.get("version")
    if version not in (None, ""):
        try:
            ver = int(version)
        except (TypeError, ValueError):
            raise PlanError("The version is a number.")
    cmd = [sys.executable, "-m", "allyolo.cli", "get-roboflow", f"{ws}/{proj}" + (f"/{ver}" if ver else ""), "--task", task]
    RF.root(cfg).mkdir(parents=True, exist_ok=True)
    step = {"key": "get", "title": f"Download {proj} from Roboflow", "kind": "cmd", "detail": f"{ws}/{proj}",
            "env_extra": {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1", "ROBOFLOW_API_KEY": key,
                          # saved by the job once Roboflow has accepted it, so a wrong key is not kept
                          **({"ROBOFLOW_REMEMBER": "1"} if req.get("remember") and str(req.get("key") or "").strip() else {})},
            "cmds": [(cmd, str(cfg.root))]}
    return [step], [], f"{proj} (Roboflow)", {"id": f"rf:{ws}/{proj}", "roboflow": True}


def plan_openimages(cfg, cat, req):
    """Chosen classes of Open Images V7 -> one `allyolo get-openimages` job."""
    from allyolo import openimages as OI
    kind = "labels" if req.get("kind") == "labels" else "boxes"
    wanted = [str(c) for c in (req.get("classes") or []) if str(c).strip()]
    try:
        cls = OI.find(cfg, wanted, kind)
    except OI.OpenImagesError as e:
        raise PlanError(str(e))
    splits = [s for s in OI.SPLITS if s in (req.get("splits") or ["train", "validation"])]
    if not splits:
        raise PlanError("Choose at least one split.")
    if kind == "labels" and "train" not in splits:
        raise PlanError("A classification dataset needs the train split.")
    try:
        limit = int(req.get("limit") or 0)
    except (TypeError, ValueError):
        raise PlanError("The limit is a number (0: all the pictures).")
    names = [c["name"] for c in cls]
    name = OI.safe_name(req.get("name") or "-".join(n.lower() for n in names[:4]) + ("-boxes" if kind == "boxes" else "-labels"))
    cmd = [sys.executable, "-m", "allyolo.cli", "get-openimages", *[c["id"] for c in cls], "--split", *splits, "--limit", str(limit), "--name", name]
    if kind == "labels":
        cmd.append("--labels")
    if req.get("group_of") is False:
        cmd.append("--no-group-of")
    if req.get("depiction") is False:
        cmd.append("--no-depiction")
    OI.root(cfg).mkdir(parents=True, exist_ok=True)
    warnings = []
    kept = OI.index_info(cfg)["lists"].get(kind, {})
    first = [s for s in splits if any(c["id"] not in kept.get(s, []) for c in cls)]
    if first:
        mb = sum(OI.LIST_MB[kind][s] for s in first)
        warnings.append(f"The first time, Google's list of {', '.join(first)} is read (about {mb / 1000:.1f} GB, not saved; only the rows of "
                        "these classes are kept, so the next time is quick).")
    step = {"key": "get", "title": f"Download {', '.join(names)} from Open Images", "kind": "cmd", "detail": f"{len(names)} classes, {', '.join(splits)}",
            "env_extra": {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1"}, "cmds": [(cmd, str(cfg.root))]}
    return [step], warnings, f"{', '.join(names)} (Open Images)", {"id": f"oi:{name}", "name": name, "openimages": True}


def plan_oid_import(cfg, cat, req):
    """A folder the OIDv4 ToolKit wrote -> one `allyolo import-oid` job."""
    from allyolo import openimages as OI
    folder = str(req.get("folder") or "").strip()
    if not folder or not Path(os.path.expanduser(folder)).is_dir():
        raise PlanError("Choose the OID folder the OIDv4 ToolKit wrote (it holds Dataset/train, Dataset/validation …).")
    cmd = [sys.executable, "-m", "allyolo.cli", "import-oid", folder]
    name = OI.safe_name(req.get("name")) if req.get("name") else None
    if name:
        cmd += ["--name", name]
    OI.root(cfg).mkdir(parents=True, exist_ok=True)
    step = {"key": "get", "title": "Convert an OIDv4 ToolKit folder", "kind": "cmd", "detail": folder,
            "env_extra": {"ALLYOLO_HOME": str(cfg.root), "PYTHONUNBUFFERED": "1"}, "cmds": [(cmd, str(cfg.root))]}
    return [step], [], f"OIDv4 ToolKit folder {Path(folder).name}", {"id": f"oid:{folder}", "openimages": True}
