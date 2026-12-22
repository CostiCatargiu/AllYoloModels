"""allyolo command line interface."""
import argparse
import os
import sys
import time
from pathlib import Path

import yaml

from allyolo import __version__
from allyolo import compare as CMP
from allyolo import console as C
from allyolo import data as D
from allyolo import envs as E
from allyolo.backends import get_backend
from allyolo.backends.base import Job, now
from allyolo.catalog import Catalog
from allyolo.config import Config
from allyolo.runs import Run, list_runs, resolve_run

EPILOG = """examples:
  allyolo models                                   list every model AllYolo can run
  allyolo doctor                                   check environments, GPUs and repositories
  allyolo train yolo12x --data weapons --epochs 80 --name paper
  allyolo val last --split test                    evaluate the last trained model on the test split
  allyolo val yolov8m yolo11m yolo12m --data weapons --split test     several models, one comparison
  allyolo predict last --source video.mp4 --save
  allyolo predict yolov8n --source video.mp4 --show            live window
  allyolo export last --format onnx
  allyolo serve                                    web app: live inference with adjustable parameters
  allyolo compare --data weapons --split test --out results/table.tex
"""


# ----------------------------------------------------------------------------- helpers
def parse_sets(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--set expects key=value, got '{it}'")
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = yaml.safe_load(v)
        except yaml.YAMLError:
            out[k.strip()] = v
    return out


def find_run_of_file(path):
    for d in Path(path).resolve().parents:
        if (d / "manifest.json").exists():
            return Run(d)
    return None


def resolve_model(cfg, cat, ref, arch=None):
    """-> (spec, weights or None for pretrained, label, source train run or None)."""
    p = Path(os.path.expanduser(ref))
    spec = cat.get(ref) if not p.exists() else None
    if spec is not None:
        cat.require(spec["name"])
        return spec, None, spec["name"], None
    if p.is_file() and p.suffix in (".onnx", ".engine"):
        from allyolo import exporting as EXP
        meta = EXP.sidecar(p)
        if not meta:
            raise SystemExit(f"{p.name} was not converted by AllYolo (the {p.name}.json file next to it is missing). Convert it again with `allyolo export`.")
        return cat.require(arch or meta["model"]), str(p.resolve()), EXP.label(meta), None
    if p.is_file():
        run = find_run_of_file(p)
        if arch:
            spec = cat.require(arch)
        elif run and run.read().get("model"):
            spec = cat.require(run.read()["model"])
        else:
            spec = cat.guess_family_from_weights(p)
            if spec is None:
                raise SystemExit(f"cannot tell which model '{p.name}' is. Add --arch <model name>, e.g. --arch yolo12x")
        return spec, str(p.resolve()), spec["name"], run
    if p.is_dir():
        from allyolo.backends import hf as HF
        if HF.is_model_folder(p):                  # a Hugging Face model saved with save_pretrained() (a fine-tuned DETR, say)
            spec = cat.get(arch) if arch else None
            if spec is None or spec.get("backend") != "transformers":
                fam = HF.family_of_folder(p)
                spec = cat.get(cat.names(fam)[0]) if fam else None
            if spec is None:
                raise SystemExit(f"{p.name} is a Hugging Face model of a kind AllYolo does not run. It runs DETR, Deformable DETR, "
                                 "Conditional DETR, YOLOS, RT-DETRv2 and D-FINE.")
            return cat.require(spec["name"]), str(p.resolve()), f"{spec['title']} · {p.name}", None
    run = resolve_run(cfg, ref, "train")
    if run is None:
        raise SystemExit(f"'{ref}' is not a model name, a weights file or a train run. See `allyolo models` / `allyolo runs`.")
    man = run.read()
    spec = cat.require(arch or man["model"])
    w = run.best_weights
    if w is None:
        raise SystemExit(f"train run {run.path.name} has no weights (status: {man.get('status')})")
    label = man.get("label") or man["model"]
    return spec, str(w.resolve()), label, run


def resolve_weights_arg(cfg, cat, ref):
    if ref is None:
        return None
    p = Path(os.path.expanduser(ref))
    if p.is_file():
        return str(p.resolve())
    run = resolve_run(cfg, ref, "train")
    if run and run.best_weights:
        return str(run.best_weights.resolve())
    raise SystemExit(f"--weights: '{ref}' is neither a file nor a train run with weights")


def summarize_metrics(m, title="Metrics"):
    if not m:
        return
    if m.get("top1") is not None:                   # a classifier
        pairs = [("top-1 accuracy", f"{m['top1']:.4f}"), ("top-5 accuracy", f"{m['top5']:.4f}" if m.get("top5") is not None else "–")]
        sp = m.get("speed_ms") or {}
        if sp:
            pairs.append(("speed (ms/img)", ", ".join(f"{k} {v:.2f}" for k, v in sp.items())))
        mi = m.get("model_info") or {}
        if mi.get("params"):
            pairs.append(("params", f"{mi['params'] / 1e6:.2f} M"))
        if m.get("best_epoch") is not None:
            pairs.append(("best epoch", f"{m['best_epoch']} of {m.get('epochs_run')}"))
        C.kv(pairs, title)
        per = m.get("per_class") or {}
        if per and len(per) <= 100:
            C.table(["class", "top-1", "pictures"], [[C.esc(k), f"{v.get('top1', 0):.3f}", v.get("instances", "")] for k, v in per.items()],
                    align=["left", "right", "right"])
        return
    rows = [("precision", m.get("precision")), ("recall", m.get("recall")), ("mAP50", m.get("mAP50")), ("mAP50-95", m.get("mAP50_95"))]
    pairs = [(k, f"{v:.4f}" if isinstance(v, (int, float)) else "–") for k, v in rows]
    sp = m.get("speed_ms") or {}
    if sp:
        pairs.append(("speed (ms/img)", ", ".join(f"{k} {v:.1f}" for k, v in sp.items())))
    mi = m.get("model_info") or {}
    if mi.get("params"):
        pairs.append(("params / GFLOPs", f"{mi['params'] / 1e6:.2f} M / {mi.get('gflops', '–')}"))
    if m.get("best_epoch") is not None:
        pairs.append(("best epoch", f"{m['best_epoch']} of {m.get('epochs_run')}"))
    C.kv(pairs, title)
    per = m.get("per_class") or {}
    if per:
        C.table(["class", "P", "R", "mAP50", "mAP50-95", "instances"],
                [[C.esc(k), f"{v.get('precision', 0):.3f}", f"{v.get('recall', 0):.3f}", f"{v.get('mAP50', 0):.3f}",
                  f"{v.get('mAP50_95', 0):.3f}", v.get("instances", "")] for k, v in per.items()],
                align=["left", "right", "right", "right", "right", "right"])


def execute(cfg, cat, task, spec, weights, label, args, data_ref=None, split=None, source=None, src_run=None):
    """Create the run, resolve the dataset, call the backend, store the result. Returns (run, result)."""
    d = cfg.defaults
    params = {
        "imgsz": args.imgsz or spec.get("imgsz") or d["imgsz"], "device": str(args.device if args.device is not None else d["device"]),
    }
    if task in ("train", "val"):
        params["batch"] = args.batch or d["batch"]
    if task == "train":
        params.update(epochs=args.epochs or d["epochs"], workers=args.workers if args.workers is not None else d["workers"],
                      patience=args.patience, seed=args.seed)
    if task == "val":
        params.update(conf=args.conf if args.conf is not None else d["val_conf"], iou=args.iou if args.iou is not None else d["val_iou"])
    if task == "predict":
        params.update(conf=args.conf if args.conf is not None else d["predict_conf"],
                      iou=args.iou if args.iou is not None else d["predict_iou"],
                      overlay={"show": bool(args.show), "save": bool(args.save), "info": not args.no_info,
                               "classes": args.classes, "count": args.count, "font_size": args.font_size,
                               "font_thickness": args.font_thickness, "line_spacing": args.line_spacing, "top": args.top,
                               "box_thickness": args.box_thickness, "label_size": args.label_size,
                               "hide_labels": args.hide_labels, "hide_conf": args.hide_conf})
    if task == "export":
        params.update(format=args.format, half=True if args.half else None, int8=True if args.int8 else None,
                      dynamic=True if args.dynamic else None)
    env = cfg.env(spec["env"])
    from allyolo.config import needs_own_env
    if needs_own_env(cat.families.get(spec["family"], spec)) and env["source"].startswith("current python") and not args.dry_run:
        raise SystemExit(f"{spec['title']} needs its own environment '{spec['env']}': allyolo setup {spec['env']} --yes")
    if spec["backend"] == "ultralytics" and weights is None:
        weights = spec["weights"]
    run = None
    ds_name = None
    hold = getattr(args, "holdout", None)
    if task == "train" and data_ref and not D.is_builtin(cfg, data_ref):
        pre = D.resolve(cfg, data_ref)[2]                    # check before anything is created or downloaded
        if pre.get("task") == "classify" and not D.has_val(pre):
            raise SystemExit(f"classification dataset '{pre['name']}' has no val/ (or valid/, test/) folder with one sub-folder per class")
        if not D.has_val(pre) and not hold:
            v = pre["splits"].get("val")
            raise SystemExit(f"dataset '{pre['name']}' has no validation pictures ({'no val split in its data.yaml' if not v else v['path'] + ' does not exist' if not v['exists'] else v['path'] + ' is empty'}). "
                             "Add --holdout 0.1 to set aside 10% of the training pictures for validation.")
    if not args.dry_run:
        tag = getattr(args, "name", None)
        ds_name = (Path(data_ref).stem if D.is_builtin(cfg, data_ref) else cfg.dataset_path(data_ref)[1]) if data_ref else None
        run = Run.create(cfg, task, label.split(" ")[0], ds_name, tag)
    data_path, data_info = None, None
    if data_ref and D.is_builtin(cfg, data_ref):
        if spec["backend"] not in ("ultralytics", "torchvision"):
            raise SystemExit(f"{data_ref} is an Ultralytics example dataset: it works with the Ultralytics and torchvision families only")
        data_path, ds_name = data_ref, Path(data_ref).stem          # Ultralytics downloads it by itself
        data_info = {"name": ds_name, "source": data_ref, "builtin": True, "nc": None, "names": None, "splits": {}}
    elif data_ref:
        data_path, ds_name, data_info = D.resolve(cfg, data_ref, run.path if run else None)
        if task == "val":
            D.check_split(data_info, split)
        if task == "train" and hold and not D.has_val(data_info) and run:
            data_info = D.holdout(data_path, data_info, hold)
            h = data_info["holdout"]
            C.info(f"no validation pictures in '{ds_name}': {h['val']:,} of the {h['val'] + h['train']:,} training pictures "
                   f"set aside for validation (lists in the run folder; the dataset is not changed)")
    job = Job(task=task, spec=spec, weights=weights, run=run, env=env, data=str(data_path) if data_path else None,
              data_info=data_info, split=split or "val", source=source, params=params,
              overrides=parse_sets(args.set), extra_args=args.extra, dry_run=args.dry_run)
    C.rule(C.esc(f"{task} · {label}" + (f" · {ds_name}" + (f" / {split}" if task == 'val' else "") if ds_name else "")))
    if run:
        run.update(model=spec["name"], family=spec["family"], label=label, backend_name=spec["backend"], weights=weights,
                   source_run=src_run.path.name if src_run else None, params=params, overrides=job.overrides,
                   extra_args=args.extra, split=split if task == "val" else None, source=source,
                   dataset_info=data_info, env=env)
    t0 = time.time()
    backend = get_backend(spec, cfg)
    try:
        res = backend.run(job)
    except SystemExit as e:
        if run:
            run.update(status="error", finished=now(), error=str(e))
        raise
    if args.dry_run:
        return None, res
    dur = round(time.time() - t0, 1)
    run.update(status=res.get("status"), finished=now(), seconds=dur, error=res.get("error"),
               result={k: v for k, v in res.items() if k not in ("metrics",)})
    if res.get("status") == "ok":
        C.ok(f"{task} finished in {dur:.0f}s  →  {C.esc(run.path)}")
    else:
        C.err(f"{task} {res.get('status')}: {C.esc(res.get('error') or '')}  (log: {C.esc(run.path / 'logs' / 'backend.log')})")
    return run, res


# ----------------------------------------------------------------------------- commands
def cmd_models(cfg, cat, a):
    rows = []
    for fam, f in cat.families.items():
        if a.family and fam != a.family:
            continue
        names = cat.names(fam)
        st = f.get("status", "ready")
        env = f.get("env", "–")
        rows.append([f.get("title", fam), str(f.get("year", "")), f.get("backend", "–"), env,
                     ", ".join(names), "[green]ready[/]" if st == "ready" else f"[yellow]{st}[/]"])
    C.table(["family", "year", "backend", "env", "models", "status"], rows, title="Model catalog")
    C.info("[dim]Names are case-insensitive; 'yolov12x' = 'yolo12x', 'yolov9c' = 'yolov9-c'. Add families in allyolo.yaml (families:).[/]")


def cmd_info(cfg, cat, a):
    spec = cat.require(a.model)
    env = cfg.env(spec["env"])
    pairs = [(k, C.esc(spec.get(k))) for k in ("name", "title", "family", "backend", "env", "weights", "weights_url", "cfg", "hyp")
             if spec.get(k)]
    pairs.append(("interpreter", C.esc(env["python"]) + f" [dim]({C.esc(env['source'])})[/]"))
    if env.get("pythonpath"):
        pairs.append(("pythonpath", C.esc(", ".join(env["pythonpath"]))))
    if spec.get("notes"):
        pairs.append(("notes", C.esc(spec["notes"].strip())))
    C.kv(pairs, spec["title"])


def cmd_datasets(cfg, cat, a):
    ds = cfg.datasets()
    if not ds:
        C.warn("no datasets configured. Add them to allyolo.yaml under `datasets:` (name: path/to/data.yaml).")
        return
    rows = []
    for name, v in ds.items():
        try:
            _, _, info = D.resolve(cfg, name)
            sp = info["splits"]
            rows.append([name, str(info["nc"]), *[f"{sp[s]['images']:,}" if s in sp else "–" for s in ("train", "val", "test")],
                         C.esc(", ".join(info["names"] or [])[:60]), C.esc(info["source"])])
        except SystemExit as e:
            rows.append([name, "–", "–", "–", "–", f"[red]{C.esc(e)}[/]", C.esc(v["path"])])
    C.table(["name", "classes", "train", "val", "test", "class names", "data.yaml"], rows, title="Datasets")


def cmd_train(cfg, cat, a):
    if not a.data:
        raise SystemExit("--data is required for training")
    runs = []
    for ref in a.models:
        spec = cat.require(ref)
        weights = "" if a.scratch else resolve_weights_arg(cfg, cat, a.weights)
        label = spec["name"] + (f" [{a.name}]" if a.name else "")
        run, res = execute(cfg, cat, "train", spec, weights, label, a, data_ref=a.data)
        if run:
            summarize_metrics(res.get("metrics"), "Best validation metrics")
            C.info(f"next: [bold]allyolo val {run.path.name} --split test[/]")
            runs.append(run)
    return 0 if all(r.read().get("status") == "ok" for r in runs) else 1


def cmd_get_data(cfg, cat, a):
    from allyolo import benchmarks as B
    if a.dataset and a.delete:
        B.delete(cfg, a.dataset)
        C.ok(f"deleted {a.dataset}")
        return 0
    if not a.dataset:
        st = B.status(cfg)
        C.table(["id", "dataset", "task", "pictures", "download", "state"],
                [[d["id"], d["title"], d["task"], d["images"], f"{d['gb']:g} GB", "ready" if d["ready"] else ("manual" if d["how"] == "import" else "")]
                 for d in st["datasets"]], align=["left", "left", "left", "right", "right", "left"])
        C.info(f"folder: {st['root']}  ·  free: {st['free_gb']} GB")
        return 0
    B.get(cfg, a.dataset, a.file)
    return 0


def cmd_get_roboflow(cfg, cat, a):
    from allyolo import roboflow as RF
    try:
        dest, meta = RF.get(cfg, a.ref, task=a.task, version=a.version)
    except RF.RoboflowError as e:
        raise SystemExit(RF.clean(e))
    C.ok(f"{meta['title']} v{meta['version']} ({RF.TASK_WORD[meta['task']]}, {meta['images']:,} pictures): {dest}")
    return 0


def cmd_get_openimages(cfg, cat, a):
    from allyolo import openimages as OI
    kind = "labels" if a.labels else "boxes"
    if a.list is not None:
        word = a.list.lower()
        found = [c for c in OI.classes(cfg, kind) if word in c["name"].lower()]
        for c in found[:200]:
            print(f"{c['name']:40s} {c['id']}")
        C.info(f"{len(found):,} {'box ' if kind == 'boxes' else ''}classes" + (f" with '{a.list}'" if a.list else "") + (" (first 200 shown)" if len(found) > 200 else ""))
        return 0
    wanted = [w for c in a.classes for w in c.split(",")]
    if not wanted:
        raise SystemExit("name the classes, for example: allyolo get-openimages Cat Dog --limit 300 (or --list cat to search)")
    try:
        dest, meta = OI.get(cfg, wanted, kind=kind, splits=a.split, limit=a.limit, name=a.name,
                            group_of=not a.no_group_of, depiction=not a.no_depiction)
    except OI.OpenImagesError as e:
        raise SystemExit(str(e))
    per = ", ".join(f"{k} {v:,}" for k, v in meta["splits"].items())
    C.ok(f"{meta['title']} ({'detection' if kind == 'boxes' else 'classification'}, {per}): {dest}")
    if any(meta["missing"].values()):
        C.info(f"{sum(meta['missing'].values()):,} pictures are no longer in the bucket and were left out.")
    return 0


def cmd_import_oid(cfg, cat, a):
    from allyolo import openimages as OI
    try:
        dest, meta = OI.import_oid(cfg, a.folder, name=a.name)
    except OI.OpenImagesError as e:
        raise SystemExit(str(e))
    C.ok(f"{len(meta['classes'])} classes, {meta['images']:,} pictures ({', '.join(f'{k} {v:,}' for k, v in meta['splits'].items())}): {dest}")
    return 0


def cmd_check_data(cfg, cat, a):
    from allyolo import dsinspect as DI
    out = DI.scan(cfg, a.dataset, force=a.again, on_progress=(lambda f, t: None))
    s = out["summary"]
    C.rule(f"{s['name']}  ({s['task']}, {s['nc']} classes)")
    for n in s["notes"]:
        C.warn(n)
    C.table(["split", "pictures", "with objects", "empty", "no label file", "objects"],
            [[x["id"], x["images"], x["labeled"], x["empty"], x["nolabel"], x["boxes"]] for x in s["splits"]],
            align=["left"] + ["right"] * 5)
    metric = "images" if s["task"] == "classify" else "boxes"
    sids = [x["id"] for x in s["splits"]]
    C.table(["class"] + sids, [[c["name"]] + [c[metric].get(k, 0) for k in sids] for c in s["classes"]],
            title=f"{'pictures' if metric == 'images' else 'objects'} per class", align=["left"] + ["right"] * len(sids))
    if not s["issues"]:
        C.ok("no problem found")
    for i in s["issues"]:
        fn = C.err if i["severity"] == "error" else C.warn if i["severity"] == "warning" else C.info
        where = ", ".join(f"{k} {v}" for k, v in (i.get("by_split") or {}).items() if v)
        fn(f"{i['title']}: {i['count']}" + (f" ({where})" if where else ""))
        if a.list:
            rs = [r for r in out["records"] if i["code"] in r["i"]][:a.list]
            for r in rs:
                print(f"      {r['s']}/{r['n']}")
            for e in (i.get("examples") or [])[:a.list]:
                print(f"      {e}")
    if a.near is not None:
        from allyolo import dsleak as DL
        r = DL.check(cfg, a.dataset, a.near, with_keys=bool(a.list))
        C.rule(f"near-identical pictures across the splits (dHash, up to {r['threshold']} bits)")
        print(f"  {r['pictures']:,} pictures in {r['groups']:,} groups: {r['singletons']:,} alone, the largest {r['largest']:,}, on average {r['mean']}")
        if not r["crossing"]:
            C.ok("no group of near-identical pictures crosses a split")
        else:
            C.warn(f"{r['crossing']:,} groups cross a split: " + ", ".join(f"{v:,} in {k}" for k, v in r["leaking"].items())
                   + " have a near-copy in an earlier split")
            C.info("shared: " + ", ".join(f"{k} {v:,}" for k, v in r["pairs"].items()))
            for k in (r.get("_keys") or [])[:a.list]:
                print(f"      {k}")
            C.info("a leakage-free copy: Datasets page > Edit and export, or export-data with \"near\": {\"group\": true} / {\"skip_leak\": true}")
    return 1 if any(i["severity"] == "error" for i in s["issues"]) else 0


def cmd_web_images(cfg, cat, a):
    from allyolo import webimages as W
    try:
        W.run_spec(a.spec)
    except W.WebError as e:
        raise SystemExit(str(e))


def cmd_export_data(cfg, cat, a):
    import json as _json
    from allyolo import dsinspect as DI
    DI.export(cfg, _json.loads(Path(a.spec).read_text()))
    return 0


def cmd_bench_models(cfg, cat, a):
    import time as _t
    from allyolo import benchmarks as B
    data = a.data
    if data in B.BY_ID:
        d = B.BY_ID[data]
        if not B.marker(cfg, d):
            raise SystemExit(f"{d['title']} is not downloaded yet: allyolo get-data {data}")
        data = str(B.ref_of(cfg, d))
    name = a.bench_name or ("bench-" + _t.strftime("%Y%m%d-%H%M%S"))
    s = B.run(cfg, cat, data, a.models, name, split=a.split, device=a.device, imgsz=a.imgsz, batch=a.batch, own_size=not a.same_size)
    rows = []
    for r in s["rows"]:
        m = r.get("metrics") or {}
        main = m.get("top1") if s["task"] == "classify" else (r.get("mask") or {}).get("mAP50_95") if s["task"] == "segment" else \
            (r.get("pose") or {}).get("mAP50_95") if s["task"] == "pose" else m.get("mAP50_95")
        sec = m.get("top5") if s["task"] == "classify" else ((r.get("mask") if s["task"] == "segment" else r.get("pose") if s["task"] == "pose" else m) or {}).get("mAP50")
        rows.append([r["model"], r.get("status"), f"{main:.4f}" if main is not None else "–", f"{sec:.4f}" if sec is not None else "–",
                     f"{r['published']:g}" if r.get("published") is not None and s.get("comparable") else "–",
                     f"{(r.get('speed_ms') or {}).get('inference', 0):.1f}" if r.get("speed_ms") else "–"])
    C.table(["model", "status", "top-1" if s["task"] == "classify" else "mAP50-95", "top-5" if s["task"] == "classify" else "mAP50",
             "published", "ms/img"], rows, align=["left", "left", "right", "right", "right", "right"])
    if (s.get("classes") or {}).get("note"):
        C.info(s["classes"]["note"])
    if not s.get("comparable"):
        C.info("The published figures are measured on COCO val2017 / ImageNet val, so they are not compared here.")
    C.info(f"saved: {B.bench_dir(cfg) / name / 'summary.json'}")
    return 0


def coco_classes(cfg, data_ref, split):
    """An official COCO-trained model on a dataset with other class numbers (Pascal VOC, Argoverse ...): the same pictures
    with the classes matched to COCO's by name, or a warning when they cannot be."""
    from allyolo import benchmarks as B
    if data_ref in B.BY_ID and B.marker(cfg, B.BY_ID[data_ref]):
        data_ref = str(B.ref_of(cfg, B.BY_ID[data_ref]))
    try:
        _, _, info = D.resolve(cfg, data_ref)
    except (Exception, SystemExit):  # noqa: the validation reports a dataset it cannot read
        return data_ref
    plan = B.class_plan(info.get("names"), info.get("task") or ("pose" if info.get("kpt_shape") else "detect"))
    if plan["mode"] == "map":
        C.info(plan["note"])
        return str(B.coco_view(cfg, info, split, plan["map"]))
    if plan["mode"] == "different":
        C.warn(plan["note"])
    return data_ref


def cmd_val(cfg, cat, a):
    runs, bad = [], 0
    for ref in a.models:
        spec, weights, label, src = resolve_model(cfg, cat, ref, a.arch)
        if a.weights:
            weights = resolve_weights_arg(cfg, cat, a.weights)
        data_ref = a.data or (src.read().get("dataset_info", {}).get("source") if src else None)
        if not data_ref:
            raise SystemExit("--data is required (only a train run remembers its dataset)")
        official = src is None and not a.weights and cat.get(ref) is not None and not Path(ref).suffix and os.sep not in ref
        if official:                                  # a model name: the official weights, COCO's classes
            data_ref = coco_classes(cfg, data_ref, a.split)
        run, res = execute(cfg, cat, "val", spec, weights, label, a, data_ref=data_ref, split=a.split, src_run=src)
        if run:
            summarize_metrics(res.get("metrics"), C.esc(f"{label} · {a.split}"))
            runs.append(run)
            bad += res.get("status") != "ok"
    if len(runs) > 1:
        CMP.render(CMP.collect(cfg, [r.path.name for r in runs]))
    return 1 if bad else 0


def cmd_predict(cfg, cat, a):
    spec, weights, label, src = resolve_model(cfg, cat, a.model, a.arch)
    if a.weights:
        weights = resolve_weights_arg(cfg, cat, a.weights)
    source = a.source
    if not (source.isdigit() or "://" in source):
        source = str(Path(source).expanduser().resolve())
        if not Path(source).exists():
            raise SystemExit(f"source not found: {source}")
    run, res = execute(cfg, cat, "predict", spec, weights, label, a, source=source, src_run=src)
    if run and res.get("status") == "ok":
        if res.get("preds"):
            C.ok(f"{res.get('n')} predictions → {C.esc(res['preds'])}")
        sp = res.get("speed") or {}
        if sp.get("avg_fps"):
            C.ok(f"{sp['frames']} frames, average {sp['avg_ms']} ms/frame = {sp['avg_fps']} FPS (model time only)")
        if a.save:
            C.ok(f"annotated output → {C.esc(sp.get('output') or res.get('save_dir'))}")
    return 0 if (run is None or res.get("status") == "ok") else 1


def cmd_serve(cfg, cat, a):
    try:
        import uvicorn
        import fastapi  # noqa: F401
    except ImportError:
        raise SystemExit("the web app needs FastAPI and uvicorn:  pip install fastapi \"uvicorn[standard]\"   (or: pip install -e \".[web]\")")
    from allyolo.web.app import STATIC, create_app
    dev = [f"http://localhost:{p}" for p in (5173, 5174)] + [f"http://127.0.0.1:{p}" for p in (5173, 5174)] if a.dev else []
    app = create_app(cfg, cat, dev_origins=dev)
    url = f"http://{a.host}:{a.port}"
    C.rule("AllYolo web")
    C.kv([("address", url), ("project", C.esc(cfg.root)),
          ("frontend", "built" if (STATIC / "index.html").exists() else "[yellow]not built (cd web && npm install && npm run build)[/]")])
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        C.warn("listening beyond localhost: anyone who can reach this port can run models and read the allowed folders")
    if not a.no_browser and (STATIC / "index.html").exists():
        import threading
        import webbrowser
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


def _formats(text):
    out = [x.strip().lower() for x in str(text or "onnx").replace("tensorrt", "engine").split(",") if x.strip()]
    bad = [x for x in out if x not in ("onnx", "engine")]
    return out, bad


def cmd_export(cfg, cat, a):
    from allyolo import exporting as EXP
    fmts, bad = _formats(a.format)
    if not bad and not a.native:
        spec, weights, label, src = resolve_model(cfg, cat, a.model, a.arch)
        if weights and weights.endswith((".onnx", ".engine")):
            C.err("this file is already converted")
            return 1
        req = {"model": spec["name"], "formats": fmts, "half": not a.fp32, "imgsz": a.imgsz, "device": a.device, "weights": weights}
        try:
            files = EXP.run_export(cfg, cat, req)
        except EXP.ExportError as e:
            C.err(str(e))
            return 1
        for f in files:
            C.ok(f"{EXP.FORMATS[f['format']]['title']}: {C.esc(f['path'])}  ({f['mb']} MB)")
        C.info("run it with: allyolo predict <that file> --source <video>")
        return 0
    spec, weights, label, src = resolve_model(cfg, cat, a.model, a.arch)
    run, res = execute(cfg, cat, "export", spec, weights, label, a, src_run=src)
    if run and res.get("file"):
        C.ok(f"exported: {C.esc(res['file'])}")
    return 0 if (run is None or res.get("status") == "ok") else 1


def cmd_benchmark(cfg, cat, a):
    from allyolo import exporting as EXP
    fmts = ["pt", "onnx", "engine"] if not a.formats else [x.strip().lower() for x in a.formats.split(",") if x.strip()]
    fmts = ["engine" if x == "tensorrt" else x for x in fmts]
    wrong = [x for x in fmts if x not in ("pt", "onnx", "engine")]
    if wrong:
        C.err(f"unknown format: {', '.join(wrong)}. Use pt, onnx, engine.")
        return 1
    spec, weights, label, src = resolve_model(cfg, cat, a.model, a.arch)
    device = a.device if a.device not in (None, "") else str(cfg.defaults.get("device", "0"))
    imgsz = a.imgsz or cfg.defaults.get("imgsz", 640)
    variants = []
    try:
        for f in fmts:
            if f == "pt":
                variants.append("pt")
                continue
            half = not a.fp32
            p = EXP.dest_path(cfg, spec, f, half and device != "cpu", imgsz, EXP._source_weights(cfg, spec, weights)[1])
            if not p.is_file():
                C.warn(f"{p.name} does not exist yet: converting it first")
                EXP.run_export(cfg, cat, {"model": spec["name"], "formats": [f], "half": half, "imgsz": imgsz, "device": device, "weights": weights})
            variants.append(str(p))
        req = {"model": spec["name"], "source": a.source, "variants": variants, "frames": a.frames, "warmup": a.warmup, "imgsz": imgsz,
               "device": device, "weights": weights, "conf": a.conf if a.conf is not None else 0.25, "iou": a.iou if a.iou is not None else 0.7}
        res = EXP.run_bench(cfg, cat, req)
    except EXP.ExportError as e:
        C.err(str(e))
        return 1
    rows = res["rows"]
    print()
    head = f"{'format':<16}{'ms/frame':>10}{'p95':>8}{'FPS':>8}{'infer ms':>10}{'load s':>8}{'dets':>7}{'agree F1':>10}"
    print(head)
    print("-" * len(head))
    for r in rows:
        if r.get("error"):
            print(f"{r['label']:<16}  failed: {r['error']}")
            continue
        print(f"{r['label']:<16}{r['ms_mean']:>10.1f}{r['ms_p95']:>8.1f}{r['fps']:>8.1f}{r['inf_ms']:>10.1f}{r['load_s']:>8.1f}{r['dets_per_frame']:>7.1f}{r.get('f1', 0):>10.3f}")
    ok = [r for r in rows if not r.get("error")]
    if len(ok) > 1 and ok[0].get("baseline"):
        for r in ok[1:]:
            C.info(f"{r['label']} is {ok[0]['ms_mean'] / r['ms_mean']:.2f}x the speed of {ok[0]['label']}")
    out = cfg.root / "runs" / f"benchmark-{spec['name']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        import json as _j
        out.write_text(_j.dumps(res, indent=1))
        C.info(f"saved: {C.esc(str(out))}")
    except OSError:
        pass
    return 0


def cmd_runs(cfg, cat, a):
    runs = list_runs(cfg, a.task)[-a.limit:]
    rows = []
    for r in runs:
        m = r.read()
        met = r.metrics or {}
        st = m.get("status", "?")
        col = {"ok": "green", "error": "red", "running": "yellow", "interrupted": "yellow"}.get(st, "white")
        dur = m.get("seconds")
        rows.append([f"[dim]{r.path.name}[/]", m.get("task"), C.esc(m.get("label") or m.get("model")), m.get("dataset") or "–",
                     m.get("split") or "", f"[{col}]{st}[/]",
                     f"{met['mAP50_95']:.3f}" if isinstance(met.get("mAP50_95"), float) else "–",
                     f"{dur / 60:.1f} min" if dur else "–"])
    C.table(["run", "task", "model", "dataset", "split", "status", "mAP50-95", "time"], rows,
            title=f"Runs in {C.esc(cfg.runs_dir)}")


def cmd_show(cfg, cat, a):
    run = resolve_run(cfg, a.run)
    if run is None:
        raise SystemExit(f"run not found: {a.run}")
    m = run.read()
    pairs = [("path", C.esc(run.path)), ("status", m.get("status")), ("model", C.esc(m.get("label") or m.get("model"))),
             ("weights", C.esc(m.get("weights"))), ("dataset", m.get("dataset")), ("split", m.get("split")),
             ("params", C.esc(m.get("params"))), ("overrides", C.esc(m.get("overrides"))),
             ("started / finished", f"{m.get('started')} / {m.get('finished')}"),
             ("interpreter", C.esc((m.get("env") or {}).get("python"))),
             ("versions", C.esc((m.get("result") or {}).get("versions"))), ("command", C.esc(m.get("command")))]
    if m.get("error"):
        pairs.append(("error", f"[red]{C.esc(m['error'])}[/]"))
    C.kv([(k, v) for k, v in pairs if v not in (None, "None", "{}")], run.path.name)
    summarize_metrics(run.metrics)


def cmd_compare(cfg, cat, a):
    rows = CMP.collect(cfg, a.runs, task=a.task, dataset=a.data, split=a.split, latest=not a.all)
    CMP.render(rows, sort=a.sort, out=a.out, per_class=a.per_class, caption=a.caption)


def cmd_doctor(cfg, cat, a):
    return 1 if E.doctor(cfg, cat) else 0


def cmd_setup(cfg, cat, a):
    return E.setup(cfg, cat, a.env, python=a.python, yes=a.yes, torch_index=a.torch_index, ultralytics_spec=a.ultralytics)


# ----------------------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(prog="allyolo", description="Train, evaluate, run and compare YOLO-family detectors with one interface.",
                                epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-V", "--version", action="version", version=f"allyolo {__version__}")
    sub = p.add_subparsers(dest="cmd", metavar="command")

    def common(sp, task):
        sp.add_argument("--imgsz", type=int, help="image size (default from allyolo.yaml, 640)")
        sp.add_argument("--device", help="0, 0,1 or cpu")
        sp.add_argument("--set", action="append", metavar="KEY=VALUE", help="backend option, repeatable (e.g. --set cos_lr=true)")
        sp.add_argument("--dry-run", action="store_true", help="print what would run, run nothing")
        if task != "train":
            sp.add_argument("--arch", help="model name for a bare weights file whose name does not say it (e.g. --arch yolo12x)")
        if task != "export":
            sp.add_argument("--name", help="tag added to the run folder name")

    s = sub.add_parser("models", help="list the model catalog")
    s.add_argument("--family")
    s.set_defaults(fn=cmd_models)

    s = sub.add_parser("info", help="details of one model")
    s.add_argument("model")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("datasets", help="list datasets from allyolo.yaml with split sizes")
    s.set_defaults(fn=cmd_datasets)

    s = sub.add_parser("doctor", help="check environments, GPU, repositories")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("setup", help="create the Python environment (and clone the repository) of a backend")
    s.add_argument("env", help="environment name, see `allyolo doctor` (ultralytics, yolov12, yolov5, yolov7, yolov9)")
    s.add_argument("--python", help="interpreter for the new venv (e.g. python3.10)")
    s.add_argument("--torch-index", help="pip index for torch, e.g. https://download.pytorch.org/whl/cu121")
    s.add_argument("--ultralytics", default="ultralytics", help="pip spec for Ultralytics envs (e.g. 'ultralytics==8.3.200' or a path)")
    s.add_argument("--yes", action="store_true", help="execute (default: show the plan)")
    s.set_defaults(fn=cmd_setup)

    s = sub.add_parser("train", help="train one or more models")
    s.add_argument("models", nargs="+", help="model name(s), e.g. yolo12x yolo11x")
    s.add_argument("--data", help="dataset name from allyolo.yaml or a data.yaml path")
    s.add_argument("--epochs", type=int)
    s.add_argument("--batch", type=int)
    s.add_argument("--workers", type=int)
    s.add_argument("--patience", type=int, help="early-stopping patience (epochs)")
    s.add_argument("--seed", type=int)
    s.add_argument("--weights", help="start from these weights (file or train run) instead of the pretrained ones")
    s.add_argument("--scratch", action="store_true", help="train from scratch (no pretrained weights)")
    s.add_argument("--holdout", type=float, metavar="FRACTION",
                   help="the dataset has no validation pictures: set aside this share of the training pictures (e.g. 0.1)")
    common(s, "train")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("val", help="evaluate one or more models (mAP, per class, speed)")
    s.add_argument("models", nargs="+", help="model name, weights file, train run id, or 'last'")
    s.add_argument("--data", help="dataset (default: the dataset of the train run)")
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--batch", type=int)
    s.add_argument("--conf", type=float, help="confidence threshold (default 0.001, standard for mAP)")
    s.add_argument("--iou", type=float, help="NMS IoU (default 0.7)")
    s.add_argument("--weights", help="override the weights file")
    common(s, "val")
    s.set_defaults(fn=cmd_val)

    s = sub.add_parser("predict", help="run a model on images, a folder or a video")
    s.add_argument("model")
    s.add_argument("--source", required=True)
    s.add_argument("--conf", type=float)
    s.add_argument("--iou", type=float)
    s.add_argument("--save", action="store_true", help="save annotated images / video")
    s.add_argument("--show", action="store_true", help="live window (keys: q quit, space pause, i toggle info panel)")
    g = s.add_argument_group("what to draw")
    g.add_argument("--classes", nargs="+", metavar="CLASS", help="only these classes, by name or id (e.g. --classes knife pistol  or  --classes 0 2)")
    g.add_argument("--count", nargs="+", metavar="CLASS", help="show a live count per class in the panel (names/ids, or 'all')")
    g.add_argument("--no-info", action="store_true", help="hide the info panel (device, model, frames, FPS, ms/frame, counts)")
    g.add_argument("--font-size", type=float, help="panel text size, 1.0 = sized for a 1280 px wide frame (scales with resolution)")
    g.add_argument("--font-thickness", type=int, help="panel text thickness in px (default automatic)")
    g.add_argument("--line-spacing", type=int, help="distance between panel lines in px (default automatic)")
    g.add_argument("--top", type=int, help="panel offset from the top-left corner in px (default 20)")
    g.add_argument("--box-thickness", type=int, help="box line width in px (default automatic)")
    g.add_argument("--label-size", type=float, help="box label text size (default automatic)")
    g.add_argument("--hide-labels", action="store_true", help="do not write the class name on the boxes")
    g.add_argument("--hide-conf", action="store_true", help="do not write the confidence on the boxes")
    s.add_argument("--weights")
    common(s, "predict")
    s.set_defaults(fn=cmd_predict)

    s = sub.add_parser("serve", help="start the web app (pick a model, run it live, adjust parameters while it runs)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-browser", action="store_true", help="do not open the browser")
    s.add_argument("--dev", action="store_true", help="allow the Vite dev server (localhost:5173) to call the API")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("export", help="convert to ONNX / TensorRT engine (FP16 by default); other formats with --native")
    s.add_argument("model", help="model name, weights file or train run")
    s.add_argument("--format", default="onnx", help="onnx, engine (TensorRT) or onnx,engine. With --native: any format of the original exporter")
    s.add_argument("--fp32", action="store_true", help="full precision instead of FP16 (GPU only; always FP32 on the CPU)")
    s.add_argument("--native", action="store_true", help="use the original exporter of the model as it is (torchscript, tflite, ...)")
    s.add_argument("--half", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--int8", action="store_true")
    s.add_argument("--dynamic", action="store_true")
    common(s, "export")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("benchmark", help="speed test: the same video through PyTorch, ONNX and TensorRT")
    s.add_argument("model", help="model name, weights file or train run")
    s.add_argument("--source", required=True, help="a video file")
    s.add_argument("--formats", help="pt,onnx,engine (default: all three). Missing files are converted first")
    s.add_argument("--frames", type=int, default=200, help="timed frames per format (default 200)")
    s.add_argument("--warmup", type=int, default=30, help="frames before timing starts (default 30)")
    s.add_argument("--fp32", action="store_true", help="test the FP32 files instead of FP16")
    s.add_argument("--conf", type=float)
    s.add_argument("--iou", type=float)
    common(s, "export")
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("get-data", help="download a benchmark dataset (COCO, ImageNet, VOC ...) or list them")
    s.add_argument("dataset", nargs="?", help="dataset id (see the list without it)")
    s.add_argument("--file", help="ImageNet / xView: the archive or folder you downloaded")
    s.add_argument("--delete", action="store_true", help="delete the dataset instead")
    s.set_defaults(fn=cmd_get_data)

    s = sub.add_parser("get-roboflow", help="download a dataset from Roboflow (a Universe project or your own) for detection, segmentation or classification")
    s.add_argument("ref", help="the Roboflow link, or workspace/project or workspace/project/version")
    s.add_argument("--task", default="auto", choices=["auto", "detect", "segment", "classify"], help="what to train: auto takes the project's own type")
    s.add_argument("--version", type=int, help="version number (default: the one in the link, else the latest)")
    s.set_defaults(fn=cmd_get_roboflow)

    s = sub.add_parser("get-openimages", help="download chosen classes of Open Images V7 as a YOLO dataset (like the OIDv4 ToolKit)")
    s.add_argument("classes", nargs="*", help="class names or ids, e.g. Cat Dog 'Human face' (see --list)")
    s.add_argument("--labels", action="store_true", help="classification from the image-level labels (default: detection boxes)")
    s.add_argument("--split", nargs="+", default=["train", "validation"], choices=["train", "validation", "test"], help="default: train validation")
    s.add_argument("--limit", type=int, default=500, help="at most this many pictures per class and split (0: all)")
    s.add_argument("--name", help="folder name under datasets/openimages/ (default: from the classes)")
    s.add_argument("--no-group-of", action="store_true", help="leave out pictures with a group-of box (one box over several objects)")
    s.add_argument("--no-depiction", action="store_true", help="leave out pictures where the class is a drawing, toy or statue")
    s.add_argument("--list", nargs="?", const="", metavar="WORD", help="list the classes (whose name contains WORD) and stop")
    s.set_defaults(fn=cmd_get_openimages)

    s = sub.add_parser("import-oid", help="convert a folder downloaded by the OIDv4 ToolKit (OID/Dataset/...) to a YOLO dataset")
    s.add_argument("folder", help="the OID folder, OID/Dataset, or one split of it")
    s.add_argument("--name", help="folder name under datasets/openimages/")
    s.set_defaults(fn=cmd_import_oid)

    s = sub.add_parser("check-data", help="statistics and health check of a dataset (counts, classes, broken labels, leaks)")
    s.add_argument("dataset", help="dataset name, data.yaml or folder")
    s.add_argument("--list", type=int, default=0, metavar="N", help="show N pictures for each problem")
    s.add_argument("--again", action="store_true", help="read everything again (else the last check is reused while nothing changed)")
    s.add_argument("--near", type=int, nargs="?", const=5, metavar="BITS",
                   help="also look for near-identical pictures across the splits (frames of one video; dHash, default 5 bits)")
    s.set_defaults(fn=cmd_check_data)

    s = sub.add_parser("export-data", help="write a copy of a dataset with classes renamed / merged / dropped or new splits (JSON spec)")
    s.add_argument("spec", help="a JSON file, as the Datasets page writes it")
    s.set_defaults(fn=cmd_export_data)

    s = sub.add_parser("web-images", help="download openly licensed pictures from the web into a new dataset (JSON spec, as the Auto-label page writes it)")
    s.add_argument("spec", help="a JSON file: name, out, classes [{name, queries}], count, sources, licence")
    s.set_defaults(fn=cmd_web_images)

    s = sub.add_parser("bench-models", help="validate several models on one dataset, one after the other, in one table")
    s.add_argument("models", nargs="+")
    s.add_argument("--data", required=True, help="dataset: a benchmark id (coco-val2017, imagenet-val ...), a data.yaml or a folder")
    s.add_argument("--split", default="val")
    s.add_argument("--same-size", action="store_true", help="every model at --imgsz (default: each at the size its numbers were published for)")
    s.add_argument("--bench-name", help="benchmark id (default: a time stamp)")
    s.add_argument("--imgsz", type=int)
    s.add_argument("--device", help="0, 0,1 or cpu")
    s.add_argument("--batch", type=int)
    s.set_defaults(fn=cmd_bench_models)

    s = sub.add_parser("runs", help="list runs")
    s.add_argument("--task", choices=["train", "val", "predict", "export"])
    s.add_argument("--limit", type=int, default=30)
    s.set_defaults(fn=cmd_runs)

    s = sub.add_parser("show", help="details and metrics of one run")
    s.add_argument("run")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("compare", help="comparison table of evaluated runs (terminal / .md / .csv / .tex)")
    s.add_argument("runs", nargs="*", help="run ids (default: latest val run per model)")
    s.add_argument("--task", default="val", choices=["val", "train"])
    s.add_argument("--data")
    s.add_argument("--split")
    s.add_argument("--sort", default="mAP50_95", choices=["mAP50_95", "mAP50", "precision", "recall", "fps", "params_m"])
    s.add_argument("--out", help="write the table: .md, .csv or .tex")
    s.add_argument("--per-class", action="store_true")
    s.add_argument("--caption", help="LaTeX caption")
    s.add_argument("--all", action="store_true", help="every run, not only the latest per model")
    s.set_defaults(fn=cmd_compare)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = build_parser()
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return 0
    a.extra = extra
    for k in ("set", "dry_run", "name", "arch", "imgsz", "device", "batch", "epochs", "workers", "patience", "seed",
              "conf", "iou", "save", "show", "classes", "count", "font_size", "font_thickness", "line_spacing", "top",
              "box_thickness", "label_size", "hide_labels", "hide_conf", "no_info", "half", "int8", "dynamic", "format", "native", "fp32"):
        if not hasattr(a, k):
            setattr(a, k, None)
    cfg = Config()
    cat = Catalog(cfg)
    try:
        rc = a.fn(cfg, cat, a)
    except KeyboardInterrupt:
        C.err("interrupted")
        rc = 130
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
