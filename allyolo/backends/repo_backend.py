"""Original-repository backend (YOLOv5, YOLOv7, YOLOv9, GELAN): runs the authors' scripts from repos/<name>
with that repository's own environment. Commands come from the templates in catalog.yaml."""
import json
import os
import re
from pathlib import Path

from allyolo import console as C
from allyolo.backends.base import download, link_weights, now, run_process, show_command, write_metrics
from allyolo.parsers import parse_results_csv, parse_results_txt_v7, parse_val_table, yolo_txt_to_preds
from allyolo.runs import git_commit

_PH = re.compile(r"\{(\w+)\}")


def render(template, ctx):
    """Template tokens -> argv. Tokens whose placeholder is None are dropped; [flag, value] pairs drop together."""
    out = []

    def fill(tok):
        keys = _PH.findall(tok)
        if any(ctx.get(k) is None for k in keys):
            return None
        return _PH.sub(lambda m: str(ctx[m.group(1)]), tok)

    for item in template:
        if isinstance(item, list):
            vals = [fill(str(t)) for t in item]
            if all(v is not None for v in vals):
                out.extend(vals)
        else:
            v = fill(str(item))
            if v is not None:
                out.append(v)
    return out


PKG_DIR = Path(__file__).resolve().parent.parent
RUNNER = PKG_DIR / "runners" / "repo_predict_runner.py"


class RepoBackend:
    name = "repo"

    def __init__(self, cfg):
        self.cfg = cfg

    def repo_dir(self, spec, env):
        """Folder the scripts run from. `repo.sub` is a folder inside the checkout (YOLOv7 u7 keeps its code in seg/);
        `repo.separate` means another branch of the code, so an environment's own repository path does not apply to it."""
        r = spec["repo"]
        base = None
        if not r.get("separate"):
            if env.get("repo"):
                base = Path(os.path.expanduser(env["repo"]))
            else:
                user = (self.cfg.data.get("envs") or {}).get(spec["env"])
                if isinstance(user, dict) and user.get("repo"):
                    base = Path(os.path.expanduser(user["repo"]))
        base = base or self.cfg.repos_dir / r["dir"]
        return base / r["sub"] if r.get("sub") else base

    def pretrained(self, spec, task, dry):
        """Pretrained checkpoint for this model, downloaded once into weights/<family>/."""
        url = spec.get("train_weights_url") if task == "train" and spec.get("train_weights_url") else spec.get("weights_url")
        if not url:
            return spec.get("weights")
        dst = self.cfg.weights_dir / spec["family"] / Path(url).name
        if dry or dst.exists():
            return str(dst)
        try:
            return str(download(url, dst))
        except Exception as e:  # noqa
            raise SystemExit(f"could not download {url}: {e}\nDownload it manually to {dst} or pass --weights.")

    def prepare(self, job):
        spec, p = job.spec, job.params
        repo = self.repo_dir(spec, job.env)
        weights = job.weights
        if weights is None:
            weights = self.pretrained(spec, job.task, job.dry_run)
        job.runner_job = None
        if job.task == "predict" and not job.overrides.get("native"):
            wp = Path(str(weights)).expanduser() if weights else None
            if wp is not None and wp.exists():
                weights = str(wp.resolve())
            job.runner_job = {
                "task": "predict", "run_dir": str(job.run.path) if job.run else "<run>", "weights": weights,
                "family": spec["family"], "label": spec.get("name"), "source": job.source,
                "imgsz": p.get("imgsz"), "device": p.get("device"), "conf": p.get("conf"), "iou": p.get("iou"),
                "overlay": p.get("overlay"),
            }
            env_extra = {}
            if job.env.get("pythonpath"):
                env_extra["PYTHONPATH"] = os.pathsep.join(job.env["pythonpath"])
            return [job.env["python"], str(RUNNER), "<job.json>"], repo, env_extra, weights
        ctx = {
            "python": job.env["python"], "data": job.data, "weights": weights, "split": job.split,
            "cfg": spec.get("cfg"), "cfg_scratch": spec.get("cfg") if weights == "" else None,
            "hyp": spec.get("hyp"), "train_script": spec.get("train_script", "train.py"),
            "epochs": p.get("epochs"), "batch": p.get("batch"), "imgsz": p.get("imgsz"), "device": p.get("device"),
            "workers": p.get("workers"), "patience": p.get("patience"), "conf": p.get("conf"), "iou": p.get("iou"),
            "source": job.source, "format": p.get("format"),
            "project": str(job.run.path) if job.run else "<run>", "name": "backend",
        }
        ctx.update({k: v for k, v in job.overrides.items() if k != "script"})
        tmpl = (spec.get("commands") or {}).get(job.task)
        if not tmpl:
            if spec.get("task") in ("segment", "pose"):
                raise SystemExit(f"{spec['title']} runs on the Inference page; '{job.task}' through AllYolo is not set up for it yet.")
            raise SystemExit(f"{spec['title']}: task '{job.task}' is not defined in the catalog")
        cmd = render(tmpl, ctx)
        if job.overrides.get("script"):
            cmd[1] = job.overrides["script"]
        if job.task == "predict" and p.get("overlay", {}).get("show"):
            cmd.append("--view-img")
        cmd += job.extra_args
        env_extra = {}
        if job.env.get("pythonpath"):
            env_extra["PYTHONPATH"] = os.pathsep.join(job.env["pythonpath"])
        return cmd, repo, env_extra, weights

    @staticmethod
    def _move_foreign_caches(job):
        """YOLOv7 torch.load()s <split>/labels.cache; a numpy cache from Ultralytics/YOLOv5 makes it crash.
        Such a cache is renamed (never deleted); the tool that made it simply rebuilds it next time."""
        import time as _t
        for s in (job.data_info or {}).get("splits", {}).values():
            paths = s["path"] if isinstance(s["path"], list) else [s["path"]]
            for p in paths:
                p = Path(p)
                lab = Path(str(p).replace("/images", "/labels")) if p.is_dir() else None
                cache = lab.with_suffix(".cache") if lab else p.with_suffix(".cache")
                if not cache.is_file():
                    continue
                try:
                    import zipfile
                    is_torch = zipfile.is_zipfile(cache)          # torch.save writes a zip archive, np.save does not
                except Exception:  # noqa
                    is_torch = False
                if not is_torch:
                    dst = cache.with_name(cache.name + f".moved-{_t.strftime('%Y%m%d-%H%M%S')}")
                    cache.rename(dst)
                    C.warn(f"moved a non-YOLOv7 label cache aside: {C.esc(dst)}")

    def run(self, job):
        cmd, repo, env_extra, weights = self.prepare(job)
        if job.dry_run:
            if job.runner_job:
                C.kv([(k, C.esc(json.dumps(v))) for k, v in job.runner_job.items() if v not in (None, [], {})], "job (dry run)")
            show_command(cmd, repo)
            if not repo.is_dir():
                C.warn(f"repository not found at {C.esc(repo)} — run `allyolo setup {job.spec['env']}` first")
            return {"status": "dry-run"}
        if not repo.is_dir():
            raise SystemExit(f"{job.spec['title']} repository not found at {repo}\n  run: allyolo setup {job.spec['env']}")
        job.run.update(status="running", started=now(), weights_used=weights,
                       backend={"name": self.name, "env": job.env, "command": cmd, "repo": str(repo),
                                "repo_commit": git_commit(repo)})
        if job.spec.get("label_cache") == "foreign_aside":
            self._move_foreign_caches(job)
        if job.runner_job:
            jf = job.run.path / "job.json"
            jf.write_text(json.dumps(job.runner_job, indent=1))
            cmd[-1] = str(jf)
        show_command(cmd, repo)
        rc, text = run_process(cmd, cwd=repo, log_file=job.run.path / "logs" / "backend.log", env_extra=env_extra)
        if job.runner_job:
            rf = job.run.path / "result.json"
            res = json.loads(rf.read_text()) if rf.exists() else {"status": "error", "error": f"runner exited with {rc}, no result.json"}
            if rc == 130:
                res["status"] = "interrupted"
            return {"status": res.get("status"), "error": res.get("error"), "versions": res.get("versions"),
                    "seconds": res.get("seconds"), "names": res.get("names"), "preds": res.get("preds"),
                    "n": res.get("n"), "speed": res.get("speed"), "save_dir": res.get("save_dir")}
        status = "ok" if rc == 0 else ("interrupted" if rc == 130 else "error")
        out = {"status": status, "error": None if rc == 0 else f"exit code {rc} (see logs/backend.log)"}
        bdir = job.run.path / "backend"
        if job.task == "val":
            m = parse_val_table(text)
            if m:
                m["split"] = job.split
                out["metrics"] = write_metrics(job.run, m)
            elif status == "ok":
                C.warn("finished, but no metric table was found in the output")
        elif job.task == "train":
            m = parse_val_table(text)
            res = job.spec.get("results") or {}
            hist = parse_results_csv(bdir / res["csv"]) if res.get("csv") else parse_results_txt_v7(bdir / res.get("txt", "results.txt"))
            if m is None and hist:
                m = hist
            elif m is not None and hist:
                m["best_epoch"], m["epochs_run"] = hist.get("best_epoch"), hist.get("epochs_run")
            if m:
                out["metrics"] = write_metrics(job.run, m)
            link_weights(job.run, bdir / "weights")
        elif job.task == "predict":
            lab = bdir / "labels"
            if lab.is_dir() and job.source and Path(job.source).is_dir():
                out["n"] = yolo_txt_to_preds(lab, job.source, job.run.path / "preds.jsonl")
                out["preds"] = str(job.run.path / "preds.jsonl")
        elif job.task == "export" and weights:
            w = Path(weights)
            files = [str(f) for f in w.parent.glob(w.stem + ".*") if f.suffix in (".onnx", ".engine", ".torchscript", ".tflite")]
            out["file"] = ", ".join(files) or None
        out["save_dir"] = str(bdir)
        return out
