"""Python environments per backend: `allyolo doctor` (check) and `allyolo setup` (create)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from allyolo import console as C
from allyolo.backends.base import run_process, show_command
from allyolo.config import venv_bin
from allyolo.runs import git_commit

PROBE = r"""
import json, sys
sys.path[:0] = %s
d = {"python": sys.version.split()[0]}
try:
    import torch
    d["torch"] = torch.__version__
    d["cuda"] = torch.cuda.is_available()
    d["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    d["torch_cuda"] = torch.version.cuda
except BaseException as e:
    import traceback
    d["torch"] = None
    d["torch_error"] = " | ".join(traceback.format_exc().strip().splitlines()[-2:])[:400]
try:
    import ultralytics, os
    d["ultralytics"] = ultralytics.__version__
    d["ultralytics_path"] = os.path.dirname(ultralytics.__file__)
except Exception:
    pass
print("@@" + json.dumps(d))
"""


# PyTorch's CUDA builds, oldest first: (CUDA major, minor, index name)
TORCH_CUDA_BUILDS = [(11, 8, "cu118"), (12, 1, "cu121"), (12, 4, "cu124"), (12, 6, "cu126"), (12, 8, "cu128"), (12, 9, "cu129"), (13, 0, "cu130")]
_driver = {}


def driver_cuda():
    """The newest CUDA version the NVIDIA driver can run (the 'CUDA Version' nvidia-smi prints), or None without one."""
    if "v" in _driver:
        return _driver["v"]
    v = None
    if shutil.which("nvidia-smi"):
        try:
            import re
            out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15).stdout
            m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
            v = (int(m.group(1)), int(m.group(2))) if m else None
        except Exception:  # noqa
            v = None
    _driver["v"] = v
    return v


def torch_index_for_driver(v=None):
    """The PyTorch download index whose CUDA build this computer's NVIDIA driver can run (the newest such), or None."""
    v = v or driver_cuda()
    if not v:
        return None
    ok = [tag for a, b, tag in TORCH_CUDA_BUILDS if (a, b) <= tuple(v)]
    return f"https://download.pytorch.org/whl/{ok[-1]}" if ok else None


def cuda_mismatch(p):
    """A probe whose PyTorch was built for a newer CUDA than the driver runs -> (built for, driver) as text, else None."""
    v = driver_cuda()
    tc = (p or {}).get("torch_cuda")
    if not v or not tc or (p or {}).get("cuda"):
        return None
    try:
        t = tuple(int(x) for x in str(tc).split(".")[:2])
    except ValueError:
        return None
    return (str(tc), f"{v[0]}.{v[1]}") if t > tuple(v) else None


def torch_repair_steps(py, index):
    """Swap the PyTorch of an environment for the build at `index`, keeping every other package."""
    drop = ("import importlib.metadata as m, subprocess, sys\n"
            "n = sorted({d.metadata['Name'] for d in m.distributions() if d.metadata['Name'] and (d.metadata['Name'].lower() in "
            "('torch', 'torchvision', 'triton') or d.metadata['Name'].lower().startswith(('nvidia-', 'cuda-'))) and d.metadata['Name'].lower() != 'nvidia-ml-py'})\n"
            "print('removing', ' '.join(n)); subprocess.check_call([sys.executable, '-m', 'pip', 'uninstall', '-y', *n]) if n else None")
    return [([str(py), "-c", drop], None), ([str(py), "-m", "pip", "install", "torch", "torchvision", "--index-url", index], None)]


def lib_env(python, base=None):
    """A copy of the environment variables for running `python`, with the CUDA libraries that PyTorch installed in its own
    environment placed first.  A system CUDA folder in LD_LIBRARY_PATH would otherwise be found before them and fail with
    errors such as 'undefined symbol: __nvJitLinkComplete_12_4'.  Other, unrelated variables are left untouched."""
    import os
    env = dict(os.environ if base is None else base)
    try:
        root = Path(python).parent.parent
        own = [str(p) for p in sorted(root.glob("lib/python*/site-packages/nvidia/*/lib"))]
        own += [str(p) for p in sorted(root.glob("lib/python*/site-packages/torch/lib"))]
    except Exception:  # noqa
        own = []
    if not own:
        return env
    keep = [d for d in (env.get("LD_LIBRARY_PATH") or "").split(os.pathsep)
            if d and not any(k in d.lower() for k in ("cuda", "nvidia", "cudnn", "nvjitlink"))]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(own + keep)
    return env


def probe(env):
    py = env["python"]
    if not Path(py).exists() and not shutil.which(py):
        return {"error": "interpreter not found"}
    try:
        r = subprocess.run([py, "-I", "-c", PROBE % json.dumps(env.get("pythonpath") or [])], capture_output=True, text=True, timeout=120, cwd="/", env=lib_env(py))
        line = [l for l in r.stdout.splitlines() if l.startswith("@@")]
        return json.loads(line[-1][2:]) if line else {"error": (r.stderr or "no output").strip().splitlines()[-1][:120]}
    except Exception as e:  # noqa
        return {"error": str(e)[:120]}


def env_usage(catalog):
    use = {}
    for fam, f in catalog.families.items():
        if f.get("status") == "planned":
            continue
        use.setdefault(f["env"], []).append(fam)
    return use


def doctor(cfg, catalog):
    C.kv([("project", C.esc(cfg.root)), ("config", C.esc(cfg.file) + ("" if cfg.file.exists() else "  [yellow](missing, using defaults)[/]")),
          ("runs", C.esc(cfg.runs_dir)), ("weights cache", C.esc(cfg.weights_dir)), ("repos", C.esc(cfg.repos_dir))], "AllYolo")
    rows, problems = [], 0
    for env_name, fams in env_usage(catalog).items():
        env = cfg.env(env_name)
        p = probe(env)
        repo_fams = [catalog.families[f] for f in fams if catalog.families[f].get("backend") == "repo"]
        repo_txt = ""
        if repo_fams:
            rd = cfg.repos_dir / repo_fams[0]["repo"]["dir"]
            user = (cfg.data.get("envs") or {}).get(env_name)
            if isinstance(user, dict) and user.get("repo"):
                rd = Path(user["repo"]).expanduser()
            repo_txt = f"[green]{git_commit(rd) or 'ok'}[/]" if rd.is_dir() else "[red]not cloned[/]"
        if p.get("error"):
            status = f"[red]{C.esc(p['error'])}[/]"
            problems += 1
        elif p.get("torch") is None:
            status = "[red]torch missing[/]"
            problems += 1
        elif "ultralytics" in [catalog.families[f]["backend"] for f in fams] and not p.get("ultralytics"):
            status = "[red]ultralytics missing[/]"
            problems += 1
        elif repo_fams and "not cloned" in repo_txt:
            status = "[yellow]repo missing[/]"
            problems += 1
        else:
            status = "[green]ready[/]"
        gpu = (p.get("gpu") or ("CUDA" if p.get("cuda") else "[yellow]CPU only[/]")) if not p.get("error") else ""
        uses_ul = any(catalog.families[f].get("backend") == "ultralytics" for f in fams)
        rows.append([env_name, ", ".join(fams), C.esc(env["python"]) + f"\n[dim]{C.esc(env['source'])}[/]",
                     p.get("torch") or "-", gpu, (p.get("ultralytics") or "-") if uses_ul else "[dim]n/a[/]", repo_txt or "-", status])
    C.table(["env", "families", "python", "torch", "GPU", "ultralytics", "repo", "status"], rows, title="Environments")
    if problems:
        C.info("Fix a missing environment with [bold]allyolo setup <env>[/], or point it to an existing venv in allyolo.yaml (envs:).")
    return problems


# An overlay with dependencies of its own (Hugging Face transformers): pip works out, against the base environment, what
# is missing there, and only that is installed next to it. PyTorch is never copied in: it stays the base environment's.
OVERLAY_RESOLVE = (
    "import json, os, re, shutil, subprocess, sys\n"
    "py, target = sys.argv[1:3]; args = sys.argv[3:]\n"
    "pk = [a for a in args if not a.startswith('--')]; opt = dict(a[2:].split('=', 1) for a in args if a.startswith('--'))\n"
    "tv = subprocess.run([py, '-c', 'import torch; print(torch.__version__)'], capture_output=True, text=True).stdout.strip()\n"
    "t = tuple(int(x) for x in re.findall(r'\\d+', tv)[:2]) if tv else None\n"
    "print('PyTorch in the base environment: ' + (tv or 'not found'), flush=True)\n"
    "old = opt.get('old-torch'); below = tuple(int(x) for x in opt.get('below', '0.0').split('.'))\n"
    "if old and t and t < below:\n"
    "    name = re.split(r'[<>=!~ ]', old)[0]\n"
    "    pk = [old if re.split(r'[<>=!~ ]', p)[0] == name else p for p in pk]\n"
    "    print(f'PyTorch {tv} is older than ' + opt['below'] + ': using ' + old, flush=True)\n"
    "shutil.rmtree(target, ignore_errors=True); os.makedirs(target); plan = target + '.plan.json'\n"
    "subprocess.run([py, '-m', 'pip', 'install', '--dry-run', '--quiet', '--report', plan] + pk, check=True)\n"
    "todo = [i['metadata']['name'] + '==' + i['metadata']['version'] for i in json.load(open(plan))['install']]\n"
    "big = [t for t in todo if t.lower().startswith(('torch', 'nvidia-', 'triton', 'cuda-'))]\n"
    "if big: print('Left to the base environment (it would need a newer PyTorch): ' + ', '.join(big), flush=True)\n"
    "todo = [t for t in todo if t not in big]\n"
    "if todo:\n"
    "    print('Installing next to the environment: ' + ', '.join(todo), flush=True)\n"
    "    subprocess.run([py, '-m', 'pip', 'install', '--upgrade', '--no-deps', '--target', target] + todo, check=True)\n"
    "else:\n"
    "    print('The environment has all of them already.', flush=True)\n"
    "if opt.get('stamp'): open(os.path.join(target, opt['stamp']), 'w').write(json.dumps({'torch': tv, 'packages': todo}))\n")


def overlay_step(env):
    """The one step an overlay environment needs: its package, installed next to the base environment."""
    if env.get("overlay_resolve"):
        pk = env.get("overlay_packages") or [env.get("overlay_spec") or env["overlay_package"]]
        return {"key": "overlay", "title": env.get("overlay_title") or f"Add {env['overlay_package']}",
                "detail": f"Only the packages the {env['source'].split(' ')[0]} environment lacks, in {env['overlay']}. That environment is not changed.",
                "cmds": [([env["python"], "-c", OVERLAY_RESOLVE, env["python"], env["overlay"], *pk,
                           *[f"--{k}={v}" for k, v in (env.get("overlay_options") or {}).items()]], None)]}
    return {"key": "overlay", "title": env.get("overlay_title") or f"Add the current {env['overlay_package'].capitalize()}",
            "detail": f"A few MB in {env['overlay']}, used only by these models. The {env['source'].split(' ')[0]} environment is not changed.",
            "cmds": [([env["python"], "-m", "pip", "install", "--upgrade", "--no-deps", "--target", env["overlay"], env.get("overlay_spec") or env["overlay_package"]], None)]}


def build_steps(cfg, catalog, env_name, python=None, torch_index=None, ultralytics_spec="ultralytics", family=None):
    """What it takes to make an environment work, as data: [{key, title, cmds: [(argv, cwd)]}].
    Steps for things that already exist (cloned repository, venv) are left out. Shared by the CLI and the web app.
    `family`: the family being installed; its own code is fetched (YOLOv7 segmentation lives on another branch)."""
    use = env_usage(catalog)
    if env_name not in use:
        raise SystemExit(f"unknown env '{env_name}'. Known: {', '.join(use)}")
    env = cfg.env(env_name)
    if env.get("overlay"):
        return [overlay_step(env)]
    if env.get("alias"):                         # the same environment under another name: set that one up
        return build_steps(cfg, catalog, env["alias"], python, torch_index, ultralytics_spec)
    fams = [catalog.families[f] for f in use[env_name]]
    repo_f = next((f for f in fams if f.get("backend") == "repo"), None)
    if family and catalog.families.get(family, {}).get("backend") == "repo":
        repo_f = catalog.families[family]
    venv = cfg.envs_dir / env_name
    py = venv_bin(venv)
    steps = []
    if repo_f:
        rd = cfg.repos_dir / repo_f["repo"]["dir"]
        if not rd.is_dir():
            cmds = [(["git", "clone", "--progress", repo_f["repo"]["url"], str(rd)], None)]
            if repo_f["repo"].get("ref") not in (None, "main", "master"):
                cmds.append((["git", "-C", str(rd), "checkout", repo_f["repo"]["ref"]], None))
            steps.append({"key": "repo", "title": "Download the " + repo_f["title"] + " code", "cmds": cmds})
    need_py = next((str(f["python_max"]) for f in fams if f.get("python_max") and f.get("env_pip")), None)
    if need_py and (python is not None or sys.version_info[:2] <= tuple(int(x) for x in need_py.split("."))):
        need_py = None                           # an interpreter old enough is given (the web installer finds or downloads one)
    if not py.exists():
        if need_py:                              # a Python version of its own (YOLO-NAS: 3.10), fetched by uv
            uv = shutil.which("uv")
            cmds = []
            if not uv:
                tools = cfg.envs_dir / "_tools"
                uv = str(venv_bin(tools, "uv"))
                if not Path(uv).exists():
                    cmds += [([python or sys.executable, "-m", "venv", str(tools)], None), ([str(venv_bin(tools)), "-m", "pip", "install", "uv"], None)]
            cmds.append(([uv, "venv", "--seed", "--python", need_py, str(venv)], None))
            steps.append({"key": "venv", "title": f"Create the environment (Python {need_py})", "cmds": cmds})
        else:
            steps.append({"key": "venv", "title": "Create the environment", "cmds": [([python or sys.executable, "-m", "venv", str(venv)], None)]})
    steps.append({"key": "pip", "title": "Update pip", "cmds": [([str(py), "-m", "pip", "install", "-U", "pip", "wheel"], None)]})
    if not torch_index and (any(f.get("env_pip") for f in fams) or os.name == "nt"):
        # a build the NVIDIA driver can run (the newest PyTorch may need a newer driver). On Windows always: there the
        # PyTorch of PyPI has no CUDA at all
        torch_index = torch_index_for_driver()
    if torch_index:
        pins = sorted({x for f in fams for x in (f.get("pip_extra") or []) if x.startswith("torch")}) or ["torch", "torchvision"]
        steps.append({"key": "torch", "title": "Install PyTorch (CUDA build)", "cmds": [([str(py), "-m", "pip", "install", *pins, "--index-url", torch_index], None)]})
    if repo_f:
        extra = sorted({x for f in fams for x in (f.get("pip_extra") or [])})   # pins resolved together with the requirements
        req_dir = cfg.repos_dir / repo_f["repo"]["dir"] / (repo_f["repo"].get("sub") or "")
        steps.append({"key": "deps", "title": "Install PyTorch and the requirements",
                      "cmds": [([str(py), "-m", "pip", "install", "-r", str(req_dir / "requirements.txt"), *extra], None)]})
    elif any(f.get("env_pip") for f in fams):
        pkgs = list(dict.fromkeys(x for f in fams for x in (f.get("env_pip") or [])))
        steps.append({"key": "deps", "title": "Install " + ", ".join(x.split("=")[0].split("<")[0] for x in pkgs),
                      "cmds": [([str(py), "-m", "pip", "install", *pkgs], None)]})
    else:
        steps.append({"key": "deps", "title": "Install ultralytics", "cmds": [([str(py), "-m", "pip", "install", ultralytics_spec], None)]})
    return steps


def setup(cfg, catalog, env_name, python=None, yes=False, torch_index=None, ultralytics_spec="ultralytics"):
    use = env_usage(catalog)
    fams = [catalog.families[f] for f in use.get(env_name, [])]
    py = venv_bin(cfg.envs_dir / env_name)
    steps = [(st["title"], cmd, cwd) for st in build_steps(cfg, catalog, env_name, python, torch_index, ultralytics_spec) for cmd, cwd in st["cmds"]]
    C.rule(f"setup {env_name}  ({', '.join(f['title'] for f in fams)})")
    for i, (title, cmd, cwd) in enumerate(steps, 1):
        C.info(f"[bold]{i}. {title}[/]")
        show_command(cmd, cwd)
    if not yes:
        C.info("\nThis was a plan only. Run again with [bold]--yes[/] to execute it.")
        return 0
    for title, cmd, cwd in steps:
        C.rule(title)
        rc, _ = run_process(cmd, cwd=cwd)
        if rc != 0:
            C.err(f"step '{title}' failed (exit {rc})")
            return rc
    C.ok(f"environment '{env_name}' ready: {py}")
    return 0
