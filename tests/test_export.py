"""Converting to ONNX / TensorRT and the speed test: planning, file naming, running exported files."""
import json

import pytest

from allyolo import exporting as EXP
from allyolo.catalog import Catalog
from allyolo.config import Config


@pytest.fixture()
def env(tmp_path):
    (tmp_path / "allyolo.yaml").write_text("")
    cfg = Config(root=tmp_path)
    return cfg, Catalog(cfg), tmp_path


def make_export(cfg, spec, fmt="onnx", half=False, imgsz=640):
    p = EXP.dest_path(cfg, spec, fmt, half, imgsz)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    EXP.sidecar_path(p).write_text(json.dumps({"model": spec["name"], "family": spec["family"], "format": fmt, "half": half, "imgsz": imgsz, "source": spec["weights"]}))
    return p


def test_which_families_can_be_converted(env):
    cfg, cat, _ = env
    ok = {f: EXP.exportable(v) for f, v in cat.families.items()}
    assert ok["yolov8"] and ok["yolov5"] and ok["yolov9"] and ok["gelan"] and ok["yolov3u"]
    assert not ok["yolov4"] and not ok["yolov7"] and not ok["yolov6"]
    assert "Darknet" in EXP.why_not(cat.families["yolov4"])
    assert EXP.why_not(cat.families["yolov8"]) is None


def test_file_names_say_model_size_and_precision(env):
    cfg, cat, root = env
    spec = cat.get("yolov8n")
    assert EXP.dest_path(cfg, spec, "engine", True, 640) == root / "weights" / "exports" / "yolov8n-640-fp16.engine"
    assert EXP.dest_path(cfg, spec, "onnx", False, 416, "my run").name == "yolov8n-my-run-416-fp32.onnx"


def test_export_plan_checks_the_request(env):
    cfg, cat, _ = env
    with pytest.raises(EXP.ExportError, match="TensorRT needs an NVIDIA GPU"):
        EXP.export_jobs(cfg, cat, {"model": "yolov8n", "formats": ["engine"], "device": "cpu"})
    with pytest.raises(EXP.ExportError, match="multiple of 32"):
        EXP.export_jobs(cfg, cat, {"model": "yolov8n", "formats": ["onnx"], "imgsz": 650, "device": "0"})
    with pytest.raises(EXP.ExportError, match="Darknet"):
        EXP.export_jobs(cfg, cat, {"model": "yolov4", "formats": ["onnx"], "device": "0"})
    with pytest.raises(EXP.ExportError, match="not downloaded"):
        EXP.export_jobs(cfg, cat, {"model": "yolov5s", "formats": ["onnx"], "device": "0"})
    ex = EXP.export_jobs(cfg, cat, {"model": "yolov8n", "formats": ["onnx", "engine"], "half": True, "imgsz": 640, "device": "0"})
    assert ex["job"]["half"] is True and set(ex["dests"]) == {"onnx", "engine"}
    cpu = EXP.export_jobs(cfg, cat, {"model": "yolov8n", "formats": ["onnx"], "half": True, "device": "cpu"})
    assert cpu["job"]["half"] is False                         # FP16 makes no sense on the CPU


def _fake_probe(monkeypatch, **d):
    import subprocess as sp

    class R:
        stdout = "@@" + json.dumps(d)
    monkeypatch.setattr(sp, "run", lambda *a, **k: R())


def test_tools_match_pytorch_and_never_touch_it(env, monkeypatch):
    cfg, cat, root = env
    e = {"python": "/x/py", "pythonpath": []}
    base = {"onnx": True, "onnxslim": True, "onnxruntime": True, "tensorrt": True, "_ort_cuda": "12.2", "_ort_ver": "1.20.1", "_cuda": "12.1",
            "_pins": {"torch": "2.5.1+cu121", "torchvision": "0.20.1+cu121", "triton": "3.1.0"}}
    # the CUDA 13 TensorRT 11 that broke a real environment: it is removed and the build for CUDA 12 is chosen
    _fake_probe(monkeypatch, **base, _trt={"tensorrt": "11.5.0.63", "tensorrt_cu13": "11.5.0.63", "tensorrt_cu13_libs": "11.5.0.63"})
    p = EXP.tools_plan(cfg, e, ["onnx", "engine"], "ultralytics", "0")
    assert p["pip"] == ["tensorrt-cu12>=10.3,<11"]
    assert set(p["uninstall"]) == {"tensorrt", "tensorrt_cu13", "tensorrt_cu13_libs"}
    assert "torch==2.5.1+cu121" in open(p["constraints"]).read()
    cmd = EXP.tools_commands(e, p)[-1][0]
    assert cmd[:4] == ["/x/py", "-m", "pip", "install"] and "-c" in cmd
    assert EXP.pip_env(p) == {"PIP_CONSTRAINT": p["constraints"]}
    # already right: nothing to do
    _fake_probe(monkeypatch, **base, _trt={"tensorrt-cu12": "10.13.3.9", "tensorrt_cu12_libs": "10.13.3.9"})
    assert EXP.tools_plan(cfg, e, ["engine"], "ultralytics", "0")["pip"] == []
    # ONNX only never asks for TensorRT; the CPU gets the CPU runtime
    _fake_probe(monkeypatch, **dict(base, onnxruntime=False, _ort_cuda=None, _ort_ver=None, _trt={}))
    assert EXP.tools_plan(cfg, e, ["onnx"], "ultralytics", "cpu")["pip"] == ["onnxruntime"]
    # ONNX Runtime 1.32 is built for CUDA 13: next to PyTorch with CUDA 12 it silently runs on the CPU, so it is replaced
    _fake_probe(monkeypatch, **dict(base, _ort_cuda="13.0", _ort_ver="1.32.0", _trt={}))
    q = EXP.tools_plan(cfg, e, ["onnx"], "ultralytics", "0")
    assert q["pip"] == ["onnxruntime-gpu>=1.19,<1.21"] and "onnxruntime-gpu" in q["uninstall"]
    # CUDA 12.8 builds (1.21 to 1.26) need newer libraries than PyTorch 2.5 brings
    _fake_probe(monkeypatch, **dict(base, _ort_cuda="12.8", _ort_ver="1.24.0", _trt={}))
    assert EXP.tools_plan(cfg, e, ["onnx"], "ultralytics", "0")["pip"] == ["onnxruntime-gpu>=1.19,<1.21"]
    # a good match is left alone
    _fake_probe(monkeypatch, **dict(base, _trt={}))
    assert EXP.tools_plan(cfg, e, ["onnx"], "ultralytics", "0")["pip"] == []
    # PyTorch with CUDA 13 goes with ONNX Runtime 1.27 or newer
    _fake_probe(monkeypatch, **dict(base, _cuda="13.0", _ort_cuda="13.0", _ort_ver="1.32.0", _trt={}))
    assert EXP.tools_plan(cfg, e, ["onnx"], "ultralytics", "0")["pip"] == []
    _fake_probe(monkeypatch, **dict(base, _cuda=None, _trt={}))
    with pytest.raises(EXP.ExportError, match="no CUDA"):
        EXP.tools_plan(cfg, e, ["engine"], "ultralytics", "0")


def test_known_failures_get_a_plain_explanation():
    assert "newer CUDA than your NVIDIA driver" in EXP.explain("cudaError 35: CUDA driver version is insufficient for CUDA runtime version")
    assert "out of memory" in EXP.explain("CUDA out of memory").lower()
    assert EXP.explain("something else") is None


def test_exported_files_are_listed_and_labelled(env):
    cfg, cat, _ = env
    p = make_export(cfg, cat.get("yolov8n"), "engine", True, 640)
    (EXP.exports_dir(cfg) / "stray.onnx").write_bytes(b"x")
    files = {f["path"]: f for f in EXP.list_exports(cfg)}
    assert files[str(p)]["label"] == "yolov8n · TensorRT FP16 · 640"
    assert files[str(p)]["imgsz"] == 640 and files[str(p)]["kind"] == "exported"
    assert EXP.sidecar(EXP.exports_dir(cfg) / "stray.onnx") is None


def test_speed_test_plan(env, tmp_path):
    cfg, cat, root = env
    spec = cat.get("yolov8n")
    onnx = make_export(cfg, spec, "onnx", False, 416)
    video = root / "v.mp4"
    video.write_bytes(b"x")
    b = EXP.bench_job(cfg, cat, {"model": "yolov8n", "source": str(video), "variants": ["pt", str(onnx)], "imgsz": 640, "device": "cpu"})
    labels = [v["label"] for v in b["job"]["variants"]]
    assert labels == ["PyTorch · 640", "ONNX FP32 · 416"]
    assert b["job"]["variants"][1]["imgsz"] == 416              # an exported file keeps its own size
    with pytest.raises(EXP.ExportError, match="Choose a video"):
        EXP.bench_job(cfg, cat, {"model": "yolov8n", "variants": ["pt"]})
    stray = root / "other.onnx"
    stray.write_bytes(b"x")
    with pytest.raises(EXP.ExportError, match="not a file converted by AllYolo"):
        EXP.bench_job(cfg, cat, {"model": "yolov8n", "source": str(video), "variants": [str(stray)]})


def test_weights_list_and_resolve_exported_files(env):
    from allyolo.cli import resolve_model
    from allyolo.web import system
    cfg, cat, _ = env
    p = make_export(cfg, cat.get("yolov8n"), "onnx", False, 416)
    assert [w["label"] for w in system.weights(cfg) if w["kind"] == "exported"] == ["yolov8n · ONNX FP32 · 416"]
    spec, w, label, _run = resolve_model(cfg, cat, str(p))
    assert spec["name"] == "yolov8n" and w == str(p) and "ONNX" in label
    other = EXP.exports_dir(cfg) / "loose.onnx"
    other.write_bytes(b"x")
    with pytest.raises(SystemExit):
        resolve_model(cfg, cat, str(other))


def test_models_say_which_can_be_converted(env):
    from allyolo.web import system
    cfg, cat, _ = env
    fams = {f["family"]: f for f in system.models(cfg, cat)}
    assert fams["yolov8"]["exportable"] and not fams["yolov4"]["exportable"]
    assert "Darknet" in fams["yolov4"]["export_note"]


def test_bench_agreement_matching():
    import importlib.util
    from allyolo.exporting import BENCH_RUNNER
    spec = importlib.util.spec_from_file_location("bench_runner", BENCH_RUNNER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ref = [(0, .9, 0, 0, 10, 10), (1, .8, 20, 20, 40, 40)]
    assert m.match(ref, [(0, .8, 1, 1, 10, 10), (1, .7, 100, 100, 120, 120)]) == 1      # the second box is somewhere else
    assert m.match(ref, [(2, .8, 0, 0, 10, 10)]) == 0                                     # same place, other class
    assert m.pct([1, 2, 3, 4, 100], 95) == 100


def test_onnx_conversion_and_speed_test_run(tmp_path):
    """The whole path with a real model. Needs ultralytics + onnx + onnxruntime and a weights file; skipped otherwise."""
    pytest.importorskip("ultralytics")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import shutil
    from pathlib import Path
    pt = next((p for p in (Path("/tmp/exp1/weights/ultralytics/yolov8n.pt"),) if p.is_file()), None)
    video = Path("/tmp/exp1/test.mp4")
    if pt is None or not video.is_file():
        pytest.skip("no yolov8n.pt / test video here")
    (tmp_path / "allyolo.yaml").write_text("")
    (tmp_path / "weights" / "ultralytics").mkdir(parents=True)
    shutil.copy(pt, tmp_path / "weights" / "ultralytics" / "yolov8n.pt")
    cfg = Config(root=tmp_path)
    cat = Catalog(cfg)
    EXP.ensure_tools = lambda *a, **k: None
    files = EXP.run_export(cfg, cat, {"model": "yolov8n", "formats": ["onnx"], "imgsz": 320, "device": "cpu"})
    assert files and files[0]["path"].endswith("yolov8n-320-fp32.onnx")
    res = EXP.run_bench(cfg, cat, {"model": "yolov8n", "source": str(video), "variants": ["pt", files[0]["path"]], "frames": 12, "warmup": 2, "imgsz": 320, "device": "cpu"})
    rows = res["rows"]
    assert len(rows) == 2 and all(r["fps"] > 0 for r in rows) and rows[1]["f1"] > 0.5
