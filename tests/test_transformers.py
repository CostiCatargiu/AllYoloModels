"""Detection transformers from Hugging Face (DETR, YOLOS, RT-DETRv2, D-FINE): catalog, the overlay environment, the
class ids, the Models page entries, model folders, and the engine on tiny random models built here (nothing downloaded)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RUNNERS = Path(__file__).resolve().parents[1] / "allyolo" / "runners"
sys.path.insert(0, str(RUNNERS))
import engines as EN  # noqa: E402

from allyolo.catalog import Catalog  # noqa: E402
from allyolo.config import Config  # noqa: E402

COCO91_IDS = [i for i in range(1, 91) if i not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)]


def coco91():
    lab = {k: "N/A" for k in range(0, 91)}
    for i, k in enumerate(COCO91_IDS):
        lab[k] = EN.COCO80[i]
    return lab


def test_catalog():
    cat = Catalog(None)
    hf = [cat.get(n) for n in cat.names() if cat.get(n).get("backend") == "transformers"]
    assert {s["family"] for s in hf} == {"detr", "deformable-detr", "conditional-detr", "yolos", "rtdetr-v2", "d-fine"}
    for s in hf:
        assert s["env"] == "transformers" and s["train"] is False and "/" in s["hf"], s["name"]
        assert s["group"] == "Detection transformers"
    assert cat.get("dfine-x")["hf"] == "ustc-community/dfine-xlarge-coco"
    assert cat.get("detr-r50")["hf"] == "facebook/detr-resnet-50"
    assert cat.get("rtdetr-l")["backend"] == "ultralytics"           # the Ultralytics RT-DETR stays as it was


def test_overlay_environment(tmp_path, monkeypatch):
    from allyolo import envs as ENVS
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    (tmp_path / "allyolo.yaml").write_text("envs:\n  ultralytics: {python: /opt/x/bin/python}\n")
    cfg = Config(tmp_path)
    e = cfg.env("transformers")
    assert e["python"] == "/opt/x/bin/python" and e["overlay_resolve"] and e["pythonpath"][0].endswith("transformers")
    assert e["overlay_ok"] is False
    steps = ENVS.build_steps(cfg, Catalog(cfg), "transformers")
    assert [s["key"] for s in steps] == ["overlay"]
    argv = steps[0]["cmds"][0][0]
    assert argv[:2] == ["/opt/x/bin/python", "-c"] and argv[3:5] == ["/opt/x/bin/python", e["overlay"]]
    assert "transformers>=4.52" in argv and "timm" in argv and "--below=2.6" in argv and "--old-torch=transformers>=4.52,<4.58" in argv
    (tmp_path / "libs" / "transformers" / "transformers").mkdir(parents=True)
    (tmp_path / "libs" / "transformers" / "transformers" / "__init__.py").write_text("")
    assert cfg.env("transformers")["overlay_ok"] is False                 # installed before the stamp: offered again
    (tmp_path / "libs" / "transformers" / ".allyolo-overlay.json").write_text("{}")
    assert cfg.env("transformers")["overlay_ok"] is True
    assert "--dry-run" in argv[2] and "--no-deps" in argv[2] and "'torch'" in argv[2]
    compile(argv[2], "overlay", "exec")
    # the other overlays keep their one-line install
    assert ENVS.overlay_step(cfg.env("fast-rcnn"))["cmds"][0][0][-1].startswith("opencv-contrib")


def test_overlay_install_leaves_pytorch_alone(tmp_path):
    """The resolve script against a fake pip: what pip plans is installed with --no-deps, PyTorch and CUDA wheels never."""
    from allyolo import envs as ENVS
    log = tmp_path / "calls.jsonl"
    fake = tmp_path / "pip_fake.py"
    fake.write_text("import json, sys\n"
                    f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
                    "a = sys.argv[1:]\n"
                    "if '--report' in a:\n"
                    "    rows = [{'metadata': {'name': n, 'version': v}} for n, v in "
                    "[('transformers', '5.0'), ('safetensors', '0.6'), ('torch', '2.9'), ('nvidia-cudnn-cu12', '9')]]\n"
                    "    json.dump({'install': rows}, open(a[a.index('--report') + 1], 'w'))\n")
    target = tmp_path / "libs" / "transformers"
    target.mkdir(parents=True)
    (target / "stale.py").write_text("")                                  # an earlier install is replaced, not added to
    opts = ["--below=2.6", "--old-torch=transformers>=4.52,<4.58", "--stamp=.ok.json"]
    for torch_v, spec in (("2.9.1+cu128", "transformers>=4.52"), ("2.5.1+cu121", "transformers>=4.52,<4.58")):
        log.write_text("")
        shim = tmp_path / "py"                # "py -c ..." answers the PyTorch version, "py -m pip ..." goes to the fake
        shim.write_text(f"#!/bin/sh\nif [ \"$1\" = -c ]; then echo {torch_v}; exit 0; fi\nshift 2\nexec {sys.executable} {fake} \"$@\"\n")
        shim.chmod(0o755)
        r = subprocess.run([sys.executable, "-c", ENVS.OVERLAY_RESOLVE, str(shim), str(target), "transformers>=4.52", "timm", *opts],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        assert "--dry-run" in calls[0] and calls[0][-2:] == [spec, "timm"]
        assert calls[1][-2:] == ["transformers==5.0", "safetensors==0.6"] and "--no-deps" in calls[1] and str(target) in calls[1]
        assert "Left to the base environment" in r.stdout and not (target / "stale.py").exists()
        assert json.loads((target / ".ok.json").read_text())["torch"] == torch_v


def test_class_ids_follow_the_yolo_coco_models():
    names, lab = EN.hf_classes(coco91())                 # DETR, YOLOS: the 91 ids of the COCO paper
    assert names == dict(enumerate(EN.COCO80)) and lab[1] == 0 and lab[33] == 28 and lab[90] == 79 and 12 not in lab
    d80 = {i: ("sofa" if n == "couch" else n) for i, n in enumerate(EN.COCO80)}
    names, lab = EN.hf_classes({str(k): v for k, v in d80.items()})      # RT-DETR, D-FINE: the 80 used ids, 'sofa'
    assert names[57] == "couch" and lab == {i: i for i in range(80)}
    names, lab = EN.hf_classes({0: "suitcase", 1: "backpack"})           # a fine-tuned model keeps its own classes
    assert names == {0: "suitcase", 1: "backpack"} and lab == {0: 0, 1: 1}


def test_models_page_and_download_step(tmp_path, monkeypatch):
    from allyolo.backends import hf as HF
    from allyolo.web import installer as I
    monkeypatch.setenv("ALLYOLO_HOME", str(tmp_path))
    cfg = Config(tmp_path)
    cat = Catalog(cfg)
    snap = HF.cache_dir(cfg, "hustvl/yolos-tiny") / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"x")
    w = {x["model"]: x for x in I.weight_entries(cfg, cat, "yolos")}
    assert w["yolos-tiny"]["exists"] and not w["yolos-small"]["exists"] and w["yolos-tiny"]["file"] == "hustvl/yolos-tiny"
    env = {"python": "/p/bin/python", "pythonpath": ["/libs/transformers"]}
    argv, cwd = HF.download_cmd(env, cfg, ["hustvl/yolos-small"])
    assert argv[0] == "/p/bin/python" and argv[3] == str(HF.hf_home(cfg)) and json.loads(argv[4]) == ["/libs/transformers"]
    assert argv[-1] == "hustvl/yolos-small" and "snapshot_download" in argv[2]
    compile(argv[2], "download", "exec")


def test_model_folder_and_inference_only(tmp_path):
    from allyolo.cli import resolve_model
    from allyolo.backends import get_backend
    cfg = Config(tmp_path)
    cat = Catalog(cfg)
    d = tmp_path / "my-detr"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "d_fine"}))
    (d / "model.safetensors").write_bytes(b"x")
    spec, w, label, run = resolve_model(cfg, cat, str(d))
    assert spec["family"] == "d-fine" and w == str(d.resolve()) and "my-detr" in label
    spec, *_ = resolve_model(cfg, cat, str(d), "detr-r101")             # the model chosen in the menu wins
    assert spec["name"] == "detr-r101"
    with pytest.raises(SystemExit, match="does not train or validate"):
        get_backend(cat.get("dfine-s"), cfg)


transformers = pytest.importorskip("transformers")
torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Two random detectors as save_pretrained() folders: a DETR (91 COCO ids, short-side resize) and an RT-DETRv2
    (80 ids, square resize)."""
    from transformers import (DetrConfig, DetrForObjectDetection, DetrImageProcessor, ResNetConfig, RTDetrImageProcessor,
                              RTDetrV2Config, RTDetrV2ForObjectDetection)
    root = tmp_path_factory.mktemp("hf")
    torch.manual_seed(0)
    lab = coco91()
    c = DetrConfig(use_timm_backbone=False, use_pretrained_backbone=False, d_model=32, encoder_layers=1, decoder_layers=1,
                   encoder_ffn_dim=32, decoder_ffn_dim=32, encoder_attention_heads=2, decoder_attention_heads=2, num_queries=20,
                   backbone_config=ResNetConfig(depths=[1, 1, 1, 1], hidden_sizes=[16, 16, 32, 32], embedding_size=8, out_features=["stage4"]),
                   id2label=lab, label2id={v: k for k, v in lab.items()})
    DetrForObjectDetection(c).save_pretrained(root / "detr")
    DetrImageProcessor().save_pretrained(root / "detr")
    d80 = {i: ("sofa" if n == "couch" else n) for i, n in enumerate(EN.COCO80)}
    r = RTDetrV2Config(id2label=d80, label2id={v: k for k, v in d80.items()}, encoder_hidden_dim=32, d_model=32, decoder_layers=2,
                       encoder_ffn_dim=32, decoder_ffn_dim=32, num_queries=30, hidden_expansion=0.5,
                       decoder_in_channels=[32, 32, 32])
    RTDetrV2ForObjectDetection(r).save_pretrained(root / "rtv2")
    RTDetrImageProcessor(size={"height": 640, "width": 640}).save_pretrained(root / "rtv2")
    return root


def test_bin_weights_with_an_old_pytorch(tiny, tmp_path):
    """pytorch_model.bin only: read with weights_only=True, the same numbers as the model it was saved from."""
    from transformers import AutoConfig, AutoModelForObjectDetection
    m = AutoModelForObjectDetection.from_pretrained(tiny / "detr").eval()
    d = tmp_path / "bin"
    d.mkdir()
    for f in (tiny / "detr").glob("*.json"):
        (d / f.name).write_text(f.read_text())
    torch.save(m.state_dict(), d / "pytorch_model.bin")
    m2 = EN.hf_from_bin(str(d), AutoConfig.from_pretrained(d), AutoModelForObjectDetection).eval()
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(m(pixel_values=x).logits, m2(pixel_values=x).logits, atol=1e-5)


@pytest.mark.parametrize("name", ["detr", "rtv2"])
def test_engine_runs(tiny, name):
    e = EN.load({"backend": "transformers", "weights": str(tiny / name), "device": "cpu", "hf_home": str(tiny / "home")})
    assert e.task == "detect" and e.device_name == "CPU" and e.names == dict(enumerate(EN.COCO80))
    img = (np.random.default_rng(0).random((240, 320, 3)) * 255).astype(np.uint8)
    dets, t = e.predict(img, 0.0, 0.7, None, 320)
    assert set(t) == {"pre", "inf", "post"} and dets
    for c, s, x1, y1, x2, y2 in dets:
        assert 0 <= c < 80 and 0 <= s <= 1 and 0 <= x1 <= x2 <= 320 and 0 <= y1 <= y2 <= 240
    assert [d[1] for d in dets] == sorted((d[1] for d in dets), reverse=True)
    keep = {dets[0][0]}
    only, _ = e.predict(img, 0.0, 0.7, list(keep), 320)
    assert only and {d[0] for d in only} == keep


def test_engine_image_size(tiny):
    e = EN.load({"backend": "transformers", "weights": str(tiny / "detr"), "device": "cpu"})
    assert e.size_for(400) == {"shortest_edge": 400, "longest_edge": 666}
    e2 = EN.load({"backend": "transformers", "weights": str(tiny / "rtv2"), "device": "cpu"})
    assert e2.size_for(512) == {"height": 512, "width": 512}
    px = e2.proc(images=np.zeros((240, 320, 3), np.uint8), return_tensors="pt", size=e2.size_for(512))["pixel_values"]
    assert tuple(px.shape[-2:]) == (512, 512)
