"""Detection transformers from the Hugging Face Hub (backend: transformers). They run on the Inference, Compare and
Small objects pages and suggest labels; AllYolo does not train or validate them. The weights are fetched by
huggingface_hub into weights/huggingface/ (HF_HOME), the first time a model starts or from the Models page."""
import json
from pathlib import Path

# config.json model_type -> family, for a model folder saved with save_pretrained() (a fine-tuned DETR, say)
TYPES = {"detr": "detr", "deformable_detr": "deformable-detr", "conditional_detr": "conditional-detr", "yolos": "yolos",
         "rt_detr_v2": "rtdetr-v2", "d_fine": "d-fine"}

# Fetches Hub models: safetensors when the model has them (else the PyTorch .bin), and the json files.
DOWNLOAD = (
    "import json, os, sys\n"
    "os.environ['HF_HOME'] = sys.argv[1]; sys.path[:0] = json.loads(sys.argv[2])\n"
    "from huggingface_hub import HfApi, snapshot_download\n"
    "ids = sys.argv[3:]\n"
    "for i, r in enumerate(ids):\n"
    "    print(f'@@progress {i / len(ids):.2f} {r}', flush=True)\n"
    "    files = HfApi().list_repo_files(r)\n"
    "    kind = '*.safetensors' if any(f.endswith('.safetensors') for f in files) else '*.bin'\n"
    "    snapshot_download(r, allow_patterns=['*.json', '*.txt', kind])\n"
    "print('@@progress 1 Done', flush=True)\n")


def hf_home(cfg):
    return Path(cfg.weights_dir) / "huggingface"


def cache_dir(cfg, repo_id):
    return hf_home(cfg) / "hub" / ("models--" + str(repo_id).replace("/", "--"))


def cached(cfg, repo_id):
    snap = cache_dir(cfg, repo_id) / "snapshots"
    try:
        return any(any(p.glob("*.safetensors")) or any(p.glob("*.bin")) for p in snap.iterdir() if p.is_dir())
    except OSError:
        return False


def size_of(cfg, repo_id):
    d = cache_dir(cfg, repo_id) / "blobs"
    try:
        return sum(p.stat().st_size for p in d.iterdir() if p.is_file()) or None
    except OSError:
        return None


def is_model_folder(p):
    p = Path(p)
    return p.is_dir() and (p / "config.json").is_file() and ((p / "model.safetensors").is_file() or (p / "pytorch_model.bin").is_file()
                                                          or any(p.glob("model-*.safetensors")))


def family_of_folder(p):
    try:
        return TYPES.get(json.loads((Path(p) / "config.json").read_text()).get("model_type"))
    except (OSError, ValueError):
        return None


def download_cmd(env, cfg, ids):
    return ([env["python"], "-c", DOWNLOAD, str(hf_home(cfg)), json.dumps(list(env.get("pythonpath") or [])), *ids], None)
