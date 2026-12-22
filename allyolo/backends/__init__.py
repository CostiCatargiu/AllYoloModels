from allyolo.backends.ultralytics_backend import UltralyticsBackend
from allyolo.backends.repo_backend import RepoBackend
from allyolo.backends.torchvision_backend import TorchvisionBackend

BACKENDS = {"ultralytics": UltralyticsBackend, "repo": RepoBackend, "torchvision": TorchvisionBackend}


def get_backend(spec, cfg):
    if spec.get("backend") == "darknet":
        raise SystemExit(f"{spec['title']} runs in the web app only (allyolo serve: Live, Compare, Small objects); "
                         "training and validation of the original Darknet models are not supported.")
    if spec.get("backend") == "transformers":
        raise SystemExit(f"{spec['title']} runs in the web app only (allyolo serve: Inference, Compare, Small objects, label "
                         "suggestions); AllYolo does not train or validate the Hugging Face models.")
    try:
        return BACKENDS[spec["backend"]](cfg)
    except KeyError:
        raise SystemExit(f"model family '{spec['family']}' has unknown backend '{spec.get('backend')}'")
