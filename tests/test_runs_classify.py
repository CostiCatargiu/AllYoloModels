"""Runs of image classifiers: the model's task is known for the replay (also for runs saved before it was recorded), and
a run made on a folder of pictures lists them in the order the live worker read them."""
from allyolo.catalog import Catalog
from allyolo.config import Config
from allyolo.web import library as L


def test_model_task():
    cat = Catalog(Config())
    assert L.model_task({"task": "predict", "model_task": "classify"}) == "classify"
    assert L.model_task({"task": "segment"}) == "segment"                       # older runs overwrote the run's task
    assert L.model_task({"task": "predict", "model": "resnet152"}, cat) == "classify"
    assert L.model_task({"task": "predict", "model": "yolov8n"}, cat) == "detect"
    assert L.model_task({"task": "predict"}) == "detect"


def test_images_of_and_thumb(tmp_path):
    (tmp_path / "b").mkdir()
    for n in ("b/2.jpg", "a.png", "c.jpg"):
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    imgs, root = L.images_of(tmp_path)
    assert imgs == ["a.png", "b/2.jpg", "c.jpg"] and root == str(tmp_path)
    assert L.images_of(tmp_path / "c.jpg") == (["c.jpg"], str(tmp_path))
    assert L._first_image(tmp_path).endswith("a.png")
    assert L._first_image(tmp_path / "missing") is None
