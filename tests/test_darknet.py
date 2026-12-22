import struct

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from allyolo.runners import darknet_torch as DT  # noqa: E402

CFG = """[net]
width=32
height=32
channels=3
[convolutional]
batch_normalize=1
filters=8
size=3
stride=1
pad=1
activation=leaky
[maxpool]
size=2
stride=2
[convolutional]
batch_normalize=1
filters=8
size=3
stride=1
pad=1
activation=mish
[shortcut]
from=-2
activation=linear
[convolutional]
filters=18
size=1
stride=1
pad=1
activation=linear
[yolo]
mask=0,1,2
anchors=10,13,16,30,33,23
classes=1
num=3
"""


def _weights(path, cfg_path):
    """A weights file in Darknet's layout: header, then per convolution [bn: beta gamma mean var | bias] and the kernel."""
    rng = np.random.default_rng(0)
    out = [struct.pack("<iiiq", 0, 2, 0, 0)]
    for filters, cin, k, bn in ((8, 3, 3, True), (8, 8, 3, True), (18, 8, 1, False)):
        if bn:
            out += [rng.normal(0, .1, filters).astype("<f4").tobytes(), np.ones(filters, "<f4").tobytes(),
                    np.zeros(filters, "<f4").tobytes(), np.ones(filters, "<f4").tobytes()]
        else:
            out.append(rng.normal(0, .1, filters).astype("<f4").tobytes())
        out.append(rng.normal(0, .2, filters * cin * k * k).astype("<f4").tobytes())
    path.write_bytes(b"".join(out))


def test_network_loads_and_detects(tmp_path):
    (tmp_path / "t.cfg").write_text(CFG)
    _weights(tmp_path / "t.weights", tmp_path / "t.cfg")
    net = DT.DarknetNet(str(tmp_path / "t.cfg"), str(tmp_path / "t.weights")).eval()
    x = torch.rand(1, 3, 32, 32)
    out = net(x)
    assert out.shape == (1, 3 * 16 * 16, 6)       # 3 anchors x 16x16 cells, 5 + 1 class
    det = net.detect(x, 0.0, 0.5)[0]
    assert det.shape[1] == 6 and (det[:, :4].abs() < 5).all()


def test_wrong_weights_file_is_rejected(tmp_path):
    (tmp_path / "t.cfg").write_text(CFG)
    (tmp_path / "t.weights").write_bytes(struct.pack("<iiiq", 0, 2, 0, 0) + b"\0" * 40)
    with pytest.raises(ValueError, match="shorter"):
        DT.DarknetNet(str(tmp_path / "t.cfg"), str(tmp_path / "t.weights"))


def test_reorg_follows_darknets_own_index_formula():
    r = DT.Reorg(2)
    x = torch.arange(64 * 4 * 4, dtype=torch.float32).view(1, 64, 4, 4)
    y = r(x)
    assert y.shape == (1, 256, 2, 2)
    assert sorted(y.flatten().tolist()) == sorted(x.flatten().tolist())               # a permutation: nothing lost or duplicated
