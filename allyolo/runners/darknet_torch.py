"""
The authors' Darknet networks (YOLOv2, YOLOv3, YOLOv4 and their tiny / spp variants) as a plain PyTorch module, so they run
on the GPU.  Reads the original .cfg and .weights files; nothing else is needed (no Darknet, no OpenCV build with CUDA).

    net = DarknetNet(cfg_path, weights_path).to(device).eval()
    boxes, scores, classes = net.detect(rgb_float_tensor_Bx3xHxW)     # normalised xyxy, one list per image

Supported layers: convolutional (batch norm folded in), maxpool, route (also groups), shortcut, upsample, reorg, yolo, region.
Runs inside the model's own environment, so it must not import allyolo.
"""
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_cfg(path):
    blocks, cur = [], None
    for raw in open(path, encoding="utf-8", errors="ignore"):
        line = raw.split("#", 1)[0].split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            cur = {"type": line.strip("[]").strip().lower()}
            blocks.append(cur)
        elif "=" in line and cur is not None:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return blocks


def _ints(s):
    return [int(x) for x in s.replace(" ", "").split(",") if x != ""]


def _floats(s):
    return [float(x) for x in s.replace(" ", "").split(",") if x != ""]


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


def _act(name):
    name = (name or "linear").lower()
    if name == "leaky":
        return nn.LeakyReLU(0.1)
    if name == "mish":
        return Mish()
    if name in ("swish",):
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "logistic":
        return nn.Sigmoid()
    if name == "linear":
        return nn.Identity()
    raise ValueError(f"unsupported activation '{name}'")


class Pool(nn.Module):
    """Darknet's maxpool: total padding size-1, the smaller half on the left/top (this is what makes yolov2-tiny's 2x2 stride-1 pool keep its size)."""

    def __init__(self, size, stride):
        super().__init__()
        self.size, self.stride = size, stride
        pad = size - 1
        self.pad = (pad // 2, pad - pad // 2)

    def forward(self, x):
        l, r = self.pad
        if l or r:
            x = F.pad(x, (l, r, l, r), value=float("-inf"))
        return F.max_pool2d(x, self.size, self.stride)


class Reorg(nn.Module):
    """Darknet's reorg, index for index as its C code does it (including the odd channel scrambling the YOLOv2 weights were trained with)."""

    def __init__(self, stride):
        super().__init__()
        self.s = stride
        self._idx = {}

    def _index(self, c, h, w, device):
        key = (c, h, w, str(device))
        if key not in self._idx:
            s = self.s
            out_c = c // (s * s)
            k = torch.arange(c)[:, None, None]
            j = torch.arange(h)[None, :, None]
            i = torch.arange(w)[None, None, :]
            c2, off = k % out_c, k // out_c
            w2, h2 = i * s + off % s, j * s + off // s
            self._idx[key] = (w2 + w * s * (h2 + h * s * c2)).reshape(-1).to(device)
        return self._idx[key]

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.s
        # darknet calls its reorg with the INPUT sizes (w, h, c) and reads the input through the formula below
        idx = self._index(c, h, w, x.device)
        return x.reshape(b, -1)[:, idx].reshape(b, c * s * s, h // s, w // s)


class Route(nn.Module):
    def __init__(self, layers, groups=1, group_id=0):
        super().__init__()
        self.layers, self.groups, self.group_id = layers, groups, group_id


class Shortcut(nn.Module):
    def __init__(self, frm, act):
        super().__init__()
        self.frm, self.act = frm, _act(act)


class Head(nn.Module):
    """A [yolo] (v3/v4) or [region] (v2) output layer: raw feature map -> normalised boxes."""

    def __init__(self, blk, kind):
        super().__init__()
        self.kind = kind
        self.nc = int(blk.get("classes", 80))
        anchors = _floats(blk["anchors"])
        pairs = [(anchors[i], anchors[i + 1]) for i in range(0, len(anchors), 2)]
        if kind == "yolo":
            mask = _ints(blk["mask"]) if "mask" in blk else list(range(len(pairs)))
            pairs = [pairs[i] for i in mask]
        self.anchors = torch.tensor(pairs, dtype=torch.float32)
        self.na = len(pairs)
        self.scale_xy = float(blk.get("scale_x_y", 1.0))
        self.new_coords = int(blk.get("new_coords", 0)) == 1

    def decode(self, p, size):
        """p: (B, na*(5+nc), H, W) -> (B, H*W*na, 5+nc) with xywh normalised to the image and sigmoid/softmax applied."""
        b, _, h, w = p.shape
        p = p.view(b, self.na, 5 + self.nc, h, w).permute(0, 1, 3, 4, 2).float()          # B, A, H, W, 5+nc
        gy, gx = torch.meshgrid(torch.arange(h, device=p.device), torch.arange(w, device=p.device), indexing="ij")
        gx, gy = gx.float()[None, None], gy.float()[None, None]
        anc = self.anchors.to(p.device).view(1, self.na, 1, 1, 2)
        if self.kind == "region":                                                         # YOLOv2: anchors in grid cells, softmax classes
            xy = (torch.sigmoid(p[..., :2]) + torch.stack((gx, gy), -1)) / torch.tensor([w, h], device=p.device)
            wh = torch.exp(p[..., 2:4]) * anc / torch.tensor([w, h], device=p.device)
            obj = torch.sigmoid(p[..., 4:5])
            cls = torch.softmax(p[..., 5:], -1)
        else:                                                                             # v3 / v4: anchors in pixels of the input
            s = self.scale_xy
            if self.new_coords:
                sig = torch.sigmoid(p)
                xy = (sig[..., :2] * s - 0.5 * (s - 1) + torch.stack((gx, gy), -1)) / torch.tensor([w, h], device=p.device)
                wh = (sig[..., 2:4] * 2) ** 2 * anc / torch.tensor([size[1], size[0]], device=p.device)
                obj, cls = sig[..., 4:5], sig[..., 5:]
            else:
                xy = (torch.sigmoid(p[..., :2]) * s - 0.5 * (s - 1) + torch.stack((gx, gy), -1)) / torch.tensor([w, h], device=p.device)
                wh = torch.exp(p[..., 2:4]) * anc / torch.tensor([size[1], size[0]], device=p.device)
                obj = torch.sigmoid(p[..., 4:5])
                cls = torch.sigmoid(p[..., 5:])
        return torch.cat((xy, wh, obj, cls), -1).reshape(b, -1, 5 + self.nc)


class DarknetNet(nn.Module):
    def __init__(self, cfg_path, weights_path):
        super().__init__()
        blocks = parse_cfg(cfg_path)
        net = blocks[0]
        self.in_size = (int(net.get("height", 416)), int(net.get("width", 416)))
        self.layers = nn.ModuleList()
        self.kinds, self.heads = [], []
        ch, chans = int(net.get("channels", 3)), []
        self._bn = {}
        for i, blk in enumerate(blocks[1:]):
            t = blk["type"]
            if t == "convolutional":
                bn = int(blk.get("batch_normalize", 0))
                f, k, s = int(blk["filters"]), int(blk["size"]), int(blk["stride"])
                pad = k // 2 if int(blk.get("pad", 0)) else int(blk.get("padding", 0))
                groups = int(blk.get("groups", 1))
                seq = nn.Sequential(OrderedDict(conv=nn.Conv2d(ch, f, k, s, pad, groups=groups, bias=not bn)))
                if bn:
                    seq.add_module("bn", nn.BatchNorm2d(f, momentum=0.01, eps=1e-5))
                seq.add_module("act", _act(blk.get("activation", "linear")))
                self.layers.append(seq)
                ch = f
            elif t == "maxpool":
                self.layers.append(Pool(int(blk.get("size", 2)), int(blk.get("stride", 2))))
            elif t == "upsample":
                self.layers.append(nn.Upsample(scale_factor=int(blk.get("stride", 2)), mode="nearest"))
            elif t == "reorg":
                s = int(blk.get("stride", 2))
                self.layers.append(Reorg(s))
                ch = ch * s * s
            elif t == "route":
                ls = [x if x >= 0 else len(chans) + x for x in _ints(blk["layers"])]
                groups, gid = int(blk.get("groups", 1)), int(blk.get("group_id", 0))
                self.layers.append(Route(ls, groups, gid))
                ch = sum(chans[x] for x in ls) // groups
            elif t == "shortcut":
                frm = _ints(blk["from"])[0]
                frm = frm if frm >= 0 else len(chans) + frm
                self.layers.append(Shortcut(frm, blk.get("activation", "linear")))
            elif t in ("yolo", "region"):
                h = Head(blk, t)
                self.layers.append(h)
                self.heads.append(len(chans))
            else:
                raise ValueError(f"unsupported Darknet layer [{t}] in {cfg_path}")
            self.kinds.append(t)
            chans.append(ch)
        self.nc = next((self.layers[i].nc for i in self.heads), 80)
        self._load(weights_path)
        self._fuse()

    def _load(self, path):
        with open(path, "rb") as f:
            major, minor, _ = np.fromfile(f, dtype=np.int32, count=3)
            np.fromfile(f, dtype=np.int64 if (major * 10 + minor) >= 2 else np.int32, count=1)      # images seen
            data = np.fromfile(f, dtype=np.float32)
        p = 0

        def take(t):
            nonlocal p
            n = t.numel()
            if p + n > data.size:
                raise ValueError("the .weights file is shorter than the .cfg describes (wrong pair of files?)")
            t.data.copy_(torch.from_numpy(data[p:p + n]).view_as(t))
            p += n
        for layer, kind in zip(self.layers, self.kinds):
            if kind != "convolutional":
                continue
            conv = layer.conv
            if hasattr(layer, "bn"):
                bn = layer.bn
                take(bn.bias), take(bn.weight), take(bn.running_mean), take(bn.running_var)
            else:
                take(conv.bias)
            take(conv.weight)
        if p != data.size:
            raise ValueError(f"the .weights file has {data.size - p} more values than the .cfg describes (wrong pair of files?)")

    def _fuse(self):
        """Fold every batch norm into its convolution: fewer ops, same numbers."""
        for layer, kind in zip(self.layers, self.kinds):
            if kind == "convolutional" and hasattr(layer, "bn"):
                conv, bn = layer.conv, layer.bn
                scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                w = conv.weight * scale.view(-1, 1, 1, 1)
                b = bn.bias - bn.running_mean * scale
                fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, groups=conv.groups, bias=True)
                fused.weight.data.copy_(w.detach())
                fused.bias.data.copy_(b.detach())
                layer.conv = fused
                del layer.bn

    def forward(self, x):
        size = x.shape[2:]
        outs, heads = [], []
        for i, (layer, kind) in enumerate(zip(self.layers, self.kinds)):
            if kind == "route":
                parts = [outs[j] for j in layer.layers]
                if layer.groups > 1:
                    parts = [t.chunk(layer.groups, 1)[layer.group_id] for t in parts]
                x = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
            elif kind == "shortcut":
                x = x + outs[layer.frm]
                x = layer.act(x)
            elif kind in ("yolo", "region"):
                heads.append(layer.decode(x, size))
            else:
                x = layer(x)
            outs.append(x)
        return torch.cat(heads, 1)                                                          # B, N, 5+nc (xywh normalised)

    @torch.no_grad()
    def detect(self, x, conf, iou, classes=None, max_det=300):
        """x: (B,3,H,W) RGB in 0..1.  -> per image a tensor (n, 6): x1, y1, x2, y2 (0..1), score, class."""
        import torchvision
        pred = self(x)
        out = []
        for p in pred:
            sc, cl = (p[:, 5:] * p[:, 4:5]).max(1)                                          # objectness * class probability, best class per box
            keep = sc > conf
            if classes is not None:
                keep &= torch.isin(cl, torch.as_tensor(list(classes), device=cl.device))
            p, sc, cl = p[keep], sc[keep], cl[keep]
            if p.shape[0] == 0:
                out.append(p.new_zeros((0, 6)))
                continue
            b = p[:, :4]
            xyxy = torch.stack((b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2), 1)
            k = torchvision.ops.batched_nms(xyxy, sc, cl, iou)[:max_det]
            out.append(torch.cat((xyxy[k], sc[k, None], cl[k, None].float()), 1))
        return out
