"""Near-identical pictures and leakage between the splits of a dataset (Datasets page > Health check, and the export).

The scan in dsinspect.py finds byte-identical files only. Surveillance and video datasets leak through frames that are
*nearly* the same: the next frame of the clip, a re-encoded copy, a slightly shifted crop. Here every picture is reduced to a
64-bit difference hash (dHash: the picture in grey at 9 x 8 pixels, one bit per left-right brightness step); two pictures whose
hashes differ in at most `threshold` bits are linked, and union-find turns the links into groups of mutually near-identical
pictures. A group that has members in two splits is a leak.

The same groups make a leakage-free split: the export can assign each whole group to one split (stratified greedy, as in
the LuggageDataset v6i paper), or leave out the validation / test pictures that have a near-copy in training.

Hashes are kept in <root>/.allyolo/dscache/<dataset>.dhash.json.gz, per picture, and computed again only for pictures
that changed. Nothing in the dataset is changed.
"""
import gzip
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from allyolo import dsinspect as DI

DEFAULT_THRESHOLD = 5          # bits out of 64: catches re-encodes and small motion, keeps different scenes apart
MAX_THRESHOLD = 12
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash_image(im, size=8):
    """64-bit difference hash of an opened PIL picture (the same hash as the paper's split script)."""
    from PIL import Image
    a = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    v = 0
    for b in (a[:, 1:] > a[:, :-1]).flatten():
        v = (v << 1) | int(b)
    return v


def dhash(path, size=8):
    """dHash of a picture file, or None if it cannot be opened."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return dhash_image(im, size)
    except Exception:  # noqa
        return None


def _cache_file(cfg, src):
    return DI.cache_dir(cfg) / f"{src.key}.dhash.json.gz"


def hashes(cfg, src, recs, on_progress=None):
    """One hash per record (None for pictures that cannot be read), reusing the stored ones of unchanged pictures."""
    on_progress = on_progress or (lambda f, t: None)
    f = _cache_file(cfg, src)
    try:
        with gzip.open(f, "rt") as fh:
            old = json.load(fh)
    except (OSError, ValueError):
        old = {}
    out = [None] * len(recs)
    todo = []
    for i, r in enumerate(recs):
        k = f"{r['s']}/{r['n']}"
        hit = old.get(k)
        if hit and hit[0] == r.get("q"):
            out[i] = None if hit[1] is None else int(hit[1], 16)
        elif "unreadable" not in r["i"]:
            todo.append(i)
    if todo:
        on_progress(0.0, f"Comparing pictures: {len(todo):,} to read")
        done = [0]

        def one(i):
            r = recs[i]
            out[i] = dhash(src.images_dir(r["s"]) / r["n"])
            done[0] += 1
            if done[0] % 200 == 0:
                on_progress(done[0] / len(todo), f"Read {done[0]:,} of {len(todo):,} pictures")
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as ex:
            list(ex.map(one, todo))
        new = {f"{r['s']}/{r['n']}": [r.get("q"), None if out[i] is None else f"{out[i]:016x}"] for i, r in enumerate(recs)}
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as fh:
                json.dump(new, fh)
            tmp.replace(f)
        except OSError:
            pass
    on_progress(1.0, "Pictures compared")
    return out


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _ham(h, arr):
    return _POP[(arr ^ h).view(np.uint8).reshape(-1, 8)].sum(axis=1)


def groups(hs, threshold=DEFAULT_THRESHOLD):
    """Group ids (one per hash; None for missing hashes) of the pictures linked by Hamming distance <= threshold.

    Identical hashes are merged first; the distinct ones are compared through the pigeonhole rule (two hashes within
    `threshold` bits agree exactly on at least one of threshold + 1 bands), so only pictures sharing a band are compared."""
    threshold = max(0, min(MAX_THRESHOLD, int(threshold)))
    idx = [i for i, h in enumerate(hs) if h is not None]
    uniq = {}
    for i in idx:
        uniq.setdefault(hs[i], []).append(i)
    keys = list(uniq)
    uf = _UF(len(keys))
    if threshold > 0 and len(keys) > 1:
        arr = np.array(keys, dtype=np.uint64)
        nb = threshold + 1
        edges = [round(64 * b / nb) for b in range(nb + 1)]
        for b in range(nb):
            lo, hi = edges[b], edges[b + 1]
            band = (arr >> np.uint64(lo)) & np.uint64((1 << (hi - lo)) - 1)
            buckets = defaultdict(list)
            for j, v in enumerate(band.tolist()):
                buckets[v].append(j)
            for members in buckets.values():
                if len(members) < 2:
                    continue
                m = np.array(members)
                sub = arr[m]
                for a in range(len(m) - 1):
                    d = _ham(sub[a], sub[a + 1:])
                    for off in np.nonzero(d <= threshold)[0]:
                        uf.union(int(m[a]), int(m[a + 1 + off]))
    out = [None] * len(hs)
    for j, k in enumerate(keys):
        g = uf.find(j)
        for i in uniq[k]:
            out[i] = g
    return out


def _sp(s):
    return {"valid": "val", "validation": "val"}.get(s, s)


def report(recs, gid, max_examples=40):
    """What the groups mean for the splits: how many cross a split boundary, which pairs of splits share pictures, and
    the val / test pictures that have a near-copy in training."""
    by = defaultdict(list)
    for i, g in enumerate(gid):
        if g is not None:
            by[g].append(i)
    sizes = sorted((len(v) for v in by.values()), reverse=True)
    crossing, pairs, leaking, within = [], defaultdict(int), defaultdict(int), defaultdict(int)
    for g, members in by.items():
        sps = sorted({_sp(recs[i]["s"]) for i in members}, key=lambda s: (DI.SPLIT_ORDER.index(s) if s in DI.SPLIT_ORDER else 9, s))
        for sp in sps:
            n = sum(1 for i in members if _sp(recs[i]["s"]) == sp)
            if n > 1:
                within[sp] += n - 1
        if len(sps) < 2:
            continue
        crossing.append(g)
        for a in range(len(sps)):
            for b in range(a + 1, len(sps)):
                pairs[f"{sps[a]}–{sps[b]}"] += 1
        # the pictures that should not be there: all but the first split's copies (training first)
        for i in members:
            if _sp(recs[i]["s"]) != sps[0]:
                leaking[_sp(recs[i]["s"])] += 1
    crossing.sort(key=lambda g: -len(by[g]))
    examples = []
    for g in crossing[:max_examples]:
        per = defaultdict(list)                          # a few pictures of every split the group is in
        for i in sorted(by[g], key=lambda i: recs[i]["n"]):
            per[_sp(recs[i]["s"])].append(i)
        order = sorted(per, key=lambda s: (DI.SPLIT_ORDER.index(s) if s in DI.SPLIT_ORDER else 9, s))
        shown = []
        while len(shown) < 6 and any(per[s] for s in order):
            for s in order:
                if per[s] and len(shown) < 6:
                    shown.append(per[s].pop(0))
        examples.append({"size": len(by[g]), "splits": {s: sum(1 for i in by[g] if _sp(recs[i]["s"]) == s) for s in order},
                         "pictures": [{"s": recs[i]["s"], "n": recs[i]["n"]} for i in shown]})
    return {
        "pictures": sum(sizes), "groups": len(sizes), "singletons": sum(1 for s in sizes if s == 1),
        "largest": sizes[0] if sizes else 0, "mean": round(sum(sizes) / len(sizes), 2) if sizes else 0,
        "crossing": len(crossing), "pairs": dict(pairs), "leaking": dict(leaking), "within": dict(within),
        "unhashed": sum(1 for g in gid if g is None), "examples": examples,
    }


def leaking_keys(recs, gid):
    """"split/name" of every picture that has a near-copy in an earlier split (train, then val, then test): the pictures
    a leakage-free copy with the splits kept leaves out, and what the Pictures tab lists under "near-copy"."""
    rank = lambda s: DI.SPLIT_ORDER.index(_sp(s)) if _sp(s) in DI.SPLIT_ORDER else 9  # noqa: E731
    first = {}
    for r, g in zip(recs, gid):
        if g is not None:
            first[g] = min(first.get(g, 9), rank(r["s"]))
    return [f"{r['s']}/{r['n']}" for r, g in zip(recs, gid) if g is not None and rank(r["s"]) > first[g]]


def check(cfg, ref, threshold=DEFAULT_THRESHOLD, on_progress=None, with_keys=False):
    """The leakage check of a dataset: scan (cached), hash (cached), group, report."""
    on_progress = on_progress or (lambda f, t: None)
    sc = DI.scan(cfg, ref, on_progress=lambda f, t: on_progress(0.1 * f, t))
    src = DI.Source(cfg, ref)
    hs = hashes(cfg, src, sc["records"], on_progress=lambda f, t: on_progress(0.1 + 0.85 * f, t))
    on_progress(0.96, "Grouping near-identical pictures")
    gid = groups(hs, threshold)
    out = report(sc["records"], gid)
    out.update(threshold=int(threshold), signature=sc["signature"])
    if with_keys:
        out["_keys"] = leaking_keys(sc["records"], gid)
    return out


def assign_groups(units, fractions, classes_of, seed=0):
    """Whole groups to splits, stratified and greedy (the paper's procedure): the largest groups first, each to the split
    that is furthest below its target share, counting pictures four times as much as the classes.
    units: list of lists of records; fractions: (train, val, test). -> {id(record): split}."""
    import random
    rnd = random.Random(int(seed))
    order = list(range(len(units)))
    rnd.shuffle(order)                                   # ties between equal sizes are broken by the seed
    order.sort(key=lambda u: -len(units[u]))
    vec = [defaultdict(int) for _ in units]
    for u, recs in enumerate(units):
        for r in recs:
            for c in classes_of(r):
                vec[u][c] += 1
    all_cls = sorted({c for v in vec for c in v}, key=str)
    tot_img = sum(len(u) for u in units)
    tot_cls = {c: sum(v.get(c, 0) for v in vec) for c in all_cls}
    sps = [s for s, f in zip(DI.SPLIT_ORDER, fractions) if f > 0]
    frs = [f for f in fractions if f > 0]
    tgt = {s: {"img": f * tot_img, **{c: f * tot_cls[c] for c in all_cls}} for s, f in zip(sps, frs)}
    cur = {s: defaultdict(float) for s in sps}
    k = max(1, len(all_cls))
    out = {}
    for u in order:
        best, best_need = sps[0], None
        for s in sps:
            need = 4.0 * (tgt[s]["img"] - cur[s]["img"]) / max(tgt[s]["img"], 1.0)
            for c in vec[u]:
                need += (1.0 / k) * (tgt[s][c] - cur[s][c]) / max(tgt[s][c], 1.0)
            if best_need is None or need > best_need:
                best, best_need = s, need
        cur[best]["img"] += len(units[u])
        for c, n in vec[u].items():
            cur[best][c] += n
        for r in units[u]:
            out[id(r)] = best
    return out
