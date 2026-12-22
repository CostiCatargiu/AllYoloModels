"""SORT and ByteTrack, written to slot into the unattended-luggage pipeline in place of its own association step.

Both keep a constant-velocity Kalman filter per object (state: centre, scale, aspect ratio and their speeds), predict
every track forward each frame, and match detections to tracks by overlap (IoU) with the Hungarian algorithm.

  SORT       (Bewley et al., 2016)   one association round, with the confident detections only.
  ByteTrack  (Zhang et al., 2022)    two rounds: confident detections first, then the weak ones for the tracks still
                                     unmatched, so a half hidden object keeps its identity.

The pipeline already splits detections into confident and weak by its own thresholds; this module takes both lists.
Identities are plain integers, never reused. An object only gets an identity once it has been matched `min_hits`
times, as in the originals; until then update() answers None for it and the pipeline ignores that box.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _to_z(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2.0, b[1] + h / 2.0, w * h, w / max(h, 1e-6)])


def _to_box(x):
    s, r = max(float(x[2]), 1e-6), max(float(x[3]), 1e-6)
    w = np.sqrt(s * r)
    h = s / max(w, 1e-6)
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0])


class _Kalman:
    """The constant-velocity filter of SORT, 7 states and 4 measurements."""

    def __init__(self, box):
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)
        self.R = np.diag([1.0, 1.0, 10.0, 10.0])
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4])
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 1e-4])
        self.x = np.zeros(7)
        self.x[:4] = _to_z(box)

    def predict(self):
        if self.x[6] + self.x[2] <= 0:
            self.x[6] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return _to_box(self.x)

    def update(self, box):
        y = _to_z(box) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def box(self):
        return _to_box(self.x)


def _iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def _associate(trk_boxes, det_boxes, min_iou):
    """-> (matches [(track_index, det_index)], unmatched track indices, unmatched detection indices)."""
    if not len(trk_boxes) or not len(det_boxes):
        return [], list(range(len(trk_boxes))), list(range(len(det_boxes)))
    iou = _iou_matrix(trk_boxes, det_boxes)
    ti, di = linear_sum_assignment(-iou)
    matches = [(t, d) for t, d in zip(ti, di) if iou[t, d] >= min_iou]
    mt, md = {t for t, _ in matches}, {d for _, d in matches}
    return matches, [t for t in range(len(trk_boxes)) if t not in mt], [d for d in range(len(det_boxes)) if d not in md]


class _Track:
    def __init__(self, tid, box):
        self.tid, self.kf = tid, _Kalman(box)
        self.hits, self.since = 1, 0          # matches so far, frames since the last one
        self.confirmed = False


class Tracker:
    """kind: "sort" or "bytetrack". max_age is in frames: how long a track is kept while it goes unmatched."""

    def __init__(self, kind="bytetrack", max_age=30, min_hits=None, iou_high=None, iou_low=0.5):
        if kind not in ("sort", "bytetrack"):
            raise ValueError(f"unknown tracker {kind!r}")
        self.kind, self.max_age = kind, int(max(1, max_age))
        self.min_hits = min_hits if min_hits is not None else (3 if kind == "sort" else 2)
        self.iou_high = iou_high if iou_high is not None else (0.3 if kind == "sort" else 0.2)
        self.iou_low = iou_low
        self.tracks, self.next_id, self.frame = [], 1, 0

    def update(self, hi, lo=()):
        """hi, lo: lists of xyxy boxes (confident / weak detections). -> (ids for hi, ids for lo), None where there is no
        identity: a box the tracker is not sure about yet, and any weak box that matched nothing."""
        self.frame += 1
        preds = [t.kf.predict() for t in self.tracks]
        hi = [np.asarray(b, float) for b in hi]
        lo = [np.asarray(b, float) for b in lo] if self.kind == "bytetrack" else []
        hi_ids, lo_ids = [None] * len(hi), [None] * len(lo)

        m, un_t, un_d = _associate(preds, hi, self.iou_high)
        for t, d in m:
            tr = self.tracks[t]
            tr.kf.update(hi[d])
            tr.hits, tr.since = tr.hits + 1, 0
            hi_ids[d] = tr.tid if self._sure(tr) else None
        if self.kind == "bytetrack" and lo:
            # the second round: weak boxes for the tracks that were being followed a moment ago and found nothing
            fresh = [t for t in un_t if self.tracks[t].since == 0]
            m2, _, _ = _associate([preds[t] for t in fresh], lo, self.iou_low)
            gone = set()
            for k, d in m2:
                t = fresh[k]
                tr = self.tracks[t]
                tr.kf.update(lo[d])
                tr.hits, tr.since = tr.hits + 1, 0
                lo_ids[d] = tr.tid if self._sure(tr) else None
                gone.add(t)
            un_t = [t for t in un_t if t not in gone]
        for t in un_t:
            self.tracks[t].since += 1
        for d in un_d:                                   # a confident box nobody claims starts a track
            tr = _Track(self.next_id, hi[d])
            self.next_id += 1
            self.tracks.append(tr)
            hi_ids[d] = tr.tid if self._sure(tr) else None
        self.tracks = [t for t in self.tracks if t.since <= self.max_age]
        return hi_ids, lo_ids

    def _sure(self, tr):
        if not tr.confirmed and (tr.hits >= self.min_hits or self.frame <= self.min_hits):
            tr.confirmed = True                          # the first frames confirm at once, as in the originals
        return tr.confirmed
