#!/usr/bin/env python3
"""Read a run's trace.jsonl and show what the tracker actually did.

    python inspect_run.py <run_dir>                  summary + alarm evidence + anomalies
    python inspect_run.py <run_dir> --frames 936 958 frame-by-frame replay
    python inspect_run.py <run_dir> --track 2        the whole life of luggage track 2
    python inspect_run.py <run_dir> --track 4 --role person
    python inspect_run.py <run_dir> --swaps          every anomaly, in order
    python inspect_run.py <run_dir> --stitch         rejoin fragmented bag tracks

Stitching is an OFFLINE view: the live tracker splits a bag into several ids whenever it
loses it for a while, and this puts the pieces back together after the run -- so "34 ids"
becomes the number of physical bags the run actually saw, and an alarmed bag's history can
be read from before its current id existed. It never changes what the run did.

The frame replay needs the "assoc" records written from v2026-08-28.replayable onward; on
older traces it falls back to detections and track states and says so.
"""

import argparse
import collections
import math
import json
import os
import signal
import sys

try:  # so piping into head/less does not raise on exit
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
except (AttributeError, ValueError):
    pass


def load(run_dir):
    path = run_dir if run_dir.endswith(".jsonl") else os.path.join(run_dir, "trace.jsonl")
    if not os.path.exists(path):
        sys.exit("no trace at %s" % path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def by(records, kind):
    return [r for r in records if r["event"] == kind]


def head(records):
    r = by(records, "run")
    return r[0] if r else {}


def summary(R):
    h, e = head(R), (by(R, "end") or [{}])[-1]
    print("source   : %s" % h.get("source", "?"))
    print("script   : %s" % h.get("script", "(not recorded -- pre-banner run)"))
    print("version  : %s" % h.get("version", "(none)"))
    print("frames   : %s at %s fps   models p=%s l=%s"
          % (h.get("frames"), h.get("fps"), h.get("person_model"), h.get("luggage_model")))
    p = h.get("params", {})
    print("params   : conf p=%s l=%s  d_own=%s d_away=%s  unattended=%ss  grace=%ss"
          % (p.get("conf_person"), p.get("conf_luggage"), p.get("d_own"), p.get("d_away"),
             p.get("unattended_seconds"), p.get("owner_grace_sec")))
    c = e.get("event_counts", {})
    print("\nid stability")
    print("  person ids %-4s  revived %-4s  weak-box saves %-5s  spawns blocked %s"
          % (e.get("person_ids_used"), c.get("track_revived[person]", 0),
             c.get("low_conf_recovered[person]", 0), c.get("spawn_suppressed[person]", 0)))
    print("  luggage ids %-3s  revived %-4s  weak-box saves %-5s  spawns blocked %s"
          % (e.get("luggage_ids_used"), c.get("track_revived[luggage]", 0),
             c.get("low_conf_recovered[luggage]", 0), c.get("spawn_suppressed[luggage]", 0)))
    print("  merges %-4s  owner re-binds %-4s  ownership resets %-4s  suspicious matches %s"
          % (c.get("track_merged", 0), c.get("owner_rebind", 0),
             c.get("ownership_reset", 0), c.get("match_suspect", 0)))
    if "match_refused" in c or "owner_switch" in c or "carrier" in c:
        print("  refused jumps %-4s  owner switches %-4s  carrier links %-4s  bags held %s"
              % (c.get("match_refused", 0), c.get("owner_switch", 0), c.get("carrier", 0),
                 c.get("bag_held", 0)))
    alarms(R)


def alarms(R):
    al = by(R, "alarm")
    print("\nalarms (%d)" % len(al))
    if not al:
        return
    graded = "bag_drift_w" in al[0]
    if graded:
        print("  bag  class      owner   left    alarm   drift  bag seen  owner seen  max dist")
        for a in al:
            print("  L%-3d %-10s P%-5s %6.1fs %6.1fs %5.1fw %8.0f%% %10.0f%%  %s"
                  % (a["lid"], a["name"], a["owner"], a["left_at_sec"], a["t"],
                     a["bag_drift_w"], a.get("bag_seen_frac", 0) * 100,
                     a["owner_seen_frac"] * 100,
                     "     n/a" if a["owner_d_max_h"] is None else "%6.1f h" % a["owner_d_max_h"]))
            if "confidence" in a:
                print("       confidence %.2f%s%s   (0.30 still + 0.25 bag seen + 0.20 owner"
                      " watched leaving + 0.25 owner certainty)"
                      % (a["confidence"], "   NEEDS REVIEW" if a.get("review") else "",
                         "   SCENE OBJECT (already there at t=0, never carried)"
                         if a.get("scene_object") else ""))
            if "owner_rule" in a:
                print("       owner by %s  margin %s  carried %ss  (margin near 0 = a coin toss)"
                      % (a["owner_rule"], a.get("owner_margin"), a.get("owner_carry_s")))
        print("\n  drift is in bag-widths from where the bag stood when its owner left;")
        print("  'bag seen' is how much of the countdown the bag was actually visible;")
        print("  'owner seen' near 0 means the owner left the scene OR the tracker lost them.")
    else:
        for a in al:
            print("  L%-3d %-10s owner P%-4s left %.1fs alarm %.1fs  (no evidence fields "
                  "-- older run)" % (a["lid"], a["name"], a["owner"], a["left_at_sec"], a["t"]))


def swaps(R):
    kinds = ("match_suspect", "ownership_reset", "track_merged", "track_revived",
             "owner_rebind", "owner_elected", "track_lost", "nms",
             "match_refused", "owner_switch", "carrier", "bag_moved")
    rows = [r for r in R if r["event"] in kinds and r["event"] != "nms"]
    print("anomalies and identity events (%d)\n" % len(rows))
    for r in sorted(rows, key=lambda x: x["frame"]):
        k, t, f = r["event"], r["t"], r["frame"]
        if k == "match_suspect":
            ru = r.get("runner_up")
            print("  f%-6d %6.2fs  MATCH      %s %s took a box %.0f px away after %.2fs quiet"
                  "  cost %.2f%s" % (f, t, r.get("role", "?"), r["tid"], r["jump_px"],
                                     r["age_s"], r["cost"],
                                     "" if not ru else "   runner-up %s at %.2f"
                                     % (ru["tid"], ru["cost"])))
        elif k == "ownership_reset":
            print("  f%-6d %6.2fs  RESET      L%s jumped %.0f px after %.1fs quiet -- owner "
                  "P%s dropped, was %s" % (f, t, r["lid"], r["jump_px"], r["gap_s"],
                                           r.get("owner"), r.get("state")))
        elif k == "track_merged":
            print("  f%-6d %6.2fs  MERGE      keep L%s, drop L%s at iou %.2f (owners %s / %s)"
                  % (f, t, r["keep"], r["drop"], r["iou"], r.get("keep_owner"),
                     r.get("drop_owner")))
        elif k == "track_revived":
            print("  f%-6d %6.2fs  REVIVED    %s %s after %.1fs   iou %.2f sim %s"
                  % (f, t, r.get("role"), r.get("tid", r.get("lid")), r["gap_s"], r["iou"],
                     r.get("sim")))
        elif k == "owner_rebind":
            print("  f%-6d %6.2fs  RE-BIND    L%s  P%s -> P%s via %s (gap %.2fs, sim %s)"
                  % (f, t, r["lid"], r["old_owner"], r["new_owner"], r.get("via", "?"),
                     r["gap_s"], r.get("sim")))
        elif k == "owner_elected":
            n = r.get("votes_n")
            weak = "" if n is None else ("" if n >= 5 else "   <-- ON %d FRAME(S)" % n)
            mean = "  n/a" if r.get("mean_h") is None else "%.3f" % r["mean_h"]
            extra = "" if "margin" not in r else "  margin %s carried %ss" % (
                r["margin"], r.get("carry_s"))
            print("  f%-6d %6.2fs  ELECTED    L%s -> P%s  mean %s on %s frame(s)  [%s]%s%s"
                  % (f, t, r["lid"], r["owner"], mean, n, r.get("rule", "nearest"), extra,
                     weak))
        elif k == "match_refused":
            print("  f%-6d %6.2fs  REFUSED    L%s would have jumped %.0f px after %.1fs quiet"
                  " (owner P%s, %s) -- the box became its own object"
                  % (f, t, r["lid"], r["jump_px"], r["gap_s"], r.get("owner"), r.get("state")))
        elif k == "owner_switch":
            print("  f%-6d %6.2fs  SWITCH     L%s  P%s -> P%s  [%s]  (carried %ss, score %s vs %s)"
                  % (f, t, r["lid"], r["old_owner"], r["new_owner"], r.get("rule", "carried-more"),
                     r["carry_s"], r["new_score"], r["old_score"]))
        elif k == "carrier":
            print("  f%-6d %6.2fs  CARRIED    L%s moves with P%s at %.2f h (owner P%s)"
                  % (f, t, r["lid"], r["pid"], r["d_h"], r.get("owner")))
        elif k == "bag_moved":
            print("  f%-6d %6.2fs  MOVED      L%s left the spot it stood on for %.1fs"
                  % (f, t, r["lid"], r["stood_s"]))
        elif k == "track_lost":
            print("  f%-6d %6.2fs  LOST       %s %s after %.1fs alive"
                  % (f, t, r.get("role"), r.get("tid", r.get("lid")), r.get("alive_s", 0)))


# -----------------------------
# Offline stitching of fragmented luggage tracks
# -----------------------------
STITCH_MAX_GAP = 90.0      # a bag STANDING in one place may be lost this long and rejoin
STITCH_MOVING_GAP = 3.0    # a piece that was being carried: seconds, not a minute
STITCH_MAX_DIAG = 1.5      # ...and at most this many box diagonals apart
STITCH_MAX_AREA = 2.5      # a piece three times the size is a different object


def _bottom(b):
    return ((b[0] + b[2]) / 2.0, b[3])


def _diag(b):
    return math.hypot(b[2] - b[0], b[3] - b[1])


def _area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def tracklets(R):
    """One entry per luggage id: when and where it was seen, who owned it, did it alarm."""
    seg = {}
    for r in R:
        if r["event"] != "pair" or r.get("predicted"):
            continue
        s = seg.get(r["lid"])
        if s is None:
            s = seg[r["lid"]] = {"lid": r["lid"], "first_t": r["t"], "first_bbox": r["bbox"],
                                 "name": r.get("name"), "n": 0, "owners": [],
                                 "alarmed": False, "standing": 0}
        s["last_t"], s["last_bbox"] = r["t"], r["bbox"]
        s["n"] += 1
        s["standing"] += 1 if r.get("standing") else 0
        o = r.get("owner")
        if o is not None and (not s["owners"] or s["owners"][-1][1] != o):
            s["owners"].append((r["t"], o))
    for a in by(R, "alarm"):
        if a["lid"] in seg:
            seg[a["lid"]]["alarmed"] = True
    return seg


def stitch(seg, max_gap=STITCH_MAX_GAP, max_diag=STITCH_MAX_DIAG, max_area=STITCH_MAX_AREA):
    """Chain pieces that are the same physical bag. Returns (groups, links)."""
    order = sorted(seg.values(), key=lambda s: s["first_t"])
    owner_of = {s["lid"]: s["lid"] for s in order}
    ends = {s["lid"]: s for s in order}          # group root -> its latest piece
    members = {s["lid"]: [s["lid"]] for s in order}
    links = []

    def root(lid):
        while owner_of[lid] != lid:
            owner_of[lid] = owner_of[owner_of[lid]]
            lid = owner_of[lid]
        return lid

    for b in order:
        if root(b["lid"]) != b["lid"]:
            continue
        best = None
        for rt, a in list(ends.items()):
            if rt == root(b["lid"]):
                continue
            gap = b["first_t"] - a["last_t"]
            # a bag standing still is where it was left; a carried one is anywhere by then
            parked = (a["standing"] >= 0.5 * max(1, a["n"])
                      and b["standing"] >= 0.5 * max(1, b["n"]))
            if gap < -0.2 or gap > (max_gap if parked else STITCH_MOVING_GAP):
                continue
            ax, ay = _bottom(a["last_bbox"])
            bx, by = _bottom(b["first_bbox"])
            dist = math.hypot(ax - bx, ay - by)
            span = max(_diag(a["last_bbox"]), _diag(b["first_bbox"]))
            ratio = max(_area(a["last_bbox"]), _area(b["first_bbox"])) / min(
                _area(a["last_bbox"]), _area(b["first_bbox"]))
            if dist > max_diag * span or ratio > max_area:
                continue
            cost = dist / max(1.0, span) + 0.02 * gap
            if best is None or cost < best[0]:
                best = (cost, rt, dist, gap)
        if best is None:
            continue
        _, rt, dist, gap = best
        links.append((ends[rt]["lid"], b["lid"], dist, gap))
        owner_of[root(b["lid"])] = rt
        members[rt].extend(members.pop(b["lid"]))
        ends[rt] = b
        ends.pop(b["lid"], None)
    groups = [sorted(m, key=lambda l: seg[l]["first_t"]) for m in members.values()]
    return sorted(groups, key=lambda g: seg[g[0]]["first_t"]), links


def stitched(R):
    seg = tracklets(R)
    if not seg:
        print("no luggage tracks in this run")
        return
    groups, links = stitch(seg)
    merged = [g for g in groups if len(g) > 1]
    print("stitching %d luggage id(s) -> %d physical bag(s)   (%d join(s))"
          % (len(seg), len(groups), len(links)))
    print("  a join means two ids are the same bag: the second piece starts where the first")
    print("  stopped, close enough and soon enough to be nothing else.\n")
    for g in groups:
        if len(g) == 1 and not seg[g[0]]["alarmed"]:
            continue
        head = seg[g[0]]
        mark = "  ALARMED" if any(seg[l]["alarmed"] for l in g) else ""
        print("  bag %-4s %-9s %5.1f-%5.1fs   %d id(s)%s"
              % ("L%s" % g[0], head["name"], head["first_t"], seg[g[-1]]["last_t"],
                 len(g), mark))
        for lid in g:
            s = seg[lid]
            own = " ".join("P%s@%.0fs" % (o, t) for t, o in s["owners"]) or "no owner"
            print("      L%-4s %5.1f-%5.1fs  %4d frames  %3d%% standing  %s%s"
                  % (lid, s["first_t"], s["last_t"], s["n"],
                     100 * s["standing"] // max(1, s["n"]), own,
                     "   <-- alarm" if s["alarmed"] else ""))
    singles = len(groups) - len(merged)
    print("\n  %d bag(s) never fragmented, %d rebuilt from %d pieces"
          % (singles, len(merged), sum(len(g) for g in merged)))
    # What is left is NOT fragmentation of one bag: it is short-lived ids elsewhere in the
    # scene. Sizing them says whether the id count is a tracking problem or a detector one.
    brief = [s for s in seg.values() if s["last_t"] - s["first_t"] < 1.0]
    short = [s for s in seg.values() if 1.0 <= s["last_t"] - s["first_t"] < 5.0]
    lasting = len(seg) - len(brief) - len(short)
    print("  id lifetimes: %d under 1 s, %d for 1-5 s, %d longer"
          % (len(brief), len(short), lasting))
    if brief:
        print("  under 1 s: %s" % ", ".join(
            "L%s(%.1fs@%.0f,%.0f)" % (s["lid"], s["last_t"] - s["first_t"],
                                      *_bottom(s["first_bbox"]))
            for s in sorted(brief, key=lambda s: s["first_t"])[:12]))


def frames(R, a, b, role):
    assoc = {r["frame"]: r for r in R if r["event"] == "assoc" and r.get("role") == role}
    pairs = collections.defaultdict(list)
    for r in by(R, "pair"):
        pairs[r["frame"]].append(r)
    if not assoc:
        print("(this trace has no 'assoc' records -- showing track states only; re-run with"
              " v2026-08-28.replayable or later for the full association)\n")
    for f in range(a, b + 1):
        rec = assoc.get(f)
        line = "f%-6d" % f
        if rec:
            ds = " ".join("[%d](%.0f,%.0f)%.2f" % (i, d[0], d[1], d[2])
                          for i, d in enumerate(rec["dets"]))
            wk = " ".join("(%.0f,%.0f)%.2f*" % (d[0], d[1], d[2]) for d in rec["dets_weak"])
            print("%s  dets %s %s" % (line, ds or "-none-", wk))
            for m in rec["m"]:
                jump = "" if m["jump"] is None else "  moved %.0f px" % m["jump"]
                big = "   <-- JUMP" if (m["jump"] or 0) > 100 else ""
                print("           det[%s] -> %s  %s  %s -> %s%s%s"
                      % (m["d"], m["t"], m["p"], m["from"], m["to"], jump, big))
            if rec["spawned_from"]:
                print("           unmatched dets (new tracks or suppressed): %s"
                      % rec["spawned_from"])
            if rec["coasting"]:
                print("           coasting (no detection this frame): %s" % rec["coasting"])
        elif f in pairs:
            print("%s  %s" % (line, "  ".join(
                "L%s(%.0f,%.0f)%.2f %s" % (p["lid"], (p["bbox"][0] + p["bbox"][2]) / 2,
                                           (p["bbox"][1] + p["bbox"][3]) / 2, p["conf"],
                                           p["state"][:4]) for p in pairs[f])))


def track(R, tid, role):
    key = "lid" if role == "luggage" else "tid"
    print("life of %s track %s\n" % (role, tid))
    run_ = []

    def flush(acc):
        if not acc:
            return
        print("  f%-6d %6.2fs  %-18s held by weak boxes for %d frame(s), to f%d (conf %.2f-%.2f)"
              % (acc[0]["frame"], acc[0]["t"], "low_conf_recovered", len(acc),
                 acc[-1]["frame"], min(x["conf"] for x in acc), max(x["conf"] for x in acc)))
        acc.clear()

    for r in R:
        if r["event"] in ("assoc", "pair", "frame", "det", "run", "end", "nms"):
            continue
        # ownership events carry "lid" and no role; per-track events carry "tid" and a role
        mine = (r.get(key) == tid or (r.get("role") == role and r.get("tid") == tid))
        if not (mine and r.get("role", role) == role):
            continue
        # a weak-box rescue every frame is noise; report the stretch, not each frame
        if r["event"] == "low_conf_recovered":
            run_.append(r)
            continue
        flush(run_)
        extra = {k: v for k, v in r.items()
                 if k not in ("t", "frame", "event", "role", key, "bbox")}
        print("  f%-6d %6.2fs  %-18s %s" % (r["frame"], r["t"], r["event"], extra))
    flush(run_)
    if role == "luggage":
        pr = [p for p in by(R, "pair") if p["lid"] == tid]
        if pr:
            print("\n  seen in %d frames, t=%.1f..%.1f" % (len(pr), pr[0]["t"], pr[-1]["t"]))
            own, last = [], object()
            for p in pr:
                if p["owner"] != last:
                    own.append((p["t"], p["owner"]))
                    last = p["owner"]
            print("  owner history: %s"
                  % " -> ".join("P%s@%.0fs" % (o, t) for t, o in own))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--frames", nargs=2, type=int, metavar=("FROM", "TO"))
    ap.add_argument("--track", type=int)
    ap.add_argument("--role", default="luggage", choices=("luggage", "person"))
    ap.add_argument("--swaps", action="store_true")
    ap.add_argument("--alarms", action="store_true")
    ap.add_argument("--stitch", action="store_true")
    args = ap.parse_args()
    R = load(args.run_dir)
    if args.frames:
        frames(R, args.frames[0], args.frames[1], args.role)
    elif args.track is not None:
        track(R, args.track, args.role)
    elif args.swaps:
        swaps(R)
    elif args.alarms:
        alarms(R)
    elif args.stitch:
        stitched(R)
    else:
        summary(R)


if __name__ == "__main__":
    main()