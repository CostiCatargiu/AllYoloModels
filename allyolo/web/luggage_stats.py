"""Statistics of one luggage run, read from its trace.jsonl (what the pipeline decided, frame by frame)."""
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def _avg(v):
    return round(sum(v) / len(v), 2) if v else 0.0


ANOMALY = {  # event -> (label, how to say it)
    "match_suspect": ("Suspicious match", lambda r: f"{r.get('role', '?')} {r.get('tid')} took a box {r.get('jump_px', 0):.0f} px away after {r.get('age_s', 0):.1f} s quiet"),
    "ownership_reset": ("Owner dropped", lambda r: f"bag {r.get('lid')} jumped {r.get('jump_px', 0):.0f} px, owner P{r.get('owner')} dropped"),
    "track_merged": ("Tracks merged", lambda r: f"kept bag {r.get('keep')}, dropped bag {r.get('drop')}"),
    "track_revived": ("Identity revived", lambda r: f"{r.get('role')} {r.get('tid', r.get('lid'))} came back after {r.get('gap_s', 0):.1f} s"),
    "owner_rebind": ("Owner re-bound", lambda r: f"bag {r.get('lid')}: P{r.get('old_owner')} to P{r.get('new_owner')} via {r.get('via', '?')}"),
    "owner_switch": ("Owner switched", lambda r: f"bag {r.get('lid')}: P{r.get('old_owner')} to P{r.get('new_owner')} ({r.get('rule', '')})"),
    "match_refused": ("Jump refused", lambda r: f"bag {r.get('lid', r.get('tid'))} would have jumped {r.get('jump_px', 0):.0f} px, became its own object"),
    "bag_moved": ("Bag moved", lambda r: f"bag {r.get('lid')} left the spot it stood on for {r.get('stood_s', 0):.1f} s"),
    "carrier": ("Bag carried", lambda r: f"bag {r.get('lid')} moves with P{r.get('pid')} (owner P{r.get('owner')})"),
    "owner_elected": ("Owner chosen", lambda r: f"bag {r.get('lid')} to P{r.get('owner')} on {r.get('votes_n')} frame(s), margin {r.get('margin')}"),
}


def _physical(f):
    """The bags as they physically are: ids of one bag that the tracker lost and re-created are joined (offline, see inspect_run)."""
    try:
        import sys
        pipe = str(Path(__file__).resolve().parent.parent / "pipeline")
        if pipe not in sys.path:
            sys.path.insert(0, pipe)
        import inspect_run as I
        R = I.load(str(f))
        seg = I.tracklets(R)
        if not seg:
            return None
        groups, links = I.stitch(seg)
        merged = [g for g in groups if len(g) > 1]
        life = [s["last_t"] - s["first_t"] for s in seg.values()]
        return {"ids": len(seg), "bags": len(groups), "joins": len(links), "rebuilt": len(merged),
                "under_1s": sum(1 for v in life if v < 1.0), "to_5s": sum(1 for v in life if 1.0 <= v < 5.0), "longer": sum(1 for v in life if v >= 5.0),
                "groups": [{"ids": g, "alarmed": any(seg[i]["alarmed"] for i in g), "name": seg[g[0]]["name"],
                            "from": seg[g[0]]["first_t"], "to": seg[g[-1]]["last_t"]} for g in groups if len(g) > 1 or seg[g[0]]["alarmed"]]}
    except Exception:
        return None


def compute(run_dir):
    f = Path(run_dir) / "trace.jsonl"
    if not f.is_file():
        return None
    ev, run, end = Counter(), {}, {}
    frames = []
    created, lost, life = defaultdict(int), defaultdict(int), defaultdict(list)
    reid, refused, suppressed = defaultdict(int), defaultdict(int), defaultdict(int)
    bags, elected, pair_ev = {}, {}, Counter()
    states, alarms, anomalies = [], [], []
    dconf = defaultdict(list)
    with open(f, "rb") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            e = r.get("event")
            ev[e] += 1
            if e in ANOMALY and e != "owner_elected" and len(anomalies) < 400:
                try:
                    anomalies.append({"t": r.get("t"), "frame": r.get("frame"), "kind": ANOMALY[e][0], "text": ANOMALY[e][1](r)})
                except (TypeError, ValueError):
                    pass
            role = r.get("role")
            if e == "run":
                run = r
            elif e == "end":
                end = r
            elif e == "frame":
                frames.append(r)
            elif e == "det" and role and not r.get("weak"):
                dconf[role].append(float(r.get("conf") or 0))
            elif e == "track_new":
                created[role] += 1
            elif e == "track_lost":
                lost[role] += 1
                if r.get("alive_s") is not None:
                    life[role].append(float(r["alive_s"]))
            elif e in ("track_revived", "track_reclaimed", "track_relinked"):
                reid[role] += 1
            elif e == "match_refused":
                refused[role] += 1
            elif e == "spawn_suppressed":
                suppressed[role or "person"] += 1
            elif e in ("owner_elected", "owner_lost", "owner_back", "owner_switch", "owner_rebind", "ownership_reset"):
                pair_ev[e] += 1
                if e == "owner_elected" and r.get("lid") not in elected:
                    elected[r["lid"]] = {"t": r.get("t"), "owner": r.get("owner"), "margin": r.get("margin"), "rule": r.get("rule")}
            elif e == "alarm":
                alarms.append({k: r.get(k) for k in ("lid", "name", "owner", "left_at_sec", "t", "bag_drift_w", "bag_seen_frac", "owner_seen_frac",
                                                      "confidence", "review", "scene_object", "owner_rule", "owner_margin", "owner_carry_s", "owner_d_max_h")})
            elif e == "state":
                states.append({"t": r.get("t"), "lid": r.get("lid"), "from": r.get("frm"), "to": r.get("to"), "owner": r.get("owner")})
            elif e == "bag_summary":
                bags[r["lid"]] = r
    cnt = end.get("event_counts") or {}
    fps = float(run.get("fps") or 25.0)
    n = len(frames)
    if not n:
        return None

    def col(k):
        return [float(x.get(k) or 0) for x in frames]

    inf = sorted(col("infer_ms"))
    # one point per second of video: the busiest frame of that second
    series = {"persons": [], "luggage": [], "owned": [], "unattended": [], "alarms": []}
    step = max(1, int(round(fps)))
    for i in range(0, n, step):
        chunk = frames[i:i + step]
        for k in series:
            series[k].append(max(int(x.get(k) or 0) for x in chunk))
    bag_rows = []
    for lid, b in sorted(bags.items()):
        el = elected.get(lid, {})
        bag_rows.append({
            "lid": lid, "name": b.get("name"), "owner": b.get("owner"), "state": b.get("state"), "alarmed": bool(b.get("alarmed")),
            "first_t": b.get("first_t"), "last_seen_t": b.get("last_seen_t"), "away_since": b.get("away_since"),
            "unattended_s": b.get("unattended_s"), "elected_t": el.get("t"), "margin": el.get("margin"),
            "bag_seen_frac": b.get("bag_seen_frac"), "owner_seen_frac": b.get("owner_seen_frac"),
        })
    owned_frames = sum(1 for x in frames if int(x.get("owned") or 0) > 0)
    tr = {}
    for role in ("person", "luggage"):
        tr[role] = {"created": created[role], "lost": lost[role], "reidentified": reid[role], "refused": refused[role],
                    "suppressed": suppressed[role], "avg_life_s": _avg(life[role]),
                    "max_alive": int(max(col("person_tracks" if role == "person" else "luggage_tracks") or [0]))}
    return {
        "frames": n, "fps": fps, "video_s": round(n / fps, 1),
        "detections": {
            "person": {"per_frame": _avg(col("person_dets")), "weak_per_frame": _avg(col("person_dets_low")), "avg_conf": _avg(dconf["person"])},
            "luggage": {"per_frame": _avg(col("luggage_dets")), "weak_per_frame": _avg(col("luggage_dets_low")), "avg_conf": _avg(dconf["luggage"])},
        },
        "speed": {"infer_ms_avg": _avg(inf), "infer_ms_p95": round(inf[int(0.95 * (len(inf) - 1))], 1) if inf else 0.0,
                  "loop_fps_avg": _avg([x for x in col("loop_fps") if x > 0])},
        "tracking": tr,
        "ids_used": {"person": end.get("person_ids_used"), "luggage": end.get("luggage_ids_used")},
        "pairs": {"bags": len(bag_rows), "with_owner": sum(1 for b in bag_rows if b["owner"] is not None),
                  "owned_frames_pct": round(100 * owned_frames / n, 1), "events": dict(pair_ev), "alarmed": sum(1 for b in bag_rows if b["alarmed"])},
        "bags": bag_rows,
        "states": states[:200],
        "series": {"step_s": step / fps, **series},
        "events": {k: v for k, v in ev.items() if k},
        "tracker": run.get("tracker"),
        "identity": {k: v for k, v in {
            "weak_box_saves_person": cnt.get("low_conf_recovered[person]", 0), "weak_box_saves_luggage": cnt.get("low_conf_recovered[luggage]", 0),
            "merges": cnt.get("track_merged", 0), "owner_rebinds": cnt.get("owner_rebind", 0), "ownership_resets": cnt.get("ownership_reset", 0),
            "suspicious_matches": cnt.get("match_suspect", 0), "refused_jumps": cnt.get("match_refused", 0), "owner_switches": cnt.get("owner_switch", 0),
            "carrier_links": cnt.get("carrier", 0), "bags_held": cnt.get("bag_held", 0)}.items()},
        "alarms": alarms,
        "anomalies": anomalies,
        "physical": _physical(f),
    }
