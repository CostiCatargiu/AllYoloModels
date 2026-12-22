"""Comparison tables across runs: terminal, Markdown, CSV and LaTeX (booktabs) for papers."""
import csv
import math
from pathlib import Path

from allyolo import console as C
from allyolo.runs import list_runs, resolve_run

COLS = [  # key, header, format, higher-is-better
    ("model", "Model", "{}", None),
    ("dataset", "Dataset", "{}", None),
    ("split", "Split", "{}", None),
    ("params_m", "Params (M)", "{:.1f}", None),
    ("gflops", "GFLOPs", "{:.1f}", None),
    ("precision", "P", "{:.3f}", True),
    ("recall", "R", "{:.3f}", True),
    ("mAP50", "mAP50", "{:.3f}", True),
    ("mAP50_95", "mAP50-95", "{:.3f}", True),
    ("inf_ms", "Inference (ms)", "{:.1f}", False),
    ("fps", "FPS", "{:.0f}", True),
    ("run", "Run", "{}", None),
]


def _row(run):
    m, man = run.metrics or {}, run.read()
    mi = m.get("model_info") or {}
    sp = m.get("speed_ms") or {}
    inf = sp.get("inference")
    tot = sum(v for k, v in sp.items() if k in ("preprocess", "inference", "postprocess")) or sp.get("total")
    return {
        "model": man.get("label") or man.get("model"), "dataset": man.get("dataset"), "split": m.get("split", man.get("split", "")),
        "params_m": mi.get("params") / 1e6 if mi.get("params") else None, "gflops": mi.get("gflops"),
        "precision": m.get("precision"), "recall": m.get("recall"), "mAP50": m.get("mAP50"), "mAP50_95": m.get("mAP50_95"),
        "inf_ms": inf, "fps": (1000.0 / tot) if tot else None, "run": run.path.name, "_per_class": m.get("per_class") or {},
    }


def collect(cfg, refs=None, task="val", dataset=None, split=None, latest=True):
    if refs:
        runs = []
        for r in refs:
            run = resolve_run(cfg, r)
            if run is None:
                raise SystemExit(f"run not found: {r}")
            runs.append(run)
    else:
        runs = [r for r in list_runs(cfg, task) if r.metrics]
    rows = [_row(r) for r in runs if r.metrics]
    if dataset:
        rows = [r for r in rows if r["dataset"] == dataset]
    if split:
        rows = [r for r in rows if r["split"] == split]
    if latest and not refs:   # one row per model/dataset/split: the most recent run
        keep = {}
        for r in rows:
            keep[(r["model"], r["dataset"], r["split"])] = r
        rows = list(keep.values())
    return rows


def _fmt(v, f):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    try:
        return f.format(v)
    except (ValueError, TypeError):
        return str(v)


def render(rows, sort="mAP50_95", out=None, per_class=False, caption=None):
    if not rows:
        C.warn("no runs with metrics match")
        return
    rows = sorted(rows, key=lambda r: -(r.get(sort) or -1))
    cols = [c for c in COLS if any(r.get(c[0]) not in (None, "") for r in rows)]
    if len({r["dataset"] for r in rows}) == 1 and len(rows) > 1:
        cols = [c for c in cols if c[0] != "dataset"]
    best = {}
    for k, _, _, hib in cols:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if hib is not None and vals:
            best[k] = max(vals) if hib else min(vals)
    trows = []
    for r in rows:
        cells = []
        for k, _, f, _ in cols:
            s = C.esc(_fmt(r.get(k), f))
            if k in best and r.get(k) == best[k] and len(rows) > 1:
                s = f"[bold green]{s}[/]"
            cells.append(s if k != "run" else f"[dim]{s}[/]")
        trows.append(cells)
    C.table([c[1] for c in cols], trows, align=["left" if c[3] is None else "right" for c in cols],
            title=f"Comparison ({len(rows)} runs, sorted by {sort})")
    if per_class:
        classes = sorted({c for r in rows for c in r["_per_class"]})
        C.table(["Model"] + classes,
                [[C.esc(r["model"])] + [_fmt((r["_per_class"].get(c) or {}).get("mAP50_95"), "{:.3f}") for c in classes] for r in rows],
                title="Per-class mAP50-95")
    if out:
        write(rows, cols, best, out, per_class, caption)


def write(rows, cols, best, out, per_class=False, caption=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    classes = sorted({c for r in rows for c in r["_per_class"]}) if per_class else []
    if ext == ".csv":
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([c[1] for c in cols] + [f"{c} mAP50-95" for c in classes])
            for r in rows:
                w.writerow([r.get(c[0]) for c in cols] + [(r["_per_class"].get(c) or {}).get("mAP50_95") for c in classes])
    elif ext in (".tex", ".latex"):
        cols_t = [c for c in cols if c[0] != "run"]
        spec = "l" + "r" * (len(cols_t) - 1 + len(classes))
        L = ["\\begin{table}[t]", "\\centering", "\\small"]
        if caption:
            L.append(f"\\caption{{{caption}}}")
        L += [f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
              " & ".join([c[1].replace("%", "\\%") for c in cols_t] + [f"{c}" for c in classes]) + " \\\\", "\\midrule"]
        for r in rows:
            cells = []
            for k, _, f, _ in cols_t:
                s = _fmt(r.get(k), f).replace("_", "\\_").replace("–", "--")
                if k in best and r.get(k) == best[k] and len(rows) > 1:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            cells += [_fmt((r["_per_class"].get(c) or {}).get("mAP50_95"), "{:.3f}") for c in classes]
            L.append(" & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        out.write_text("\n".join(L) + "\n")
    else:
        L = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "|".join("---" if c[3] is None else "---:" for c in cols) + "|"]
        for r in rows:
            cells = []
            for k, _, f, _ in cols:
                s = _fmt(r.get(k), f)
                if k in best and r.get(k) == best[k] and len(rows) > 1:
                    s = f"**{s}**"
                cells.append(s)
            L.append("| " + " | ".join(cells) + " |")
        out.write_text("\n".join(L) + "\n")
    C.ok(f"written {out}")
