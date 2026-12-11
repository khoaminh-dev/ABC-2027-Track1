"""Real-data panel for Figure 1 of paper 165 (one validation excerpt).

Reads the frozen per-member validation probabilities (RTX 3050 re-run of the submitted bundle),
rebuilds p_B, p_C, p_A and the anchor-preserving event fusion exactly as
supplementary/src/inference.py (ef_predictions with policy blend_rescue_dual_moderate), checks that
the rebuilt events equal the archived validation_5columns.csv for every validation stream, and
plots one excerpt that contains all four outcomes of the policy:
  anchor (kept), proposal rejected for overlapping an anchor, proposal accepted by the dual-support
  gate, proposal rejected by the gate; with the ground-truth falls.

Inputs (read-only, not in git):
  <main checkout>/supplementary/results/validation_rtx3050/members/val_XX.members.npz
  <main checkout>/supplementary/results/validation_rtx3050/validation_5columns.csv
  <main checkout>/data/streams_events.csv
Output: paper/abc2027_ieee/figures/fig01b_real_example.pdf (+ preview PNG).

Usage: python scripts/review165_figures/real_example_panel.py [--root C:/workspace/project/ABC2027]
       [--stream val_04 --t0 143 --t1 181]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT_PDF = REPO / "paper" / "abc2027_ieee" / "figures" / "fig01b_real_example.pdf"
OUT_PNG = Path(__file__).resolve().parent / "previews" / "fig01b_real_example.png"
RATE = 50.0
# Decoders as in supplementary/src/inference.py EF_DECODERS (paper: anchor / proposal decoder).
ANCHOR_DEC = dict(high=0.80, low=0.30, gap_s=0.40, min_s=0.20)
PROPOSAL_DEC = dict(high=0.35, low=0.20, gap_s=0.20, min_s=0.60)
MODERATE, MIN_FRACTION = 0.35, 0.20
# Member order of the bundle: four base networks, then two context networks (0.1875 / 0.125 weights).
BASE, CONTEXT = [0, 1, 2, 3], [4, 5]


def decode(p: np.ndarray, high, low, gap_s, min_s):
    p = np.asarray(p, dtype=np.float64)
    edges = np.diff(np.r_[False, p >= low, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    gap = int(np.floor(gap_s * RATE + 1e-9))
    min_frames = max(1, int(np.ceil(min_s * RATE - 1e-9)))
    out = []
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        if p[a:b].max() < high:
            continue
        if out and a - out[-1][1] <= gap:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a / RATE, b / RATE, float(p[a:b].mean())) for a, b in out if b - a >= min_frames]


def fuse(members: list[np.ndarray]):
    w = [0.1875] * 4 + [0.125] * 2
    p_a = sum(wi * m.astype(np.float64) for wi, m in zip(w, members)).astype(np.float32)
    p_c = sum(0.5 * members[i].astype(np.float64) for i in CONTEXT).astype(np.float32)
    p_b = sum(0.25 * members[i].astype(np.float64) for i in BASE).astype(np.float32)
    anchors = decode(p_a, **ANCHOR_DEC)
    proposals = decode(p_c, **PROPOSAL_DEC)
    order = sorted(range(len(anchors)), key=lambda i: anchors[i][2], reverse=True)
    n = len(anchors)
    rank = {i: 0.5 + 0.5 * (n - r) / (n + 1) for r, i in enumerate(order)}
    events = [(s, e, rank[i], "anchor") for i, (s, e, _) in enumerate(anchors)]
    accepted, decisions = [], []
    for j in sorted(range(len(proposals)), key=lambda k: proposals[k][2], reverse=True):
        s, e, score = proposals[j]
        a = max(0, math.ceil(s * RATE - 1e-7))
        b = min(len(p_c), math.ceil(e * RATE - 1e-7))
        support = [float((members[i][a:b] >= MODERATE).mean()) for i in CONTEXT]
        over_a = any(min(e, q[1]) > max(s, q[0]) for q in anchors)
        over_q = any(min(e, q[1]) > max(s, q[0]) for q in accepted)
        gate = min(support) >= MIN_FRACTION
        why = "anchor_overlap" if over_a else "added_overlap" if over_q else "gate_failed" if not gate else "accepted"
        decisions.append((s, e, why, support))
        if why == "accepted":
            accepted.append((s, e))
            events.append((s, e, 0.49 * score, "accepted"))
    return dict(p_a=p_a, p_b=p_b, p_c=p_c, anchors=anchors, decisions=decisions, events=events)


def check_against_archive(root: Path, streams: dict[str, list[np.ndarray]]) -> None:
    ref = pd.read_csv(root / "supplementary/results/validation_rtx3050/validation_5columns.csv")
    for sid, members in streams.items():
        got = sorted((round(s, 2), round(e, 2), round(sc, 6)) for s, e, sc, _ in fuse(members)["events"])
        r = ref[ref.stream_id == sid]
        want = sorted(zip(r.t_start.round(2), r.t_end.round(2), r.score.round(6)))
        if got != want:
            raise SystemExit(f"rebuilt events differ from archive for {sid}:\n{got}\n{want}")
    print(f"rebuilt events equal validation_5columns.csv for {len(streams)} streams")


def plot(res, members, gt: pd.DataFrame, t0: float, t1: float) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "pdf.fonttype": 42, "axes.unicode_minus": False,
    })
    blue, purple, orange, green, red, grey = "#26548c", "#7030a0", "#b06010", "#1e6e46", "#b02020", "#808080"
    a, b = int(t0 * RATE), int(t1 * RATE)
    t = np.arange(a, b) / RATE
    fig, axes = plt.subplots(3, 1, figsize=(345 / 72, 2.55), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.0, 1.0, 0.95], hspace=0.12))
    ax = axes[0]
    ax.plot(t, res["p_b"][a:b], color=blue, lw=0.9, label=r"$p_B$ (base mean)")
    ax.plot(t, res["p_c"][a:b], color=purple, lw=0.9, ls=(0, (3, 1.4)), label=r"$p_C$ (context mean)")
    ax.plot(t, res["p_a"][a:b], color=orange, lw=0.7, alpha=0.9, label=r"$p_A$ (blend)")
    ax.axhline(0.80, color=orange, lw=0.5, ls=":")
    ax.axhline(0.35, color=purple, lw=0.5, ls=":")
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.35, 0.8, 1.0])
    ax.set_yticklabels(["0", "0.35", "0.80", "1"])
    ax.set_ylabel("probability")
    ax.legend(loc="upper center", ncol=1, frameon=False, handlelength=2.2, borderaxespad=0.1,
              columnspacing=1.2)

    ax = axes[1]
    ax.plot(t, members[CONTEXT[0]][a:b], color=purple, lw=0.8, label=r"$p^{(c)}_1$")
    ax.plot(t, members[CONTEXT[1]][a:b], color="#c08ad8", lw=0.8, label=r"$p^{(c)}_2$")
    ax.axhline(MODERATE, color="black", lw=0.5, ls=":")
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.35, 1.0])
    ax.set_yticklabels(["0", "0.35", "1"])
    ax.set_ylabel("context nets")
    ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=2.0, borderaxespad=0.1)

    ax = axes[2]
    rows = {"ground truth": 3, "anchors": 2, "proposals": 1, "output": 0}
    h = 0.62

    def bar(row, s, e, color, hatch=None, fill=True):
        ax.add_patch(plt.Rectangle((s, rows[row] - h / 2), e - s, h, facecolor=color if fill else "white",
                                   edgecolor=color, lw=0.6, hatch=hatch))

    for _, g in gt.iterrows():
        bar("ground truth", g.t_start, g.t_end, "black")
    for s, e, _ in res["anchors"]:
        if e > t0 and s < t1:
            bar("anchors", s, e, orange)
    labels = {"accepted": ("accepted", green, None, True),
              "gate_failed": ("rejected: gate", red, "////", False),
              "anchor_overlap": ("rejected: overlap", grey, "////", False),
              "added_overlap": ("rejected: overlap", grey, "////", False)}
    for s, e, why, sup in res["decisions"]:
        if e > t0 and s < t1:
            name, color, hatch, fill = labels[why]
            bar("proposals", s, e, color, hatch, fill)
            if why == "gate_failed":
                j = int(np.argmin(sup))
                txt, x, ha = name + r" ($u_%d=%.2g$)" % (j + 1, sup[j]), e + 0.25, "left"
            else:
                txt, x, ha = name, s - 0.25, "right"
            ax.text(x, rows["proposals"], txt, ha=ha, va="center", fontsize=6.5, color=color)
    for s, e, _, kind in res["events"]:
        if e > t0 and s < t1:
            bar("output", s, e, orange if kind == "anchor" else green)
    ax.set_yticks(list(rows.values()))
    ax.set_yticklabels(list(rows.keys()))
    ax.set_ylim(-0.55, 3.55)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(t0, t1)
    ax.set_xlabel("time in validation stream (s)")
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.align_ylabels(axes)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.01)
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(f"wrote {OUT_PDF.relative_to(REPO)} and {OUT_PNG.relative_to(REPO)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("C:/workspace/project/ABC2027"),
                    help="checkout that holds supplementary/results and data/ (read-only)")
    ap.add_argument("--stream", default="val_04")
    ap.add_argument("--t0", type=float, default=148.0)
    ap.add_argument("--t1", type=float, default=178.0)
    args = ap.parse_args()
    mdir = args.root / "supplementary/results/validation_rtx3050/members"
    streams = {}
    for f in sorted(mdir.glob("val_*.members.npz")):
        d = np.load(f)
        streams[f.name.split(".")[0]] = [d[f"member_{i}"] for i in range(6)]
    check_against_archive(args.root, streams)
    members = streams[args.stream]
    res = fuse(members)
    gt = pd.read_csv(args.root / "data/streams_events.csv")
    gt = gt[(gt.stream_id == args.stream) & (gt.t_end > args.t0) & (gt.t_start < args.t1)]
    print(gt[["event_id", "t_start", "t_end", "fall_type", "ignore"]].to_string(index=False))
    for s, e, why, sup in res["decisions"]:
        if e > args.t0 and s < args.t1:
            print(f"proposal {s:.2f}-{e:.2f}: {why}, u = {sup[0]:.2f}, {sup[1]:.2f}")
    plot(res, members, gt, args.t0, args.t1)


if __name__ == "__main__":
    main()
