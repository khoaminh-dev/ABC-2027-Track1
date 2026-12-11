"""Shared helpers for the paper-165 post-hoc analyses (WP-A, CPU only, no training).

Reads the official package and the saved member probabilities READ-ONLY from the
main checkout; writes only into this folder.  Every script records sha256 of the
inputs it touched (see ``Inputs``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import types

import numpy as np
import pandas as pd

# The official evaluator imports h5py only for stream_durations(); stub it when absent.
try:
    import h5py  # noqa: F401
except ImportError:
    sys.modules.setdefault("h5py", types.ModuleType("h5py"))

# Windows (system Python) or WSL (~/abl_env) view of the same read-only main checkout.
ROOT = pathlib.Path("C:/workspace/project/ABC2027" if os.name == "nt" else "/mnt/c/workspace/project/ABC2027")
DATA = ROOT / "data"
CKPT = ROOT / "supplementary/checkpoints/best_083204"
MEMBERS_DIR = ROOT / "supplementary/results/validation_rtx3050/members"
OUT = pathlib.Path(__file__).resolve().parent

sys.path.insert(0, str(CKPT))
sys.path.insert(0, str(DATA / "src"))
import event_fusion as ef  # noqa: E402  (frozen fusion code of the submitted system)
from abc2027 import evaluate as ev  # noqa: E402  (official evaluator)

RATE = 50.0
THETAS = (0.1, 0.3, 0.5)
STREAMS = [f"val_{i:02d}" for i in range(5)]
BLEND_W = [0.1875] * 4 + [0.125] * 2


# --------------------------------------------------------------------------- io
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Inputs:
    """Collects sha256 of every input file a script reads."""

    def __init__(self):
        self.files: dict[str, str] = {}

    def add(self, path):
        path = pathlib.Path(path)
        key = str(path).replace("\\", "/").replace("/mnt/c/", "C:/")
        if key not in self.files:
            self.files[key] = sha256(path)
        return path


INPUTS = Inputs()


def write_json(name: str, payload: dict, script: str):
    payload = {
        "script": pathlib.Path(script).name,
        "script_sha256": sha256(script),
        "common_sha256": sha256(__file__),
        "inputs_sha256": dict(sorted(INPUTS.files.items())),
        **payload,
    }
    path = OUT / name
    path.write_text(json.dumps(payload, indent=1, default=_json_default), encoding="utf-8")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def write_tex(name: str, text: str):
    (OUT / name).write_text(text, encoding="utf-8")


# ------------------------------------------------------------------------- data
def load_members() -> dict[str, list[np.ndarray]]:
    out = {}
    for sid in STREAMS:
        path = INPUTS.add(MEMBERS_DIR / f"{sid}.members.npz")
        d = np.load(path)
        out[sid] = [d[f"member_{k}"].astype(np.float32) for k in range(6)]
    return out


def _average(members, weights):
    # identical to ef_replay.average: float64 weighted sum, cast to float32
    return sum(w * m.astype(np.float64) for m, w in zip(members, weights)).astype(np.float32)


def build_families(members):
    fam = {"old": {}, "context": {}, "blend": {}}
    cm = [{}, {}]
    for sid, m in members.items():
        fam["old"][sid] = _average(m[:4], [0.25] * 4)
        fam["context"][sid] = _average(m[4:], [0.5] * 2)
        fam["blend"][sid] = _average(m, BLEND_W)
        cm[0][sid] = m[4]
        cm[1][sid] = m[5]
    return fam, cm


def durations(members) -> dict[str, float]:
    return {sid: len(m[0]) / RATE for sid, m in members.items()}


def load_gt():
    """Official GT with ignore_flagged=True plus metadata columns, val streams only."""
    path = INPUTS.add(DATA / "streams_events.csv")
    gt = ev.load_ground_truth(path, ignore_flagged=True)
    meta = pd.read_csv(path)
    assert len(meta) == len(gt)
    for g, row in zip(gt, meta.itertuples()):
        assert g["stream_id"] == row.stream_id and abs(g["t_start"] - row.t_start) < 1e-9
        g["event_id"] = row.event_id
        g["fall_type"] = row.fall_type
    return [g for g in gt if g["stream_id"].startswith("val")]


def load_composition():
    path = INPUTS.add(DATA / "streams_composition.csv")
    c = pd.read_csv(path)
    return c[c.stream_id.str.startswith("val")].reset_index(drop=True)


def load_events_df():
    """All validation events (including ignored ones) with metadata, for region masks."""
    path = INPUTS.add(DATA / "streams_events.csv")
    e = pd.read_csv(path)
    return e[e.stream_id.str.startswith("val")].reset_index(drop=True)


def joins(comp, sid):
    """Segment joins of one stream: (time, kind_before, kind_after, label_before, label_after)."""
    c = comp[comp.stream_id == sid].sort_values("t_start")
    k, lab, t = c.kind.values, c.label.values, c.t_start.values
    return [(float(t[i]), k[i - 1], k[i], lab[i - 1], lab[i]) for i in range(1, len(c))]


def join_type(kb, ka):
    s = {kb, ka}
    if s == {"adl"}:
        return "adl-adl"
    if s == {"adl", "fall"}:
        return "adl-fall"
    if s == {"fall"}:
        return "fall-fall"
    return "other"


def frame_regions(sid, n, comp, events_df, near_s=3.0, join_s=1.0):
    """Boolean frame masks per region type (same definitions as review165_prelim)."""
    t = np.arange(n) / RATE
    lab = np.full(n, "", dtype=object)
    sub = np.full(n, "", dtype=object)
    for c in comp[comp.stream_id == sid].itertuples():
        a, b = int(c.t_start * RATE), int(c.t_end * RATE)
        lab[a:b] = c.kind
        sub[a:b] = c.label
    evm = np.zeros(n, bool); near = np.zeros(n, bool)
    for e in events_df[events_df.stream_id == sid].itertuples():
        a, b = int(e.t_start * RATE), int(e.t_end * RATE)
        evm[a:b] = True
        near[max(0, a - int(near_s * RATE)):b + int(near_s * RATE)] = True
    jm = {"adl-adl": np.zeros(n, bool), "adl-fall": np.zeros(n, bool)}
    for tj, kb, ka, _, _ in joins(comp, sid):
        jt = join_type(kb, ka)
        if jt in jm:
            jm[jt] |= np.abs(t - tj) <= join_s
    return {
        "adl_far": (lab == "adl") & ~near,
        "adl_far_near_adl_join": (lab == "adl") & ~near & jm["adl-adl"],
        "adl_far_away_from_joins": (lab == "adl") & ~near & ~jm["adl-adl"] & ~jm["adl-fall"],
        "near_adl_fall_join_far_from_event": ~near & jm["adl-fall"],
        "other_autre": (lab == "other") & (sub == "Autre") & ~near,
        "other_empty": (lab == "other") & (sub == "Empty") & ~near,
        "fall_margin_far": (lab == "fall") & ~near,
        "fall_margin_near": (lab == "fall") & near & ~evm,
        "event": evm,
    }


# ---------------------------------------------------------------------- decoding
DEC = ef.EF_DECODERS


def decode(p, sid, cfg):
    return ef.decode_probabilities(p, sid, RATE, cfg)


def decoder_cfg(high, low, gap, mindur):
    return {"high_threshold": high, "low_threshold": low, "merge_gap_s": gap,
            "min_duration_s": mindur, "score": "mean_probability_over_final_interval"}


def control_predictions(fam, family, decoder):
    return [e for sid, p in sorted(fam[family].items()) for e in decode(p, sid, DEC[decoder])]


def fuse(fam, cm, anchor="blend", gate="dual_moderate", moderate=0.35, fraction=0.2, strong=0.8,
         anchor_decoder="E35", proposal_decoder="D08"):
    """Re-implementation of ef_predictions with free gate parameters.

    Verified to reproduce ef_predictions exactly for the six locked policies
    (see 00_verify.py).  Returns (predictions, decisions)."""
    preds, decisions = [], []
    for sid in sorted(fam["old"]):
        A = decode(fam[anchor][sid], sid, DEC[anchor_decoder] if isinstance(anchor_decoder, str) else anchor_decoder)
        Q = decode(fam["context"][sid], sid, DEC[proposal_decoder] if isinstance(proposal_decoder, str) else proposal_decoder)
        order = sorted(range(len(A)), key=lambda i: A[i]["score"], reverse=True)
        rank = {idx: 0.5 + 0.5 * (len(A) - r) / (len(A) + 1) for r, idx in enumerate(order)}
        for i, e in enumerate(A):
            preds.append({**e, "score": rank[i], "origin": "anchor"})
        accepted = []
        n = len(fam["context"][sid])
        for qi in sorted(range(len(Q)), key=lambda i: Q[i]["score"], reverse=True):
            e = Q[qi]
            a = max(0, math.ceil(e["t_start"] * RATE - 1e-7))
            b = min(n, math.ceil(e["t_end"] * RATE - 1e-7))
            seg = [c[sid][a:b] for c in cm]
            mod = [float((s >= moderate).mean()) for s in seg]
            stg = [float((s >= strong).mean()) for s in seg]
            pmax = [float(s.max()) for s in seg]
            ov_a = any(min(e["t_end"], q["t_end"]) > max(e["t_start"], q["t_start"]) for q in A)
            ov_q = any(min(e["t_end"], q["t_end"]) > max(e["t_start"], q["t_start"]) for q in accepted)
            gp = (gate == "none" or (gate == "single_strong" and max(stg) >= fraction)
                  or (gate == "dual_moderate" and min(mod) >= fraction))
            reason = ("anchor_overlap" if ov_a else "added_context_overlap" if ov_q
                      else "support_gate_failed" if not gp else "accepted")
            decisions.append({"stream_id": sid, "proposal_index": qi, "t_start": e["t_start"],
                              "t_end": e["t_end"], "raw_context_score": e["score"], "decision": reason,
                              "gate_pass": bool(gp), "member0_pmax": pmax[0], "member1_pmax": pmax[1],
                              "member0_fraction_moderate": mod[0], "member1_fraction_moderate": mod[1],
                              "member0_fraction_strong": stg[0], "member1_fraction_strong": stg[1]})
            if reason == "accepted":
                accepted.append(e)
                preds.append({**e, "score": 0.49 * e["score"], "origin": "proposal"})
    return preds, decisions


SYSTEM_LABELS = {
    "old__E35": "Base (E35)",
    "context__D08": "Context (D08)",
    "blend__E35": "Blend (E35)",
    "old_rescue_none": "Base + rescue, no gate",
    "old_rescue_single_strong": "Base + rescue, one strong",
    "old_rescue_dual_moderate": "Base + rescue, dual",
    "blend_rescue_none": "Blend + rescue, no gate",
    "blend_rescue_single_strong": "Blend + rescue, one strong",
    "blend_rescue_dual_moderate": "Blend + rescue, dual (final)",
}
FINAL = "blend_rescue_dual_moderate"


def paper_systems(fam, cm):
    """The nine systems of Tables 1 and 3, produced by the frozen event_fusion code."""
    out = {}
    for k in ["old__E35", "context__D08", "blend__E35"]:
        out[k] = ef.ef_apply_selected(fam, cm, k)[0]
    for p in ef.ef_plan():
        out[p["id"]] = ef.ef_predictions(fam, cm, p)[0]
    return out


GATE_MODERATE = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
GATE_FRACTION = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def gate_grid(fam, cm, anchor="blend"):
    """48 dual-support gates (moderate threshold x minimum fraction), fixed decoders."""
    out = []
    for m in GATE_MODERATE:
        for f in GATE_FRACTION:
            out.append(({"anchor": anchor, "gate": "dual_moderate", "moderate": m, "fraction": f},
                        fuse(fam, cm, anchor=anchor, gate="dual_moderate", moderate=m, fraction=f)[0]))
    return out


# ----------------------------------------------------------------------- scoring
class Scorer:
    """Decomposes official scoring into per-item contributions.

    For each theta: a 0/1 vector over the evaluable falls (TP or FN), and the list
    of unmatched, non-ignored predictions (FP) with their stream/start time.  The
    greedy matching is computed once on the full data (as the official evaluator
    does); resampling then reweights these items.
    """

    def __init__(self, gt, durs):
        self.durs = durs
        self.hours = sum(durs.values()) / 3600.0
        self.gt_by = {sid: [g for g in gt if g["stream_id"] == sid] for sid in durs}
        self.scored = [g for sid in sorted(durs) for g in self.gt_by[sid] if not g["ignore"]]
        self.n_events = len(self.scored)

    def items(self, preds, thetas=THETAS):
        by = {sid: [p for p in preds if p["stream_id"] == sid] for sid in self.durs}
        res = {}
        for th in thetas:
            tp = []
            fp = []
            n_ign = 0
            pairs_all = []
            for sid in sorted(self.durs):
                r = ev._match_stream(self.gt_by[sid], by[sid], th)
                matched_gt = {gi: (pi, iou) for pi, gi, iou in r["pairs"]}
                matched_p = {pi for pi, _, _ in r["pairs"]}
                for gi, g in enumerate(r["scored"]):
                    tp.append(gi in matched_gt)
                    if gi in matched_gt:
                        pi, iou = matched_gt[gi]
                        pairs_all.append((sid, g["t_start"], g["t_end"], by[sid][pi], iou))
                ign = [g for g in self.gt_by[sid] if g["ignore"]]
                for pi, q in enumerate(by[sid]):
                    if pi in matched_p:
                        continue
                    if any(ev._intervals_overlap(q["t_start"], q["t_end"], g["t_start"] - ev.IGNORE_MARGIN_S,
                                                 g["t_end"] + ev.IGNORE_MARGIN_S) for g in ign):
                        n_ign += 1
                        continue
                    fp.append((sid, q["t_start"], q["t_end"]))
                assert r["false_positive"] == sum(1 for x in fp if x[0] == sid)
            res[th] = {"tp": np.array(tp, bool), "fp": fp, "ignored": n_ign, "pairs": pairs_all}
        return res

    def point(self, items):
        out = {}
        f1s = []
        for th, it in items.items():
            tp = int(it["tp"].sum()); fn = self.n_events - tp; fp = len(it["fp"])
            f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
            out[f"{th:.1f}"] = {"tp": tp, "fp": fp, "fn": fn, "f1": f1, "ignored": it["ignored"],
                                "fa_per_hour": fp / self.hours}
            if th in THETAS:
                f1s.append(f1)
        out["mean_f1"] = float(np.mean(f1s))
        out["fa_per_hour"] = out["0.3"]["fa_per_hour"]
        return out


def official_report(preds, gt, durs):
    """Run the official evaluate() for a cross-check."""
    p = [{"stream_id": x["stream_id"], "t_start": x["t_start"], "t_end": x["t_end"], "score": x["score"],
          "t_alarm": None} for x in preds]
    return ev.evaluate(gt, p, durs, 0.3)


# --------------------------------------------------------------------- bootstrap
class Blocks:
    """Contiguous time blocks of length BL seconds within each stream."""

    def __init__(self, durs, bl):
        self.bl = bl
        self.keys = []
        self.hours = []
        for sid in sorted(durs):
            D = durs[sid]
            for b in range(int(math.ceil(D / bl))):
                length = min(bl, D - b * bl)
                if length > 1e-9:
                    self.keys.append((sid, b))
                    self.hours.append(length / 3600.0)
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.hours = np.array(self.hours)
        self.n = len(self.keys)

    def of(self, sid, t):
        return self.index[(sid, int(t // self.bl))]


def count_vectors(scorer: Scorer, items, blocks: Blocks):
    """Arrays (3 thetas, n_blocks) for TP, FN, FP."""
    nb = blocks.n
    TP = np.zeros((len(THETAS), nb)); FN = np.zeros_like(TP); FP = np.zeros_like(TP)
    ev_blocks = np.array([blocks.of(g["stream_id"], g["t_start"]) for g in scorer.scored])
    for t, th in enumerate(THETAS):
        it = items[th]
        np.add.at(TP[t], ev_blocks[it["tp"]], 1)
        np.add.at(FN[t], ev_blocks[~it["tp"]], 1)
        for sid, s, _e in it["fp"]:
            FP[t, blocks.of(sid, s)] += 1
    return TP, FN, FP


def block_weights(n, B, rng):
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float64)


def f1_from(tp, fp, fn):
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)


def metrics_from_weights(cv, W, hours):
    """cv=(TP,FN,FP) arrays (3, nb); W (B, nb) block weights -> dict of (B,) arrays."""
    TP, FN, FP = cv
    tp = W @ TP.T; fn = W @ FN.T; fp = W @ FP.T  # (B, 3)
    f1 = f1_from(tp, fp, fn)
    h = W @ hours
    return {"mean_f1": f1.mean(1), "f1_0.1": f1[:, 0], "f1_0.3": f1[:, 1], "f1_0.5": f1[:, 2],
            "fa_per_hour": fp[:, 1] / h}


def metrics_event_bootstrap(scorer, items, blocks, E, W):
    """Event bootstrap: TP/FN from resampled falls (E: (B, n_events) counts), FP from blocks (W)."""
    out = {}
    f1s = []
    for t, th in enumerate(THETAS):
        tpv = items[th]["tp"].astype(float)
        tp = E @ tpv; fn = E @ (1 - tpv)
        fpb = np.zeros(blocks.n)
        for sid, s, _e in items[th]["fp"]:
            fpb[blocks.of(sid, s)] += 1
        fp = W @ fpb
        f1 = f1_from(tp, fp, fn); f1s.append(f1)
        out[f"f1_{th:.1f}"] = f1
        if th == 0.3:
            out["fa_per_hour"] = fp / (W @ blocks.hours)
    out["mean_f1"] = np.mean(f1s, 0)
    return out


def stack_counts(scorer, items_list, blocks):
    """(C, 3, nb) arrays TP, FN, FP for a list of candidate item dicts."""
    cvs = [count_vectors(scorer, it, blocks) for it in items_list]
    return tuple(np.stack([cv[i] for cv in cvs]) for i in range(3))


def _cand_metrics(S, W, hours):
    """S=(TP,FN,FP) each (C,3,nb); W (B,nb) -> mean F1 (C,B) and FA/h (C,B)."""
    TP, FN, FP = S
    tp = np.einsum("bn,ctn->cbt", W, TP)
    fn = np.einsum("bn,ctn->cbt", W, FN)
    fp = np.einsum("bn,ctn->cbt", W, FP)
    f1 = f1_from(tp, fp, fn)
    return f1.mean(-1), fp[..., 1] / (W @ hours)[None, :]


def select_in_bootstrap(S, W, hours):
    """Re-run 'pick the best candidate' inside every bootstrap draw.

    Selection rule = official order restricted to what is resampleable: highest
    in-bag mean F1, then lowest in-bag FA/h, then candidate order.  Returns per
    draw: chosen index, in-bag F1 of the chosen one, its F1 on the original data
    (Harrell/Efron optimism bootstrap) and on out-of-bag blocks."""
    C_, B = S[0].shape[0], W.shape[0]
    f_in, fa_in = _cand_metrics(S, W, hours)
    full = np.ones((1, W.shape[1]))
    f_full, fa_full = _cand_metrics(S, full, hours)
    O = (W == 0).astype(float)
    f_oob, fa_oob = _cand_metrics(S, O, hours)
    key = np.where(np.isfinite(f_in), f_in, -np.inf)
    best = np.empty(B, int)
    for b in range(B):
        m = key[:, b].max()
        tied = np.flatnonzero(np.isclose(key[:, b], m, rtol=0, atol=1e-12))
        best[b] = tied[np.argmin(fa_in[tied, b])] if len(tied) > 1 else tied[0]
    idx = np.arange(B)
    app_full = f_full[:, 0]
    ref = int(np.lexsort((np.arange(C_), fa_full[:, 0], -app_full))[0])
    out = {"chosen": best, "f_in": f_in[best, idx], "f_full": app_full[best], "f_oob": f_oob[best, idx],
           "fa_oob": fa_oob[best, idx], "fa_full": fa_full[best, 0], "apparent_index": ref,
           "apparent_f1": float(app_full[ref]), "apparent_fa": float(fa_full[ref, 0]),
           "all_f_oob": f_oob, "all_f_in": f_in, "all_f_full": app_full}
    out["optimism"] = out["f_in"] - out["f_full"]
    out["corrected"] = float(app_full[ref] - np.nanmean(out["optimism"]))
    return out


def summarize(v, point=None):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    d = {"ci95": [float(lo), float(hi)], "boot_mean": float(v.mean()), "boot_sd": float(v.std(ddof=1))}
    if point is not None:
        d["point"] = float(point)
    return d


def summarize_diff(v, point):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "p_le_0": float((v <= 0).mean()),
            "p_ge_0": float((v >= 0).mean()), "boot_sd": float(v.std(ddof=1))}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial) p-value for discordant counts b, c."""
    from scipy.stats import binomtest
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(b, n, 0.5).pvalue)


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def fmt_pp(x, nd=1):
    s = f"{100 * x:+.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s
