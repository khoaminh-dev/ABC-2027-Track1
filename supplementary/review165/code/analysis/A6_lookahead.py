"""A6 (part 1). Algorithmic look-ahead by impulse propagation, and event-level decision delay.

1. Preprocessing (EMA residual / frame difference) and descriptors: an impulse at one
   input frame is pushed through the frozen code; the earliest output frame that changes
   gives the look-ahead.
2. Networks: the six frozen checkpoints are loaded (float64 copies); an impulse at one
   window frame of the radar input x or of the descriptor input c is propagated and the
   changed logits are located; confirmed with the input gradient (Jacobian support).
3. System look-ahead per frame = max(network reach on x, network reach on c + descriptor
   reach), also under the deployed 400-frame window / 200-frame core block scheme.
4. Event level, from the saved validation probabilities of the final system: when could
   each emitted interval be decided if the offline pipeline ran on a stream?  Anchors
   (blend, E35) can alarm once p reaches the high threshold; their interval is final after
   the merge gap; context proposals need their whole interval, the merge gap and the
   overlap status of nearby anchor runs before the gate can be applied.  All times add
   the frame-level look-ahead L.  Compute time is ignored (see A6_runtime_cpu).
"""
import json
import sys
import types

import numpy as np
import torch

import common as C

sys.modules.setdefault("h5py", types.ModuleType("h5py"))
sys.path.insert(0, str(C.CKPT / "base_models"))
import context_inference as CI  # noqa: E402

torch.set_grad_enabled(True)
rng = np.random.default_rng(165)
res = {}

# ---- 1. preprocessing and descriptor reach --------------------------------------
pipe = json.loads(C.INPUTS.add(C.CKPT / "base_models/pipeline.json").read_text(encoding="utf-8"))
CI.EMA_ALPHA = -np.expm1(-1.0 / (50 * pipe["preprocess"]["ema_tau_s"]))
N, J = 1200, 600
raw = rng.normal(size=(3, N, 368)).astype(np.float32)
b0, _, _ = CI.feature_chunk(raw)
raw2 = raw.copy(); raw2[:, J, :] += 5.0
b1, _, _ = CI.feature_chunk(raw2)
chg = np.flatnonzero(np.abs(b1 - b0).reshape(N, -1).max(1) > 0)
res["preprocessing"] = {"impulse_frame": J, "first_changed": int(chg.min()), "future_reach_frames": int(J - chg.min()),
                        "note": "EMA residual and frame difference are causal (no look-ahead); EMA has infinite past memory"}
rms = np.asarray(pipe["train_rms"])
bands, energy = CI.ctx_reduce(raw, b0, rms)
bands2, energy2 = CI.ctx_reduce(raw2, b1, rms)
d0, names = CI.ctx_descriptors(bands, energy, 50, pipe["context_spec"]["horizons_s"])
d1, _ = CI.ctx_descriptors(bands2, energy2, 50, pipe["context_spec"]["horizons_s"])
diff = np.abs(d1 - d0) > 0
rows = np.flatnonzero(diff.any(1))
per_group = {}
for g in ["instant", "h1s", "h2s", "h4s"]:
    cols = [i for i, n in enumerate(names) if (n.startswith(g) if g != "instant" else not n.startswith("h"))]
    r = np.flatnonzero(diff[:, cols].any(1))
    per_group[g] = {"future_reach_frames": int(J - r.min()), "past_reach_frames": int(r.max() - J)}
D_FUT = int(J - rows.min())
res["descriptors"] = {"future_reach_frames": D_FUT, "future_reach_s": D_FUT / C.RATE,
                      "past_reach_frames": int(rows.max() - J), "by_group": per_group}
print("descriptors", res["descriptors"])

# ---- 2. network reach ------------------------------------------------------------
T = 400
nets = []
for k, m in enumerate(pipe["members"]):
    ck = torch.load(C.INPUTS.add(C.CKPT / "base_models" / m["checkpoint"]), map_location="cpu", weights_only=True)
    cfg = ck["model_config"]
    net = CI.ContextFallNet(cfg); net.load_state_dict(ck["model_state"]); net.eval(); net.double()
    nets.append((k, net, cfg))


def reach_impulse(net, use_ctx, which, tau=200):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(1, 3, 2, T, 368, generator=g, dtype=torch.float64)
    c = torch.randn(1, 129, T, generator=g, dtype=torch.float64) if use_ctx else None
    with torch.no_grad():
        y0 = net(x, c)
        if which == "x":
            x2 = x.clone(); x2[:, :, :, tau, :] += 3.0; y1 = net(x2, c)
        else:
            c2 = c.clone(); c2[:, :, tau] += 3.0; y1 = net(x, c2)
    ch = torch.nonzero((y1 - y0).abs()[0] > 0).flatten().numpy()
    return {"future_reach_frames": int(tau - ch.min()), "past_reach_frames": int(ch.max() - tau)}


def reach_grad(net, use_ctx, which, t=200):
    g = torch.Generator().manual_seed(11)
    x = torch.randn(1, 3, 2, T, 368, generator=g, dtype=torch.float64, requires_grad=True)
    c = torch.randn(1, 129, T, generator=g, dtype=torch.float64, requires_grad=True) if use_ctx else None
    y = net(x, c)
    y[0, t].backward()
    gr = (x.grad.abs().sum((0, 1, 2, 4)) if which == "x" else c.grad.abs().sum((0, 1)))
    nz = torch.nonzero(gr > 0).flatten().numpy()
    return {"future_reach_frames": int(nz.max() - t), "past_reach_frames": int(t - nz.min())}


res["networks"] = {}
for k, net, cfg in nets:
    use = bool(cfg.get("use_context"))
    r = {"use_context": use, "temporal_dilations": cfg["temporal_dilations"], "n_params": int(sum(p.numel() for p in net.parameters()))}
    r["x_impulse"] = reach_impulse(net, use, "x"); r["x_grad"] = reach_grad(net, use, "x")
    assert r["x_impulse"] == r["x_grad"], r
    if use:
        r["c_impulse"] = reach_impulse(net, use, "c"); r["c_grad"] = reach_grad(net, use, "c")
        assert r["c_impulse"] == r["c_grad"], r
    res["networks"][f"member_{k}"] = r
    print(k, r)

# ---- 3. system frame-level look-ahead -------------------------------------------
Lx = max(r["x_impulse"]["future_reach_frames"] for r in res["networks"].values())
Lc = max(r["c_impulse"]["future_reach_frames"] for r in res["networks"].values() if r["use_context"])
L_base, L_ctx = Lx, max(Lx, Lc + D_FUT)
core = np.arange(200)
avail = 299 - core  # future frames inside the 400-frame window for core position k
eff_ctx = np.maximum(np.minimum(Lx, avail), np.minimum(Lc, avail) + D_FUT)
res["system"] = {
    "network_x_future_frames": Lx, "network_c_future_frames": Lc, "descriptor_future_frames": D_FUT,
    "base_member_lookahead_s": L_base / C.RATE, "context_member_lookahead_s": L_ctx / C.RATE,
    "final_system_lookahead_s": max(L_base, L_ctx) / C.RATE,
    "windowed_context_lookahead_s_range": [float(eff_ctx.min() / C.RATE), float(eff_ctx.max() / C.RATE)],
    "block_scheme": "outputs are produced in 200-frame core blocks from 400-frame windows (100 frames each side)",
    "block_latency_first_core_frame_s": max(300, 199 + Lc + D_FUT + 1) / C.RATE,
    "block_latency_last_core_frame_s": max(101, Lc + D_FUT + 1) / C.RATE,
    "note": "a streaming re-implementation needs only the intrinsic look-ahead; the deployed block scheme waits for the whole window",
}
L = max(L_base, L_ctx) / C.RATE
print("system", res["system"])

# ---- 4. event-level decision delay on validation --------------------------------
members = C.load_members()
fam, cm = C.build_families(members)
durs = C.durations(members)
gt = C.load_gt()
sc = C.Scorer(gt, durs)
preds, dec = C.fuse(fam, cm, anchor="blend", gate="dual_moderate")
E35, D08 = C.DEC["E35"], C.DEC["D08"]


def runs(p, low):
    e = np.diff(np.r_[False, p >= low, False].astype(np.int8))
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


def final_frame(p, end, cfg):
    """Frame at which an interval ending at `end` cannot change any more."""
    gap = int(np.floor(cfg["merge_gap_s"] * C.RATE + 1e-9))
    t = end + gap
    for a, b in runs(p, cfg["low_threshold"]):
        if end < a <= end + gap:  # a later run inside the gap did not merge => it never reached high
            t = max(t, b)
    return t


def run_status_frame(p, a, b, high):
    """Frame at which it is known whether run [a,b) reaches `high`."""
    hit = np.flatnonzero(p[a:b] >= high)
    return a + int(hit[0]) if len(hit) else b


rows = []
for sid in C.STREAMS:
    pb, pc = fam["blend"][sid].astype(np.float64), fam["context"][sid].astype(np.float64)
    for q in [x for x in preds if x["stream_id"] == sid]:
        s, e = int(round(q["t_start"] * C.RATE)), int(round(q["t_end"] * C.RATE))
        if q["origin"] == "anchor":
            alarm = s + int(np.flatnonzero(pb[s:e] >= E35["high_threshold"])[0])
            final = final_frame(pb, e, E35)
            decide = alarm
        else:
            final = final_frame(pc, e, D08)
            dep = [run_status_frame(pb, a, b, E35["high_threshold"]) for a, b in runs(pb, E35["low_threshold"]) if a < e and b > s]
            decide = max([final] + dep)
            alarm = decide
        rows.append({"stream_id": sid, "origin": q["origin"], "t_start": q["t_start"], "t_end": q["t_end"],
                     "alarm_s": alarm / C.RATE + L, "final_s": max(final, decide) / C.RATE + L})
items = sc.items(preds)[0.3]
key = {(r["stream_id"], r["t_start"], r["t_end"]): r for r in rows}
tp_rows = []
for sid, gs, ge, p, iou in items["pairs"]:
    r = key[(sid, p["t_start"], p["t_end"])]
    tp_rows.append({**r, "gt_start": gs, "gt_end": ge, "alarm_after_gt_start_s": r["alarm_s"] - gs,
                    "final_after_gt_end_s": r["final_s"] - ge, "alarm_after_gt_end_s": r["alarm_s"] - ge})


def stats(v):
    v = np.asarray(v)
    return {"n": int(len(v)), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}


ev_stats = {}
for org in ["anchor", "proposal", "all"]:
    sub = [r for r in tp_rows if org == "all" or r["origin"] == org]
    ev_stats[org] = {"alarm_after_gt_start_s": stats([r["alarm_after_gt_start_s"] for r in sub]),
                     "alarm_after_gt_end_s": stats([r["alarm_after_gt_end_s"] for r in sub]),
                     "final_after_gt_end_s": stats([r["final_after_gt_end_s"] for r in sub])}
res["event_level"] = {"theta": 0.3, "lookahead_added_s": L, "true_positives": ev_stats, "rows": tp_rows,
                      "definition": {"alarm": "anchor: first frame with p>=0.80 inside the interval; proposal: gate decision "
                                     "(interval final + merge gap 0.2 s + status of overlapping blend runs)",
                                     "final": "interval end + merge gap (+ any non-merging run inside the gap)"}}
print(json.dumps(ev_stats, indent=1))
C.write_json("A6_lookahead.json", {"notes": __doc__, **res}, __file__)

S = res["system"]
a, pr, al = ev_stats["anchor"], ev_stats["proposal"], ev_stats["all"]
tex = [r"% A6 look-ahead: generated by A6_lookahead.py",
       r"\begin{table}[!htbp]\centering\footnotesize",
       r"\caption{Algorithmic look-ahead measured by impulse propagation through the frozen code and checkpoints "
       r"(50 frames = 1 s), and the earliest decision time of matched events (tIoU 0.3) if the offline pipeline ran on a "
       r"stream, ignoring compute time. Event times are relative to the annotated fall onset (start) or end; median [IQR].}",
       r"\label{tab:lookahead}", r"\setlength{\tabcolsep}{3pt}",
       r"\begin{tabular}{lr}", r"\toprule", r"Component & Future frames (s)\\", r"\midrule",
       f"EMA residual / frame difference & {res['preprocessing']['future_reach_frames']} (0.00)\\\\",
       f"Context descriptors (4-s future horizon) & {D_FUT} ({D_FUT/C.RATE:.2f})\\\\",
       f"Base network, radar input (RF {2*Lx+1} frames) & {Lx} ({Lx/C.RATE:.2f})\\\\",
       f"Context network, descriptor input & {Lc} ({Lc/C.RATE:.2f})\\\\",
       f"Context network, total & {L_ctx} ({L_ctx/C.RATE:.2f})\\\\",
       f"Deployed 400-frame window, first core frame & {int(round(S['block_latency_first_core_frame_s']*C.RATE))} ({S['block_latency_first_core_frame_s']:.2f})\\\\",
       r"\midrule", r"Event decision (all on-line delays $+\,L$) & Seconds\\", r"\midrule",
       f"Anchor alarm after fall onset (n={a['alarm_after_gt_start_s']['n']}) & {a['alarm_after_gt_start_s']['median']:.2f} "
       f"[{a['alarm_after_gt_start_s']['q25']:.2f}, {a['alarm_after_gt_start_s']['q75']:.2f}]\\\\",
       f"Proposal decision after fall onset (n={pr['alarm_after_gt_start_s']['n']}) & {pr['alarm_after_gt_start_s']['median']:.2f} "
       f"[{pr['alarm_after_gt_start_s']['q25']:.2f}, {pr['alarm_after_gt_start_s']['q75']:.2f}]\\\\",
       f"Interval final after fall end (all) & {al['final_after_gt_end_s']['median']:.2f} "
       f"[{al['final_after_gt_end_s']['q25']:.2f}, {al['final_after_gt_end_s']['q75']:.2f}]\\\\",
       r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
C.write_tex("A6_lookahead.tex", "\n".join(tex))
