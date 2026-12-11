"""CPU re-implementation of the frozen raw-H5 inference (context_inference.ctx_predict_folder)
with per-stage timers and optional descriptor occlusion.  Run under WSL (~/abl_env) which
has h5py; reads the official streams and frozen checkpoints read-only."""
from __future__ import annotations

import json
import tempfile
import time
from collections import defaultdict

import h5py
import numpy as np
import torch

import common as C

sys_path = str(C.CKPT / "base_models")
import sys  # noqa: E402

sys.path.insert(0, sys_path)
import context_inference as CI  # noqa: E402

STREAM_DIR = C.DATA / "streams" / "val"


class Timers:
    def __init__(self):
        self.t = defaultdict(float)

    def add(self, key, dt):
        self.t[key] += dt


def load_bundle(which=range(6)):
    pipe_path = C.INPUTS.add(C.CKPT / "base_models" / "pipeline.json")
    pipeline = json.loads(pipe_path.read_text(encoding="utf-8"))
    assert pipeline["context_spec"] == CI.CTX_FEATURE_SPEC
    rms = np.asarray(pipeline["train_rms"], np.float64)
    nets = []
    for k in which:
        member = pipeline["members"][k]
        path = C.INPUTS.add(C.CKPT / "base_models" / member["checkpoint"])
        assert C.sha256(path) == member["sha256"]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["model_config"]
        assert (cfg["input_frames"], cfg["core_frames"], cfg["context_frames_each_side"]) == (400, 200, 100)
        net = CI.ContextFallNet(cfg)
        net.load_state_dict(ck["model_state"], strict=True)
        net.eval()
        assert CI.state_fingerprint(net) == member["model_sha256"]
        nets.append({"index": k, "net": net, "weight": float(member["weight"]), "use_context": bool(cfg.get("use_context")),
                     "config": cfg, "n_params": int(sum(p.numel() for p in net.parameters()))})
    CI.EMA_ALPHA = -np.expm1(-1.0 / (50 * pipeline["preprocess"]["ema_tau_s"]))
    return pipeline, rms, nets


def stream_features(sid, pipeline, rms, timers: Timers, workdir):
    path = C.INPUTS.add(STREAM_DIR / f"stream_{int(sid.split('_')[1]):02d}.h5")
    with h5py.File(path, "r") as h:
        n = h["cir"].shape[1]
        feats = np.lib.format.open_memmap(f"{workdir}/{sid}_features.npy", mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
        bands, energies = np.empty((n, 3, 4)), np.empty((n, 3, 2, 4))
        ema = prev = None
        for a in range(0, n, 4096):
            b = min(n, a + 4096)
            t0 = time.perf_counter(); raw = h["cir"][:, a:b]; timers.add("1_h5_read", time.perf_counter() - t0)
            t0 = time.perf_counter(); block, ema, prev = CI.feature_chunk(raw, ema, prev); feats[a:b] = block
            timers.add("2_ema_residual_and_difference", time.perf_counter() - t0)
            t0 = time.perf_counter(); bands[a:b], energies[a:b] = CI.ctx_reduce(raw, block, rms)
            timers.add("3_context_descriptors", time.perf_counter() - t0)
    t0 = time.perf_counter()
    desc, names = CI.ctx_descriptors(bands, energies, 50, pipeline["context_spec"]["horizons_s"])
    assert names == pipeline["context_names"]
    desc = CI.ctx_standardize(desc, pipeline["context_scaler"])
    timers.add("3_context_descriptors", time.perf_counter() - t0)
    return feats, desc, names


@torch.inference_mode()
def infer(feats, desc, rms, nets, timers: Timers, variants=None, batch_size=8):
    """variants: dict name -> list of descriptor column indices set to 0 (train mean) for
    the context networks; None => only the unmodified run.  Returns {variant: {member: p}}."""
    variants = variants or {"none": []}
    n = len(feats)
    out = {v: {d["index"]: np.full(n, np.nan, np.float32) for d in nets} for v in variants}
    starts = list(range(0, n, 200))
    r32 = rms.astype(np.float32)[None, :, :, None]
    for off in range(0, len(starts), batch_size):
        sel = starts[off:off + batch_size]
        t0 = time.perf_counter()
        xs, cs = [], []
        for s in sel:
            i0 = s - 100
            lo, hi = max(0, i0), min(n, i0 + 400)
            x = np.zeros((400, 3, 2, 368), np.float32)
            c = np.zeros((400, desc.shape[1]), np.float32)
            x[lo - i0:hi - i0] = np.arcsinh(feats[lo:hi] / r32)
            c[lo - i0:hi - i0] = desc[lo:hi]
            xs.append(x.transpose(1, 2, 0, 3)); cs.append(c.T)
        x = torch.from_numpy(np.stack(xs)); c0 = torch.from_numpy(np.stack(cs))
        timers.add("4_window_assembly", time.perf_counter() - t0)
        for v, cols in variants.items():
            c = c0
            if cols:
                c = c0.clone(); c[:, cols, :] = 0.0
            for d in nets:
                t0 = time.perf_counter()
                p = d["net"](x, c)[:, 100:300].float().sigmoid().numpy()
                timers.add(f"5_network_m{d['index']}" + ("" if v == "none" else f"_{v}"), time.perf_counter() - t0)
                for i, s in enumerate(sel):
                    L = min(200, n - s)
                    out[v][d["index"]][s:s + L] = p[i, :L]
    return out


def tmpdir():
    return tempfile.TemporaryDirectory(prefix="p165_wsl_")
