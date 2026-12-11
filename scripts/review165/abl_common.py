"""Shared definitions for the paper-165 revision ablations.

Numerical core (EMA/difference features, context descriptors, CNN-TCN, context
branch, masked BCE, decoder) is copied from supplementary/training_steps/*.py so
that the "control" and "context" arms follow the original recipe. Additions:
ablation arms (descriptor masks, shuffled context, widened backbone, I/Q layouts),
a precomputed normalized cache, and DataLoader workers.

The training-window sampler draws from SeedSequence([seed, epoch, index]), so the
sampled windows do not depend on the number of DataLoader workers.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import lfilter

RATE_HZ = 50.0
EMA_TAU_S = 3.0
EMA_ALPHA = -np.expm1(-1.0 / (RATE_HZ * EMA_TAU_S))
CHUNK_FRAMES = 2048
IGNORE_MARGIN_S = 2.0
INPUT_FRAMES, CORE_FRAMES, CONTEXT = 400, 200, 100
SHUFFLE_BLOCK_FRAMES = 500          # 10 s blocks for the shuffled-context control
SHUFFLE_SEED = 165                  # fixed across training seeds

MODEL_CONFIG = {
    "input_frames": 400, "core_frames": 200, "context_frames_each_side": 100,
    "range_channels": [12, 24, 32], "pooled_range_bins": 4, "hidden_channels": 96,
    "temporal_dilations": [1, 2, 4, 8, 16], "dropout": 0.15,
    "initial_positive_probability": 0.1,
}
FIT_CONFIG = {
    "epochs": 30, "samples_per_epoch": 2048, "batch_size": 8,
    "learning_rate": 3e-4, "minimum_learning_rate": 3e-5, "warmup_epochs": 2,
    "weight_decay": 1e-4, "gradient_clip_norm": 5.0,
}
D08 = {"high_threshold": .35, "low_threshold": .20, "merge_gap_s": .20, "min_duration_s": .60,
       "score": "mean_probability_over_final_interval"}

# ---------------------------------------------------------------- arms / runs
# rep: concat = original [I|Q] axis of 368; iq4 = I and Q as channels (4 x 184);
# mag = |complex| of residual/difference (2 x 184).
# context: None | "full" | "shuffled" | mask name (columns zeroed after standardization)
ARMS = {
    "control":      {"rep": "concat", "context": None},
    "context":      {"rep": "concat", "context": "full"},
    "ctx_shuffled": {"rep": "concat", "context": "shuffled"},
    "wide_control": {"rep": "concat", "context": None, "hidden_channels": "match_context"},
    "ctx_noU":      {"rep": "concat", "context": "noU"},
    "ctx_past":     {"rep": "concat", "context": "past_only"},
    "ctx_h1":       {"rep": "concat", "context": "h1_only"},
    "ctx_noxradar": {"rep": "concat", "context": "no_cross_radar"},
    "ctl_iq4":      {"rep": "iq4", "context": None},
    "ctl_mag":      {"rep": "mag", "context": None},
}
SEEDS_MAIN = [2027, 3407]
SEEDS_EXTRA = [4242, 5151, 6060]
# Priority order: the most informative comparisons first.
RUNS = ([("control", s) for s in SEEDS_MAIN] + [("context", s) for s in SEEDS_MAIN]
        + [("ctx_noU", s) for s in SEEDS_MAIN] + [("ctx_past", s) for s in SEEDS_MAIN]
        + [("ctx_shuffled", s) for s in SEEDS_MAIN] + [("wide_control", s) for s in SEEDS_MAIN]
        + [("ctl_iq4", s) for s in SEEDS_MAIN] + [("ctl_mag", s) for s in SEEDS_MAIN]
        + [(a, s) for s in SEEDS_EXTRA for a in ("control", "context")]
        + [("ctx_h1", s) for s in SEEDS_MAIN] + [("ctx_noxradar", s) for s in SEEDS_MAIN])
assert len(RUNS) == 26 and len(set(RUNS)) == 26


def run_id(arm, seed):
    return f"{arm}_s{seed}"


def context_mask(names, kind):
    """1 = keep, 0 = zero the standardized column (its training mean)."""
    keep = np.ones(len(names), np.float32)
    for i, n in enumerate(names):
        if kind == "noU":
            drop = "profile_change" in n or "profile_variance" in n
        elif kind == "past_only":
            # anything computed from [t, t+h): future means, ratios, changes,
            # correlations over the combined interval, and future coverage
            drop = ("_future_" in n or "_motion_ratio" in n or "_profile_change" in n
                    or "_radar_correlation" in n or n.endswith("_coverage_1"))
        elif kind == "h1_only":
            drop = n.startswith("h2s_") or n.startswith("h4s_")
        elif kind == "no_cross_radar":
            drop = "radar_motion_share" in n or "radar_correlation" in n
        elif kind in ("full", "shuffled"):
            drop = False
        else:
            raise ValueError(kind)
        keep[i] = 0.0 if drop else 1.0
    return keep


def shuffle_permutation(n_frames, sid):
    """Deterministic permutation of 10 s blocks (same for every training seed)."""
    blocks = math.ceil(n_frames / SHUFFLE_BLOCK_FRAMES)
    rng = np.random.default_rng(np.random.SeedSequence([SHUFFLE_SEED, int(sid.split("_")[1]), sid.startswith("val")]))
    order = rng.permutation(blocks)
    index = np.concatenate([np.arange(b * SHUFFLE_BLOCK_FRAMES, min(n_frames, (b + 1) * SHUFFLE_BLOCK_FRAMES)) for b in order])
    assert len(index) == n_frames
    return index


# ---------------------------------------------------------------- features (verbatim)
def feature_chunk(raw, ema_state=None, previous_raw=None):
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 3 or x.shape[1] == 0 or x.shape[2] != 368:
        raise ValueError(f"bad chunk {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("CIR NaN/Inf")
    if ema_state is None:
        ema_state = (1.0 - EMA_ALPHA) * x[:, :1, :].astype(np.float64)
    background, next_state = lfilter([EMA_ALPHA], [1.0, -(1.0 - EMA_ALPHA)], x, axis=1, zi=ema_state)
    residual = (x - background).astype(np.float32)
    delta = np.empty_like(x)
    delta[:, 0, :] = 0 if previous_raw is None else x[:, 0, :] - previous_raw
    delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    block = np.stack([residual, delta], axis=2).transpose(1, 0, 2, 3)
    if not np.isfinite(block).all():
        raise ValueError("feature NaN/Inf")
    return block, next_state, x[:, -1, :].copy()


def frame_targets(n_frames, records):
    target = np.zeros(n_frames, dtype=np.int8)

    def bounds(start, end):
        left = max(0, min(n_frames, math.ceil(float(start) * RATE_HZ - 1e-7)))
        right = max(0, min(n_frames, math.ceil(float(end) * RATE_HZ - 1e-7)))
        return left, right

    for event in records:
        if event["ignore"]:
            left, right = bounds(event["t_start"] - IGNORE_MARGIN_S, event["t_end"] + IGNORE_MARGIN_S)
            target[left:right] = -1
    for event in records:
        if not event["ignore"]:
            left, right = bounds(event["t_start"], event["t_end"])
            target[left:right] = 1
    return target


def ctx_reduce(raw, features, rms):
    raw = np.asarray(raw, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    if raw.shape != (3, len(f), 368) or f.shape[1:] != (3, 2, 368):
        raise ValueError("Context input shape mismatch")
    scales = np.asarray(rms, dtype=np.float64)
    bands = raw.transpose(1, 0, 2).reshape(-1, 3, 4, 92).mean(-1)
    bands /= scales[None, :, 0, None]
    energy = ((f / scales[None, :, :, None]) ** 2).reshape(-1, 3, 2, 4, 92).mean(-1)
    if not np.isfinite(bands).all() or not np.isfinite(energy).all():
        raise ValueError("Nonfinite CIR/features")
    return bands, energy


def ctx_interval_mean(values, horizon, future=False):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    t = np.arange(n)
    left, right = (t, np.minimum(n, t + horizon)) if future else (np.maximum(0, t - horizon), t)
    prefix = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)], axis=0)
    count = right - left
    shape = (n,) + (1,) * (values.ndim - 1)
    mean = (prefix[right] - prefix[left]) / np.maximum(count, 1).reshape(shape)
    return mean, count / float(horizon)


def ctx_descriptors(raw_bands, energy, rate=50.0, horizons=(1, 2, 4)):
    raw_bands, energy = np.asarray(raw_bands, np.float64), np.asarray(energy, np.float64)
    n = len(energy)
    if n < 1 or raw_bands.shape != (n, 3, 4) or energy.shape != (n, 3, 2, 4):
        raise ValueError("Invalid reduced signal shapes")
    columns, names = [], []

    def add(label, values):
        value = np.asarray(values).reshape(n, -1)
        columns.append(value)
        names.extend([f"{label}_{i}" for i in range(value.shape[1])])

    add("instant_log_band_energy", np.log1p(energy))
    proportions = (energy + 1e-8) / (energy + 1e-8).sum(-1, keepdims=True)
    add("range_entropy", -(proportions * np.log(proportions)).sum(-1) / np.log(4))
    motion = energy[:, :, 1].mean(-1)
    add("radar_motion_share", (motion + 1e-8) / (motion + 1e-8).sum(-1, keepdims=True))
    log_motion = np.log1p(motion)
    for seconds in horizons:
        h = int(round(seconds * rate))
        prefix = f"h{seconds}s"
        past, cp = ctx_interval_mean(motion, h)
        future, cf = ctx_interval_mean(motion, h, True)
        add(prefix + "_past_motion", np.log1p(past))
        add(prefix + "_future_motion", np.log1p(future))
        add(prefix + "_motion_ratio", np.log((future + .01) / (past + .01)) * (cp > 0)[:, None])
        before, _ = ctx_interval_mean(raw_bands, h)
        after, _ = ctx_interval_mean(raw_bands, h, True)
        add(prefix + "_profile_change", np.arcsinh(after - before) * (cp > 0)[:, None, None])
        for is_future, mean, side in [(False, before, "past"), (True, after, "future")]:
            second, _ = ctx_interval_mean(raw_bands ** 2, h, is_future)
            add(prefix + "_" + side + "_profile_variance", np.log1p(np.maximum(0, second - mean ** 2).mean(-1)))
        mp, _ = ctx_interval_mean(log_motion, h)
        mf, _ = ctx_interval_mean(log_motion, h, True)
        vp, _ = ctx_interval_mean(log_motion ** 2, h)
        vf, _ = ctx_interval_mean(log_motion ** 2, h, True)
        total = np.maximum(cp + cf, 1e-12)[:, None]
        mean = (mp * cp[:, None] + mf * cf[:, None]) / total
        var = np.maximum(0, (vp * cp[:, None] + vf * cf[:, None]) / total - mean ** 2)
        correlations = []
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            pp, _ = ctx_interval_mean(log_motion[:, a] * log_motion[:, b], h)
            pf, _ = ctx_interval_mean(log_motion[:, a] * log_motion[:, b], h, True)
            covariance = (pp * cp + pf * cf) / total[:, 0] - mean[:, a] * mean[:, b]
            denom = np.sqrt(var[:, a] * var[:, b])
            correlations.append(np.clip(covariance / np.maximum(denom, 1e-8), -1, 1))
        add(prefix + "_radar_correlation", np.stack(correlations, axis=1))
        add(prefix + "_coverage", np.stack([cp, cf], axis=1))
    output = np.concatenate(columns, axis=1).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Invalid context descriptors")
    return output, names


def ctx_fit_scaler(arrays):
    count, mean, m2 = 0, None, None
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        local_mean, local_m2 = a.mean(0), ((a - a.mean(0)) ** 2).sum(0)
        if mean is None:
            count, mean, m2 = len(a), local_mean, local_m2
        else:
            delta = local_mean - mean
            total = count + len(a)
            m2 += local_m2 + delta ** 2 * count * len(a) / total
            mean += delta * len(a) / total
            count = total
    return {"mean": mean.tolist(), "std": np.maximum(np.sqrt(m2 / count), 1e-4).tolist(), "train_frames": count}


def ctx_standardize(values, scaler):
    return np.clip((values - np.asarray(scaler["mean"])) / np.asarray(scaler["std"]), -8, 8).astype(np.float32)


# ---------------------------------------------------------------- model (verbatim + rep/width options)
class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            ChannelLayerNorm(channels), nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GELU(), nn.Dropout(dropout),
            ChannelLayerNorm(channels), nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.layers(x)


class AblationNet(nn.Module):
    """FallTemporalNet / ContextFallNet with identical layer creation order."""

    def __init__(self, config):
        super().__init__()
        c1, c2, c3 = config["range_channels"]
        hidden = config["hidden_channels"]
        self.in_channels, self.bins = config.get("in_channels", 2), config.get("bins", 368)
        self.encoder = nn.Sequential(
            nn.Conv2d(self.in_channels, c1, (3, 9), stride=(1, 4), padding=(1, 4)), nn.GELU(),
            nn.Conv2d(c1, c2, (3, 7), stride=(1, 4), padding=(1, 3)), nn.GELU(),
            nn.Conv2d(c2, c3, (1, 5), stride=(1, 2), padding=(0, 2)), nn.GELU(),
            nn.AdaptiveAvgPool2d((None, config["pooled_range_bins"])))
        self.fusion = nn.Sequential(nn.Conv1d(3 * c3 * config["pooled_range_bins"], hidden, 1), nn.GELU())
        self.temporal = nn.Sequential(*[TemporalBlock(hidden, d, config["dropout"]) for d in config["temporal_dilations"]])
        self.head = nn.Sequential(ChannelLayerNorm(hidden), nn.Conv1d(hidden, 1, 1))
        p = config["initial_positive_probability"]
        nn.init.constant_(self.head[-1].bias, math.log(p / (1 - p)))
        self.use_context = bool(config.get("use_context", False))
        if self.use_context:
            width = config.get("context_width", 32)
            self.context_encoder = nn.Sequential(
                nn.Conv1d(config["context_features"], width, 1), nn.GELU(),
                TemporalBlock(width, 1, config["dropout"]), TemporalBlock(width, 2, config["dropout"]),
                ChannelLayerNorm(width), nn.Conv1d(width, hidden, 1))
            self.context_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, context=None):
        batch, radars, channels, frames, bins = x.shape
        if (radars, channels, bins) != (3, self.in_channels, self.bins):
            raise ValueError(f"Unexpected input {tuple(x.shape)}")
        encoded = self.encoder(x.reshape(batch * radars, channels, frames, bins))
        features = self.fusion(encoded.permute(0, 1, 3, 2).reshape(batch, -1, frames))
        if self.use_context:
            features = features + self.context_gain * self.context_encoder(context)
        return self.head(self.temporal(features)).squeeze(1)


def masked_core_bce(logits, targets):
    core_logits = logits[:, CONTEXT:CONTEXT + CORE_FRAMES]
    valid = targets >= 0
    values = F.binary_cross_entropy_with_logits(core_logits.float(), targets.clamp_min(0).float(), reduction="none")
    return (values * valid).sum() / valid.sum().clamp_min(1)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def model_config_for(arm, n_context_features=129):
    spec = ARMS[arm]
    cfg = dict(MODEL_CONFIG)
    cfg["in_channels"], cfg["bins"] = {"concat": (2, 368), "iq4": (4, 184), "mag": (2, 184)}[spec["rep"]]
    if spec["context"] is not None:
        cfg.update(use_context=True, context_features=n_context_features, context_width=32)
    if spec.get("hidden_channels") == "match_context":
        target = n_params(AblationNet({**MODEL_CONFIG, "use_context": True, "context_features": n_context_features}))
        cfg["hidden_channels"] = min(range(96, 140), key=lambda h: abs(n_params(AblationNet({**cfg, "hidden_channels": h})) - target))
    return cfg


# ---------------------------------------------------------------- decoder (verbatim)
def decode_probabilities(probability, stream_id, rate_hz, config):
    probability = np.asarray(probability, dtype=np.float64)
    low, high = float(config["low_threshold"]), float(config["high_threshold"])
    gap_s, min_s = float(config["merge_gap_s"]), float(config["min_duration_s"])
    edges = np.diff(np.r_[False, probability >= low, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    gap_frames = int(np.floor(gap_s * rate_hz + 1e-9))
    minimum_frames = max(1, int(np.ceil(min_s * rate_hz - 1e-9)))
    intervals = []
    for start, end in zip(starts, ends):
        start, end = int(start), int(end)
        if probability[start:end].max() < high:
            continue
        if intervals and start - intervals[-1][1] <= gap_frames:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    return [{"stream_id": str(stream_id), "t_start": s / rate_hz, "t_end": e / rate_hz,
             "score": float(probability[s:e].mean())} for s, e in intervals if e - s >= minimum_frames]


def official_order(report):
    score = report["ranking_score"]
    start, alarms = score["start_error_median_abs"], score["false_alarms_per_hour"]
    return (float(score["f1_mean"]), -float(start if start is not None else math.inf),
            -float(alarms if alarms is not None else math.inf))


def fit_learning_rate(epoch, config):
    if epoch <= config["warmup_epochs"]:
        return config["learning_rate"] * epoch / max(1, config["warmup_epochs"])
    progress = (epoch - config["warmup_epochs"] - 1) / max(1, config["epochs"] - config["warmup_epochs"] - 1)
    return config["minimum_learning_rate"] + 0.5 * (config["learning_rate"] - config["minimum_learning_rate"]) * (1 + math.cos(math.pi * progress))


def load_evaluator(data_root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("official_evaluator", Path(data_root) / "src/abc2027/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
