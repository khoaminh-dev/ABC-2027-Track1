from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.signal import lfilter
"""Label-free, fixed-time descriptors. No event/segment metadata is accepted."""
import gc


CTX_FEATURE_SPEC = {
    "version": "context_state_v1", "horizons_s": [1, 2, 4], "range_bands": 4,
    "past_interval": "[t-h,t)", "future_interval": "[t,t+h)",
    "edge_policy": "available samples only, explicit coverage fractions",
    "standardization": "population mean/std on train frames only; clip [-8,8]",
    "inputs": "published CIR, continuous EMA residual and frame difference only",
    "causal": False,
}


def ctx_reduce(raw, features, rms):
    """Reduce chunks to raw band means and normalized residual/difference energy."""
    raw = np.asarray(raw, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    if raw.shape != (3, len(f), 368) or f.shape[1:] != (3, 2, 368):
        raise ValueError("Context input shape mismatch")
    scales = np.asarray(rms, dtype=np.float64)
    if scales.shape != (3, 2) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid train RMS")
    # 368 = 4 x 92; preserve radar identity, do not permute sensors.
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
    """Returns (T,D), feature names; independent of labels and source joins."""
    raw_bands, energy = np.asarray(raw_bands, np.float64), np.asarray(energy, np.float64)
    n = len(energy)
    if n < 1 or raw_bands.shape != (n, 3, 4) or energy.shape != (n, 3, 2, 4):
        raise ValueError("Invalid reduced signal shapes")
    if not np.isfinite(raw_bands).all() or not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Invalid signal values")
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
        if h < 1:
            raise ValueError("Invalid horizon")
        prefix = f"h{seconds}s"
        past, cp = ctx_interval_mean(motion, h)
        future, cf = ctx_interval_mean(motion, h, True)
        add(prefix + "_past_motion", np.log1p(past))
        add(prefix + "_future_motion", np.log1p(future))
        add(prefix + "_motion_ratio", np.log((future + .01) / (past + .01)) * (cp > 0)[:, None])
        before, _ = ctx_interval_mean(raw_bands, h)
        after, _ = ctx_interval_mean(raw_bands, h, True)
        # Differences rather than absolute static room profiles.
        add(prefix + "_profile_change", np.arcsinh(after - before) * (cp > 0)[:, None, None])
        for is_future, mean, side in [(False, before, "past"), (True, after, "future")]:
            second, _ = ctx_interval_mean(raw_bands ** 2, h, is_future)
            add(prefix + "_" + side + "_profile_variance", np.log1p(np.maximum(0, second - mean ** 2).mean(-1)))
        # Correlations across radars in the available [t-h,t+h) neighborhood.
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
    """Caller must supply TRAIN arrays only; no label-dependent fitting."""
    count, mean, m2 = 0, None, None
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Invalid scaler input")
        local_mean, local_m2 = a.mean(0), ((a - a.mean(0)) ** 2).sum(0)
        if mean is None:
            count, mean, m2 = len(a), local_mean, local_m2
        else:
            delta = local_mean - mean
            total = count + len(a)
            m2 += local_m2 + delta ** 2 * count * len(a) / total
            mean += delta * len(a) / total
            count = total
    if count == 0:
        raise ValueError("No train data")
    return {"mean": mean.tolist(), "std": np.maximum(np.sqrt(m2 / count), 1e-4).tolist(), "train_frames": count}


def ctx_standardize(values, scaler):
    return np.clip((values - np.asarray(scaler["mean"])) / np.asarray(scaler["std"]), -8, 8).astype(np.float32)

class ChannelLayerNorm(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)

class TemporalBlock(nn.Module):

    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.layers = nn.Sequential(ChannelLayerNorm(channels), nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation), nn.GELU(), nn.Dropout(dropout), ChannelLayerNorm(channels), nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.layers(x)

class FallTemporalNet(nn.Module):

    def __init__(self, config):
        super().__init__()
        c1, c2, c3 = config['range_channels']
        hidden = config['hidden_channels']
        self.encoder = nn.Sequential(nn.Conv2d(2, c1, (3, 9), stride=(1, 4), padding=(1, 4)), nn.GELU(), nn.Conv2d(c1, c2, (3, 7), stride=(1, 4), padding=(1, 3)), nn.GELU(), nn.Conv2d(c2, c3, (1, 5), stride=(1, 2), padding=(0, 2)), nn.GELU(), nn.AdaptiveAvgPool2d((None, config['pooled_range_bins'])))
        self.fusion = nn.Sequential(nn.Conv1d(3 * c3 * config['pooled_range_bins'], hidden, 1), nn.GELU())
        self.temporal = nn.Sequential(*[TemporalBlock(hidden, dilation, config['dropout']) for dilation in config['temporal_dilations']])
        self.head = nn.Sequential(ChannelLayerNorm(hidden), nn.Conv1d(hidden, 1, 1))
        probability = config['initial_positive_probability']
        nn.init.constant_(self.head[-1].bias, math.log(probability / (1 - probability)))

    def forward(self, x):
        batch, radars, channels, frames, bins = x.shape
        if (radars, channels, bins) != (3, 2, 368):
            raise ValueError(f'Shape đầu vào không đúng: {tuple(x.shape)}')
        encoded = self.encoder(x.reshape(batch * radars, channels, frames, bins))
        fused = encoded.permute(0, 1, 3, 2).reshape(batch, -1, frames)
        return self.head(self.temporal(self.fusion(fused))).squeeze(1)

BaseFallTemporalNet = FallTemporalNet
class ContextFallNet(BaseFallTemporalNet):

    def __init__(self, config):
        super().__init__(config)
        self.use_context = bool(config.get('use_context', False))
        if self.use_context:
            width = config.get('context_width', 32)
            self.context_encoder = nn.Sequential(nn.Conv1d(config['context_features'], width, 1), nn.GELU(), TemporalBlock(width, 1, config['dropout']), TemporalBlock(width, 2, config['dropout']), ChannelLayerNorm(width), nn.Conv1d(width, config['hidden_channels'], 1))
            self.context_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, context=None):
        batch, radars, channels, frames, bins = x.shape
        if (radars, channels, bins) != (3, 2, 368):
            raise ValueError('Unexpected radar input')
        encoded = self.encoder(x.reshape(batch * radars, channels, frames, bins))
        features = self.fusion(encoded.permute(0, 1, 3, 2).reshape(batch, -1, frames))
        if self.use_context:
            if context is None or context.shape[0] != batch or context.shape[-1] != frames:
                raise ValueError('Missing/misaligned context')
            features = features + self.context_gain * self.context_encoder(context)
        return self.head(self.temporal(features)).squeeze(1)
def feature_chunk(raw, ema_state=None, previous_raw=None):
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 3 or x.shape[1] == 0 or (x.shape[2] != 368):
        raise ValueError(f'Shape chunk không hợp lệ: {x.shape}')
    if not np.isfinite(x).all():
        raise ValueError('CIR chứa NaN/Inf.')
    if ema_state is None:
        ema_state = (1.0 - EMA_ALPHA) * x[:, :1, :].astype(np.float64)
    background, next_state = lfilter([EMA_ALPHA], [1.0, -(1.0 - EMA_ALPHA)], x, axis=1, zi=ema_state)
    residual = (x - background).astype(np.float32)
    delta = np.empty_like(x)
    delta[:, 0, :] = 0 if previous_raw is None else x[:, 0, :] - previous_raw
    delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    block = np.stack([residual, delta], axis=2).transpose(1, 0, 2, 3)
    if not np.isfinite(block).all():
        raise ValueError('Tín hiệu sau tiền xử lý chứa NaN/Inf.')
    return (block, next_state, x[:, -1, :].copy())
def decode_probabilities(probability, stream_id, rate_hz, config):
    probability = np.asarray(probability, dtype=np.float64)
    if probability.ndim != 1 or not np.isfinite(probability).all():
        raise ValueError('Probability phải là vector hữu hạn.')
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError('Probability ngoài [0, 1].')
    low, high = (float(config['low_threshold']), float(config['high_threshold']))
    gap_s, min_s = (float(config['merge_gap_s']), float(config['min_duration_s']))
    if not np.isfinite([rate_hz, low, high, gap_s, min_s]).all():
        raise ValueError('Cấu hình decoder không hữu hạn.')
    if rate_hz <= 0 or not 0 < low <= high <= 1 or gap_s < 0 or (min_s < 0):
        raise ValueError('Cấu hình decoder không hợp lệ.')
    if config.get('score') != 'mean_probability_over_final_interval':
        raise ValueError('Cách tính score không được hỗ trợ.')
    edges = np.diff(np.r_[False, probability >= low, False].astype(np.int8))
    starts, ends = (np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    gap_frames = int(np.floor(gap_s * rate_hz + 1e-09))
    minimum_frames = max(1, int(np.ceil(min_s * rate_hz - 1e-09)))
    intervals = []
    for start, end in zip(starts, ends):
        start, end = (int(start), int(end))
        if probability[start:end].max() < high:
            continue
        if intervals and start - intervals[-1][1] <= gap_frames:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    return [{'stream_id': str(stream_id), 't_start': start / rate_hz, 't_end': end / rate_hz, 'score': float(probability[start:end].mean())} for start, end in intervals if end - start >= minimum_frames]

def state_fingerprint(network):
    digest = hashlib.sha256()
    for name, tensor in network.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
def ign_file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()
def ctx_load_bundle(bundle_dir, device=None):
    """Load ONLY a trusted local/Drive bundle; no training, labels or scaler fitting."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest = json.loads((bundle_dir / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name, digest in manifest['sha256'].items():
        path = (bundle_dir / name).resolve()
        if not path.is_relative_to(bundle_dir) or not path.is_file() or ign_file_sha(path) != digest:
            raise IOError(f'Bundle checksum mismatch: {name}')
    pipeline = json.loads((bundle_dir / 'pipeline.json').read_text(encoding='utf-8'))
    if pipeline['version'] != 'context_state_bundle_v1' or pipeline['context_spec'] != CTX_FEATURE_SPEC:
        raise ValueError('Unsupported pipeline/features version')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    rms = np.asarray(pipeline['train_rms'], np.float64)
    if rms.shape != (3, 2) or not np.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError('Invalid saved train RMS')
    if pipeline['preprocess']['rate_hz'] != 50 or pipeline['preprocess']['ema_tau_s'] != 3:
        raise ValueError('Unsupported preprocessing')
    networks = []
    for member in pipeline['members']:
        path = (bundle_dir / member['checkpoint']).resolve()
        if not path.is_relative_to(bundle_dir) or ign_file_sha(path) != member['sha256']:
            raise ValueError('Member checksum mismatch')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        np.testing.assert_allclose(checkpoint['train_rms'], rms, rtol=1e-12, atol=0)
        config = checkpoint['model_config']
        if (config['input_frames'], config['core_frames'], config['context_frames_each_side']) != (400, 200, 100):
            raise ValueError('Unsupported inference window')
        if config.get('use_context') and checkpoint['context_scaler'] != pipeline['context_scaler']:
            raise ValueError('Context scaler mismatch')
        network = ContextFallNet(config).to(device)
        network.load_state_dict(checkpoint['model_state'], strict=True)
        network.eval()
        if state_fingerprint(network) != member['model_sha256']:
            raise ValueError('Member weights mismatch')
        networks.append((network, float(member['weight'])))
    if not networks or min((w for _, w in networks)) < 0 or (not np.isclose(sum((w for _, w in networks)), 1)):
        raise ValueError('Invalid pipeline weights')
    return {'directory': bundle_dir, 'pipeline': pipeline, 'networks': networks, 'device': device, 'rms': rms}

@torch.inference_mode()
def ctx_predict_folder(bundle, stream_folder, output_csv, batch_size=8):
    """No GT/composition arguments. CSV identifiers follow the folder split name."""
    global EMA_ALPHA
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    stream_folder, output_csv = (Path(stream_folder), Path(output_csv))
    if output_csv.exists():
        raise FileExistsError(f'Refusing to overwrite: {output_csv}')
    paths = sorted(stream_folder.glob('stream_*.h5'))
    if not paths or stream_folder.name not in {'train', 'val', 'test'}:
        raise ValueError('Use published streams/train, streams/val or streams/test folder')
    pipeline, device, rms = (bundle['pipeline'], bundle['device'], bundle['rms'])
    EMA_ALPHA = -np.expm1(-1.0 / (50 * pipeline['preprocess']['ema_tau_s']))
    spec = importlib.util.spec_from_file_location('context_bundle_evaluator', bundle['directory'] / 'evaluate.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    predictions, durations, all_probabilities = ([], {}, {})
    seen_ids = set()
    for path in paths:
        suffix = path.stem.removeprefix('stream_')
        if not suffix.isdigit():
            raise ValueError(f'Invalid stream name: {path.name}')
        sid = f'{stream_folder.name}_{int(suffix):02d}'
        if sid in seen_ids:
            raise ValueError('Duplicate stream identifiers')
        seen_ids.add(sid)
        with h5py.File(path, 'r') as handle, tempfile.TemporaryDirectory(prefix='abc_context_infer_') as temporary:
            shape = handle['cir'].shape
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or (shape[1] < 1):
                raise ValueError(f'Invalid CIR schema: {sid}')
            n = shape[1]
            if np.asarray(handle['radar_serials']).reshape(-1).tolist() != [29171, 29444, 30722]:
                raise ValueError('Radar order mismatch')
            timestamps = np.asarray(handle['t'], np.float64).reshape(-1)
            if timestamps.shape != (n,) or not np.isfinite(timestamps).all() or (not np.allclose(timestamps, np.arange(n) / 50, rtol=0, atol=1e-05)):
                raise ValueError('Expected published 50 Hz relative timestamp grid')
            file = Path(temporary) / 'features.npy'
            features = np.lib.format.open_memmap(file, mode='w+', dtype=np.float32, shape=(n, 3, 2, 368))
            bands, energies = (np.empty((n, 3, 4), np.float64), np.empty((n, 3, 2, 4), np.float64))
            ema = previous = None
            for start in range(0, n, 4096):
                stop = min(n, start + 4096)
                raw = handle['cir'][:, start:stop]
                block, ema, previous = feature_chunk(raw, ema, previous)
                features[start:stop] = block
                bands[start:stop], energies[start:stop] = ctx_reduce(raw, block, rms)
            descriptors, names = ctx_descriptors(bands, energies, 50, pipeline['context_spec']['horizons_s'])
            if names != pipeline['context_names']:
                raise ValueError('Context feature order mismatch')
            descriptors = ctx_standardize(descriptors, pipeline['context_scaler'])
            del bands, energies
            probabilities = np.full(n, np.nan, np.float32)
            coverage = np.zeros(n, np.uint8)
            starts = list(range(0, n, 200))
            for offset in range(0, len(starts), batch_size):
                selected = starts[offset:offset + batch_size]
                xs, cs = ([], [])
                for start in selected:
                    input_start = start - 100
                    left, right = (max(0, input_start), min(n, input_start + 400))
                    x = np.zeros((400, 3, 2, 368), np.float32)
                    c = np.zeros((400, descriptors.shape[1]), np.float32)
                    x[left - input_start:right - input_start] = np.arcsinh(features[left:right] / rms.astype(np.float32)[None, :, :, None])
                    c[left - input_start:right - input_start] = descriptors[left:right]
                    xs.append(x.transpose(1, 2, 0, 3))
                    cs.append(c.T)
                x = torch.from_numpy(np.stack(xs)).to(device)
                c = torch.from_numpy(np.stack(cs)).to(device)
                total = np.zeros((len(selected), 200), np.float64)
                for network, weight in bundle['networks']:
                    total += weight * network(x, c)[:, 100:300].float().sigmoid().cpu().numpy().astype(np.float64)
                for i, start in enumerate(selected):
                    length = min(200, n - start)
                    probabilities[start:start + length] = total[i, :length].astype(np.float32)
                    coverage[start:start + length] += 1
                del x, c
            features.flush()
            features._mmap.close()
        if not (coverage == 1).all() or not np.isfinite(probabilities).all():
            raise ValueError('Incomplete inference coverage')
        durations[sid] = n / 50
        all_probabilities[sid] = probabilities
        predictions.extend(decode_probabilities(probabilities, sid, 50, pipeline['decoder']))
        print(f"{sid}: {n:,} frames | {sum((p['stream_id'] == sid for p in predictions))} events")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pending = output_csv.with_suffix('.pending.csv')
    pd.DataFrame(predictions, columns=['stream_id', 't_start', 't_end', 'score']).to_csv(pending, index=False, float_format='%.10f')
    evaluator.validate_predictions(pending, durations)
    pending.replace(output_csv)
    np.savez_compressed(output_csv.with_suffix('.probabilities.npz'), **all_probabilities)
    print('CSV hợp lệ (chưa gửi BTC):', output_csv)
    return all_probabilities

"""Label-free event fusion. No GT, fall type or source metadata is accepted."""
EF_DECODERS = {
    "D08": {"high_threshold": .35, "low_threshold": .2, "merge_gap_s": .2, "min_duration_s": .6,
            "score": "mean_probability_over_final_interval"},
    "E35": {"high_threshold": .8, "low_threshold": .3, "merge_gap_s": .4, "min_duration_s": .2,
            "score": "mean_probability_over_final_interval"},
}
EF_DECISION_COLUMNS = ["candidate", "stream_id", "proposal_index", "t_start", "t_end", "duration_s",
    "raw_context_score", "ranking_score", "decision", "anchor_overlap", "gate_pass",
    "member0_pmax", "member1_pmax", "member0_fraction_strong", "member1_fraction_strong",
    "member0_fraction_moderate", "member1_fraction_moderate"]


def ef_apply_selected(families, context_members, selected, rate=50.):
    """Deployment postprocessor: accepts probabilities only, never labels."""
    ef_validate_inputs(families, context_members)
    if rate != 50.:
        raise ValueError("Expected 50 Hz")
    controls = {"old__E35": ("old", "E35"), "context__D08": ("context", "D08"), "blend__E35": ("blend", "E35")}
    if selected in controls:
        family, decoder = controls[selected]
        return [e for sid, p in sorted(families[family].items())
                for e in decode_probabilities(p, sid, rate, EF_DECODERS[decoder])], []
    plan = [policy for policy in ef_plan() if policy["id"] == selected]
    if len(plan) != 1:
        raise ValueError("Unknown selected candidate")
    return ef_predictions(families, context_members, plan[0], rate)


def ef_plan():
    return [{"id": f"{anchor}_rescue_{gate}", "anchor": anchor, "gate": gate,
             "strong_threshold": .8, "moderate_threshold": .35, "min_member_fraction": .2,
             "overlap_rule": "reject_any_positive_overlap_with_anchor_or_accepted_context",
             "anchor_decoder": "E35", "context_decoder": "D08", "score_rule": "anchor_rank_above_context"}
            for anchor in ["old", "blend"] for gate in ["none", "single_strong", "dual_moderate"]]


def ef_validate_inputs(families, context_members):
    if set(families) != {"old", "context", "blend"} or len(context_members) != 2:
        raise ValueError("Expected old/context/blend and exactly two context members")
    keys = set(families["old"])
    if not keys or any(set(p) != keys for p in list(families.values()) + list(context_members)):
        raise ValueError("Probability stream keys mismatch")
    for sid in keys:
        n = len(families["old"][sid])
        for p in list(families.values()) + list(context_members):
            a = np.asarray(p[sid])
            if n < 1 or a.shape != (n,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
                raise ValueError("Invalid probability array")


def ef_predictions(families, context_members, policy, rate=50.):
    ef_validate_inputs(families, context_members)
    if policy not in ef_plan():
        raise ValueError("Policy is not in the locked plan")
    if rate != 50.:
        raise ValueError("Expected 50 Hz")
    predictions, decisions = [], []
    for sid in sorted(families["old"]):
        anchor = decode_probabilities(families[policy["anchor"]][sid], sid, rate, EF_DECODERS["E35"])
        proposals = decode_probabilities(families["context"][sid], sid, rate, EF_DECODERS["D08"])
        # Distinct ranking scores preserve the original stable descending order,
        # including ties, and always outrank new context events. NOT calibrated p.
        order = sorted(range(len(anchor)), key=lambda i: anchor[i]["score"], reverse=True)
        rank_score = {idx: .5 + .5 * (len(anchor) - rank) / (len(anchor) + 1) for rank, idx in enumerate(order)}
        for i, event in enumerate(anchor):
            predictions.append({**event, "score": rank_score[i]})
        accepted = []
        for proposal_index in sorted(range(len(proposals)), key=lambda i: proposals[i]["score"], reverse=True):
            event = proposals[proposal_index]
            a = max(0, math.ceil(event["t_start"] * rate - 1e-7))
            b = min(len(families["context"][sid]), math.ceil(event["t_end"] * rate - 1e-7))
            if b <= a:
                raise ValueError("Empty proposal interval")
            max_p = [float(p[sid][a:b].max()) for p in context_members]
            strong = [float((p[sid][a:b] >= policy["strong_threshold"]).mean()) for p in context_members]
            moderate = [float((p[sid][a:b] >= policy["moderate_threshold"]).mean()) for p in context_members]
            overlap_anchor = any(min(event["t_end"], q["t_end"]) > max(event["t_start"], q["t_start"]) for q in anchor)
            overlap_added = any(min(event["t_end"], q["t_end"]) > max(event["t_start"], q["t_start"]) for q in accepted)
            gate_pass = (policy["gate"] == "none" or
                         policy["gate"] == "single_strong" and max(strong) >= policy["min_member_fraction"] or
                         policy["gate"] == "dual_moderate" and min(moderate) >= policy["min_member_fraction"])
            reason = "anchor_overlap" if overlap_anchor else "added_context_overlap" if overlap_added else "support_gate_failed" if not gate_pass else "accepted"
            decision = {"candidate": policy["id"], "stream_id": sid, "proposal_index": proposal_index,
                        "t_start": event["t_start"], "t_end": event["t_end"], "duration_s": event["t_end"] - event["t_start"],
                        "raw_context_score": event["score"], "ranking_score": .49 * event["score"], "decision": reason,
                        "anchor_overlap": overlap_anchor, "gate_pass": bool(gate_pass),
                        "member0_pmax": max_p[0], "member1_pmax": max_p[1],
                        "member0_fraction_strong": strong[0], "member1_fraction_strong": strong[1],
                        "member0_fraction_moderate": moderate[0], "member1_fraction_moderate": moderate[1]}
            decisions.append(decision)
            if reason == "accepted":
                accepted.append(event)
                predictions.append({**event, "score": decision["ranking_score"]})
    return predictions, decisions


def ef_official_order(report):
    r = report["ranking_score"]
    return (r["f1_mean"], -float(r["start_error_median_abs"] if r["start_error_median_abs"] is not None else math.inf),
            -float(r["false_alarms_per_hour"] if r["false_alarms_per_hour"] is not None else math.inf))


def ef_gt_status(predictions, ground, durations, evaluator):
    rows, boundary_rows = [], []
    for sid in sorted(durations):
        gt = [g for g in ground if g["stream_id"] == sid]
        pred = [p for p in predictions if p["stream_id"] == sid]
        for theta in [.1, .3, .5, .7]:
            matched = evaluator._match_stream(gt, pred, theta)
            pairs = {j: (i, tiou) for i, j, tiou in matched["pairs"]}
            for j, g in enumerate(matched["scored"]):
                p = matched["predictions"][pairs[j][0]] if j in pairs else None
                rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"], "tp": int(j in pairs)})
                if p is not None:
                    boundary_rows.append({"stream_id": sid, "tiou": theta, "t_start": g["t_start"], "t_end": g["t_end"],
                                          "pred_start": p["t_start"], "pred_end": p["t_end"], "matched_tiou": pairs[j][1]})
    return rows, boundary_rows

@torch.inference_mode()
def sub_infer_folder(bundle, stream_folder, output_csv, batch_size=8, stream_paths=None):
    """Raw-H5 inference for the complete six-member event-rescue pipeline; no GT input."""
    global EMA_ALPHA
    stream_folder, output_csv = Path(stream_folder), Path(output_csv)
    if batch_size < 1 or output_csv.exists():
        raise ValueError("batch_size must be positive and output CSV must not exist")
    paths = sorted(stream_paths) if stream_paths is not None else sorted(stream_folder.glob("stream_*.h5"))
    if not paths or stream_folder.name not in {"train", "val", "test"}:
        raise ValueError("Use published streams/train, streams/val or streams/test")
    pipeline, device, rms = bundle["pipeline"], bundle["device"], bundle["rms"]
    networks = bundle["networks"]
    old_indexes = [i for i, (network, _weight) in enumerate(networks) if not network.use_context]
    context_indexes = [i for i, (network, _weight) in enumerate(networks) if network.use_context]
    if len(old_indexes) != 4 or len(context_indexes) != 2:
        raise ValueError("Expected four old and two context members")
    EMA_ALPHA = -np.expm1(-1.0 / (50 * pipeline["preprocess"]["ema_tau_s"]))
    spec = importlib.util.spec_from_file_location("latest_evaluator", bundle["directory"] / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluator)
    per_member = [dict() for _ in networks]
    durations = {}
    for path in paths:
        suffix = path.stem.removeprefix("stream_")
        if not suffix.isdigit():
            raise ValueError(f"Invalid stream name: {path.name}")
        sid = f"{stream_folder.name}_{int(suffix):02d}"
        with h5py.File(path, "r") as handle, tempfile.TemporaryDirectory(prefix="latest083_") as temporary:
            shape = handle["cir"].shape
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1:
                raise ValueError(f"Invalid CIR schema: {sid}")
            n = int(shape[1])
            if np.asarray(handle["radar_serials"]).reshape(-1).tolist() != [29171, 29444, 30722]:
                raise ValueError("Radar order mismatch")
            timestamps = np.asarray(handle["t"], np.float64).reshape(-1)
            if timestamps.shape != (n,) or not np.allclose(timestamps, np.arange(n)/50, rtol=0, atol=1e-5):
                raise ValueError("Expected 50 Hz relative timestamps")
            feature_path = Path(temporary) / "features.npy"
            features = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32, shape=(n, 3, 2, 368))
            bands, energies = np.empty((n, 3, 4), np.float64), np.empty((n, 3, 2, 4), np.float64)
            ema = previous = None
            for start in range(0, n, 4096):
                stop = min(n, start + 4096)
                raw = handle["cir"][:, start:stop]
                if not np.isfinite(raw).all():
                    raise ValueError(f"Nonfinite CIR: {sid}, frame {start}")
                block, ema, previous = feature_chunk(raw, ema, previous)
                features[start:stop] = block
                bands[start:stop], energies[start:stop] = ctx_reduce(raw, block, rms)
            descriptors, names = ctx_descriptors(bands, energies, 50, pipeline["context_spec"]["horizons_s"])
            if names != pipeline["context_names"]:
                raise ValueError("Context feature order mismatch")
            descriptors = ctx_standardize(descriptors, pipeline["context_scaler"])
            member_stream = [np.full(n, np.nan, np.float32) for _ in networks]
            coverage = np.zeros(n, np.uint8)
            starts = list(range(0, n, 200))
            for offset in range(0, len(starts), batch_size):
                selected = starts[offset:offset+batch_size]
                if offset == 0 or (offset // batch_size) % 40 == 0:
                    print(f"{sid}: batch {offset // batch_size + 1}/{math.ceil(len(starts)/batch_size)} (6 models)", flush=True)
                xs, cs = [], []
                for core_start in selected:
                    input_start = core_start - 100
                    left, right = max(0, input_start), min(n, input_start + 400)
                    x = np.zeros((400, 3, 2, 368), np.float32)
                    c = np.zeros((400, descriptors.shape[1]), np.float32)
                    x[left-input_start:right-input_start] = np.arcsinh(features[left:right] / rms.astype(np.float32)[None,:,:,None])
                    c[left-input_start:right-input_start] = descriptors[left:right]
                    xs.append(x.transpose(1,2,0,3)); cs.append(c.T)
                x = torch.from_numpy(np.stack(xs)).to(device)
                c = torch.from_numpy(np.stack(cs)).to(device)
                outputs = [network(x, c)[:,100:300].float().sigmoid().cpu().numpy() for network, _ in networks]
                for batch_index, core_start in enumerate(selected):
                    length = min(200, n-core_start)
                    for member_index, values in enumerate(outputs):
                        member_stream[member_index][core_start:core_start+length] = values[batch_index,:length]
                    coverage[core_start:core_start+length] += 1
                del x, c, outputs
            features.flush(); features._mmap.close()
        if not (coverage == 1).all() or any(not np.isfinite(p).all() for p in member_stream):
            raise ValueError("Incomplete inference coverage")
        durations[sid] = n / 50
        for i, probability in enumerate(member_stream):
            per_member[i][sid] = probability
        print(f"{sid}: {n:,} frames | six-member inference PASS")
    def average(indexes, weights):
        return {sid: sum(w*per_member[i][sid].astype(np.float64) for i, w in zip(indexes, weights)).astype(np.float32)
                for sid in sorted(durations)}
    families = {"old": average(old_indexes, [.25]*4), "context": average(context_indexes, [.5]*2),
                "blend": average(range(6), [w for _network, w in networks])}
    context_members = [per_member[i] for i in context_indexes]
    predictions, decisions = ef_apply_selected(families, context_members, pipeline["event_fusion"]["candidate"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pending = output_csv.with_suffix(".pending.csv")
    pd.DataFrame(predictions, columns=["stream_id","t_start","t_end","score"]).to_csv(pending, index=False)
    evaluator.validate_predictions(pending, durations); pending.replace(output_csv)
    np.savez_compressed(output_csv.with_suffix(".probabilities.npz"),
                        **{f"{family}__{sid}": p for family, values in families.items() for sid, p in values.items()})
    print("CSV hợp lệ; chưa tự gửi submission:", output_csv)
    return families, context_members, predictions, decisions, per_member

"""Submission-only IO, integrity, resume and validation. No training or tuning."""
import os
import re
import stat
import shutil
import zipfile
import platform
from pathlib import PurePosixPath

SUB_COLUMNS = ["stream_id", "t_start", "t_end", "score"]
SUB_CANDIDATE = "blend_rescue_dual_moderate"


def sub_json(value, path):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def sub_verify_manifest(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("sha256"):
        raise ValueError("Empty artifact manifest")
    for name, digest in manifest["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or ign_file_sha(path) != digest:
            raise ValueError(f"Artifact missing/changed: {name}")
    return manifest


def sub_load(root, device):
    root = Path(root)
    manifest = sub_verify_manifest(root)
    required = {"selected_policy.json", "validation_predictions.csv", "evaluate.py",
                "base_models/pipeline.json", "base_models/artifact_manifest.json", "export_verification.json"}
    if not required.issubset(manifest["sha256"]):
        raise ValueError("Incomplete event-fusion bundle")
    rule = json.loads((root / "selected_policy.json").read_text(encoding="utf-8"))
    verification = json.loads((root / "export_verification.json").read_text(encoding="utf-8"))
    expected_policy = next(p for p in ef_plan() if p["id"] == SUB_CANDIDATE)
    if (rule["version"] != "event_fusion_rescue_v1" or rule["candidate"] != SUB_CANDIDATE
            or rule["policy"] != expected_policy or verification["status"] != "PASS"
            or abs(rule["report"]["ranking_score"]["f1_mean"] - 0.8320413436692506) > 1e-7):
        raise ValueError("Not the historical selected 0.83204 bundle; no automatic fallback")
    bundle = ctx_load_bundle(root / "base_models", device)
    if ign_file_sha(root / "evaluate.py") != ign_file_sha(root / "base_models/evaluate.py"):
        raise ValueError("Evaluator copies differ")
    kinds = [net.use_context for net, _ in bundle["networks"]]
    if len(kinds) != 6 or sum(kinds) != 2:
        raise ValueError("Expected four old + two context models")
    for (net, weight), member in zip(bundle["networks"], bundle["pipeline"]["members"]):
        if weight != (.125 if net.use_context else .1875):
            raise ValueError("Unexpected blend weight")
        if "base_models/" + member["checkpoint"] not in manifest["sha256"]:
            raise ValueError("Unsealed checkpoint")
    # In-memory only: never modify the original bundle or its pipeline.json.
    bundle["pipeline"] = copy.deepcopy(bundle["pipeline"])
    bundle["pipeline"]["event_fusion"] = rule
    spec = importlib.util.spec_from_file_location("submission_official", root / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    return bundle, rule, evaluator


def sub_schema(path):
    with h5py.File(path, "r") as handle:
        # Only embedded datasets; never follow external HDF5 links/storage.
        for key in ["cir", "t", "radar_serials"]:
            if not isinstance(handle.get(key, getlink=True), h5py.HardLink):
                raise ValueError(f"Missing/external HDF5 dataset: {key}")
            if not isinstance(handle[key], h5py.Dataset) or handle[key].is_virtual or handle[key].external:
                raise ValueError("Unsupported HDF5 storage")
        shape = handle["cir"].shape
        if len(shape) != 3 or shape[0] != 3 or shape[2] != 368 or shape[1] < 1 or handle["cir"].dtype != np.dtype("float32"):
            raise ValueError(f"Invalid CIR shape/dtype: {path}")
        n = int(shape[1])
        if np.asarray(handle["radar_serials"]).reshape(-1).tolist() != [29171, 29444, 30722]:
            raise ValueError("Radar order mismatch")
        t = np.asarray(handle["t"], np.float64).reshape(-1)
        if t.shape != (n,) or not np.allclose(t, np.arange(n)/50, rtol=0, atol=1e-5):
            raise ValueError("Invalid 50 Hz grid")
    return n


def sub_find_zip(project, data_root, explicit=None):
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = set()
    for parent in [Path(data_root), Path(project)]:
        for folder in [parent, parent / "streams", parent / "stream"]:
            p = folder / "abc2027_uwb_test_v1.zip"
            if p.is_file():
                candidates.add(p.resolve())
    if len(candidates) != 1:
        raise FileNotFoundError(f"Cần đặt ZIP_PATH chính xác trong cell 1. Tìm thấy: {sorted(map(str, candidates))}")
    return candidates.pop()


def sub_extract(archive, cache_root):
    """Extract only five official H5s. ZIP digest is integrity, not activity matching."""
    archive, cache_root = Path(archive), Path(cache_root)
    print("Kiểm tra ZIP và chuẩn bị giải nén…", flush=True)
    digest = ign_file_sha(archive)
    root = cache_root / digest
    target = root / "test"
    target.mkdir(parents=True, exist_ok=True)
    done = root / "extraction.json"
    expected = {f"stream_{i:02d}.h5" for i in range(5)}
    with zipfile.ZipFile(archive) as z:
        entries = {}
        for entry in z.infolist():
            name = PurePosixPath(entry.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or ":" in str(name) or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1:
                raise ValueError(f"Unsafe ZIP entry: {entry.filename}")
            if entry.is_dir():
                continue
            if name.suffix.lower() == ".h5":
                if name.name not in expected or name.name in entries:
                    raise ValueError(f"Unexpected/duplicate H5: {entry.filename}")
                entries[name.name] = entry
        if set(entries) != expected:
            raise ValueError(f"ZIP must contain exactly five stream_00…04.h5: {sorted(entries)}")
        if done.exists():
            saved = json.loads(done.read_text(encoding="utf-8"))
            if saved["zip_sha256"] != digest or set(saved["files"]) != expected:
                raise ValueError("Invalid extraction manifest")
            for name, info in saved["files"].items():
                if ign_file_sha(target / name) != info["sha256"] or sub_schema(target / name) != info["frames"]:
                    raise ValueError("Extracted data changed; do not reuse")
            print("Đã có 5 H5 hợp lệ trên Drive; không giải nén lại.")
            return target, saved
        required = sum(e.file_size for e in entries.values())
        if shutil.disk_usage(root).free < required + 1024**3:
            raise OSError("Không đủ chỗ giải nén (cần thêm 1 GiB dự phòng)")
        records = {}
        for name, entry in sorted(entries.items()):
            final = target / name
            marker = root / (name + ".json")
            if final.exists():
                if not marker.exists():
                    raise FileExistsError(f"Unverified file at {final}; use a different EXTRACT_ROOT")
                record = json.loads(marker.read_text(encoding="utf-8"))
                if (record["zip_sha256"] != digest or record["file"]["zip_member"] != entry.filename
                        or final.stat().st_size != entry.file_size
                        or ign_file_sha(final) != record["file"]["sha256"]
                        or sub_schema(final) != record["file"]["frames"]):
                    raise ValueError(f"Incomplete extraction checksum mismatch: {name}")
                records[name] = record["file"]
                print(f"Giữ H5 đã giải nén hợp lệ: {name}", flush=True)
                continue
            pending = final.with_suffix(".h5.pending")
            print(f"Giải nén {name}: {entry.file_size / 1024**3:.2f} GiB", flush=True)
            with z.open(entry) as source, pending.open("wb") as out:
                shutil.copyfileobj(source, out, length=8*1024**2)  # ZIP CRC checked on EOF
            if pending.stat().st_size != entry.file_size:
                raise IOError("ZIP size mismatch")
            frames = sub_schema(pending)
            file_hash = ign_file_sha(pending)
            record = {"frames": frames, "sha256": file_hash, "zip_member": entry.filename}
            sub_json({"zip_sha256": digest, "file": record}, marker)
            pending.replace(final)
            records[name] = record
        saved = {"zip_sha256": digest, "files": records}
        sub_json(saved, done)
    return target, saved


def sub_predict_resume(bundle, paths, destination, contract):
    """Only reuses this stream's result with the identical file/model/code/runtime contract."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    all_members = [dict() for _ in range(6)]
    durations, frames_rows = {}, []
    for path in paths:
        path = Path(path)
        sid = f"{path.parent.name}_{int(path.stem.split('_')[1]):02d}"
        n = sub_schema(path)
        identity = {"contract": contract, "input_sha256": ign_file_sha(path), "frames": n, "sid": sid}
        complete = destination / (sid + ".json")
        probs = destination / (sid + ".members.npz")
        if complete.exists():
            saved = json.loads(complete.read_text(encoding="utf-8"))
            if saved["identity"] != identity or ign_file_sha(probs) != saved["probabilities_sha256"]:
                raise ValueError(f"Resume mismatch: {sid}; use a new RUN_TAG")
            with np.load(probs, allow_pickle=False) as data:
                values = [data[f"member_{i}"] for i in range(6)]
            print(f"{sid}: dùng lại inference đã kiểm tra trên Drive", flush=True)
        else:
            # Incomplete intermediate CSVs never replace a previous completed result.
            with tempfile.TemporaryDirectory(prefix="submission_csv_") as tmp:
                _, _, _, _, per_member = sub_infer_folder(bundle, path.parent, Path(tmp) / "events.csv", 8, [path])
                values = [p[sid] for p in per_member]
            pending = probs.with_suffix(".pending.npz")
            np.savez_compressed(pending, **{f"member_{i}": p for i, p in enumerate(values)})
            pending.replace(probs)
            sub_json({"identity": identity, "probabilities_sha256": ign_file_sha(probs), "coverage_exactly_once": True}, complete)
        for i, value in enumerate(values):
            if value.shape != (n,) or not np.isfinite(value).all() or ((value < 0) | (value > 1)).any():
                raise ValueError("Invalid saved member probabilities")
            all_members[i][sid] = value
        durations[sid] = n / 50
        frames_rows.append({"stream_id": sid, "frames": n, "hours": n/50/3600})
    return all_members, durations, frames_rows


def sub_fuse(bundle, per_member):
    old = [i for i, (m, _) in enumerate(bundle["networks"]) if not m.use_context]
    ctx = [i for i, (m, _) in enumerate(bundle["networks"]) if m.use_context]
    def avg(indexes, weights):
        return {sid: sum(w * per_member[i][sid].astype(np.float64) for i, w in zip(indexes, weights)).astype(np.float32)
                for sid in sorted(per_member[0])}
    families = {"old": avg(old, [.25]*4), "context": avg(ctx, [.5]*2),
                "blend": avg(range(6), [w for _, w in bundle["networks"]])}
    return ef_apply_selected(families, [per_member[i] for i in ctx], SUB_CANDIDATE)


def sub_csv(predictions, path, durations, evaluator):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    pd.DataFrame(predictions, columns=SUB_COLUMNS).to_csv(pending, index=False)
    records = evaluator.validate_predictions(pending, durations)
    if path.exists() and ign_file_sha(path) != ign_file_sha(pending):
        raise FileExistsError(f"Refusing to replace a different submission: {path}")
    pending.replace(path)
    return records


def sub_verify_validation(bundle, rule, root, per_member, durations, output, evaluator, data_root):
    errors = []
    for i, member in enumerate(bundle["pipeline"]["members"]):
        ckpt = torch.load(bundle["directory"] / member["checkpoint"], map_location="cpu", weights_only=True)
        reference = ckpt["probabilities"]
        if set(reference) != set(durations):
            raise ValueError("Validation stream set mismatch")
        for sid, p in per_member[i].items():
            saved = reference[sid].numpy()
            np.testing.assert_allclose(p, saved, rtol=1e-5, atol=2e-6,
                                       err_msg=f"member {i}, {sid}: raw-H5 inference differs")
            errors.append({"member": i, "stream_id": sid, "max_abs_error": float(np.max(np.abs(p-saved)))})
        del ckpt
    predictions, decisions = sub_fuse(bundle, per_member)
    actual = sub_csv(predictions, output / "validation_recomputed.csv", durations, evaluator)
    expected = evaluator.validate_predictions(root / "validation_predictions.csv", durations)
    if len(actual) != len(expected):
        raise AssertionError("Validation event count changed; stop before test")
    for a, b in zip(actual, expected):
        if any(a[k] != b[k] for k in ["stream_id", "t_start", "t_end"]):
            raise AssertionError("Validation event order/bounds changed")
        np.testing.assert_allclose(a["score"], b["score"], rtol=1e-5, atol=2e-6)
    gt = [g for g in evaluator.load_ground_truth(data_root / "streams_events.csv", ignore_flagged=True)
          if g["stream_id"] in durations]
    report = evaluator.evaluate(gt, actual, durations)
    for theta in ["0.1", "0.3", "0.5", "0.7"]:
        for key in ["tp", "fp", "fn"]:
            if report["by_theta"][theta][key] != rule["report"]["by_theta"][theta][key]:
                raise AssertionError("Official validation counts changed")
    np.testing.assert_allclose(report["ranking_score"]["f1_mean"], rule["report"]["ranking_score"]["f1_mean"], atol=1e-12, rtol=0)
    pd.DataFrame(errors).to_csv(output / "validation_probability_errors.csv", index=False)
    sub_json({"status": "PASS", "raw_h5_reinference": True, "report": report}, output / "validation_verification.json")
    print(f"Validation PASS | mean event F1={report['ranking_score']['f1_mean']:.8f} | optimizer steps: 0")
