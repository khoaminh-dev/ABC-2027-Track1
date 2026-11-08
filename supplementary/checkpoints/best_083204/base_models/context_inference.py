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
