import time

from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

if not all(name in globals() for name in ["cache_index", "TRAIN_RMS", "gt_records", "RUN_DIR", "DEVICE", "SEED"]):
    raise RuntimeError("Chạy hai cell trước trong cùng runtime.")
if not cache_index["feature_path"].map(lambda path: Path(path).is_file()).all():
    raise FileNotFoundError("Cache không còn trong runtime; cần chạy lại cell chuẩn bị.")

MODEL_CONFIG = {
    "name": "shared_range_encoder_temporal_conv_v1",
    "input_frames": 400,
    "core_frames": 200,
    "context_frames_each_side": 100,
    "batch_size": 8,
    "samples_per_epoch": 1024,
    "event_sample_fraction": 0.5,
    "event_center_jitter_s": 1.0,
    "range_channels": [12, 24, 32],
    "pooled_range_bins": 4,
    "hidden_channels": 96,
    "temporal_dilations": [1, 2, 4, 8, 16],
    "dropout": 0.15,
    "pos_weight": 1.0,
    "initial_positive_probability": 0.1,
    "num_workers": 0,
    "inference_mode": "windowed_noncausal",
    "temporal_receptive_field_frames": 129,
}
INPUT_FRAMES = MODEL_CONFIG["input_frames"]
CORE_FRAMES = MODEL_CONFIG["core_frames"]
CONTEXT = MODEL_CONFIG["context_frames_each_side"]
if INPUT_FRAMES != CORE_FRAMES + 2 * CONTEXT:
    raise ValueError("Input/core/context không khớp.")

class StreamWindowDataset(Dataset):
    def __init__(self, index, ground_truth, split, train_rms, samples_per_epoch=1024, seed=2027):
        self.rows = index.loc[index["split"].eq(split)].sort_values("stream_id").to_dict("records")
        if not self.rows:
            raise ValueError(f"Không có stream cho {split}.")
        self.split = split
        self.seed = int(seed)
        self.epoch = 0
        self.samples_per_epoch = int(samples_per_epoch)
        self.scales = np.asarray(train_rms, dtype=np.float32)
        if self.scales.shape != (3, 2) or not np.isfinite(self.scales).all() or (self.scales <= 0).any():
            raise ValueError("Hệ số chuẩn hóa không hợp lệ.")
        self.features = {}
        self.targets = {}
        self.by_id = {row["stream_id"]: row for row in self.rows}
        self.events = [
            event for event in ground_truth
            if event["stream_id"] in self.by_id and not event["ignore"]
        ] if split == "train" else []
        if split == "train":
            if not self.events or min(row["frames"] for row in self.rows) < INPUT_FRAMES:
                raise ValueError("Train cần event evaluable và stream đủ dài.")
            if self.samples_per_epoch <= 0 or self.samples_per_epoch % 2:
                raise ValueError("samples_per_epoch phải là số chẵn dương.")
            self.start_counts = np.asarray([int(row["frames"]) - CORE_FRAMES + 1 for row in self.rows])
            self.stream_probabilities = self.start_counts / self.start_counts.sum()
        else:
            self.grid = [
                (row["stream_id"], start, min(CORE_FRAMES, int(row["frames"]) - start))
                for row in self.rows for start in range(0, int(row["frames"]), CORE_FRAMES)
            ]

    def __len__(self):
        return self.samples_per_epoch if self.split == "train" else len(self.grid)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _maps(self, sid):
        if sid not in self.features:
            row = self.by_id[sid]
            self.features[sid] = np.load(row["feature_path"], mmap_mode="r", allow_pickle=False)
            self.targets[sid] = np.load(row["target_path"], mmap_mode="r", allow_pickle=False)
            if self.features[sid].shape != (int(row["frames"]), 3, 2, 368):
                raise ValueError(f"Cache shape không hợp lệ: {sid}")
            if self.targets[sid].shape != (int(row["frames"]),):
                raise ValueError(f"Nhãn shape không hợp lệ: {sid}")
        return self.features[sid], self.targets[sid]

    def _window(self, sid, input_start, core_length, sampling):
        features, targets = self._maps(sid)
        n_frames = len(features)
        left, right = max(0, input_start), min(n_frames, input_start + INPUT_FRAMES)
        offset = left - input_start
        x = np.zeros((INPUT_FRAMES, 3, 2, 368), dtype=np.float32)
        y_full = np.full(INPUT_FRAMES, -1, dtype=np.int8)
        x[offset:offset + right - left] = np.arcsinh(
            features[left:right] / self.scales[None, :, :, None]
        )
        y_full[offset:offset + right - left] = targets[left:right]
        if not np.isfinite(x).all():
            raise ValueError(f"Input chứa NaN/Inf: {sid}")
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x.transpose(1, 2, 0, 3))),
            "y": torch.from_numpy(y_full[CONTEXT:CONTEXT + CORE_FRAMES].copy()).long(),
            "stream_id": sid,
            "core_start": input_start + CONTEXT,
            "core_length": int(core_length),
            "sampling": sampling,
        }

    def __getitem__(self, index):
        index = int(index)
        if self.split != "train":
            sid, start, core_length = self.grid[index]
            return self._window(sid, start - CONTEXT, core_length, "grid")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        if index % 2 == 0:
            event = self.events[int(rng.integers(len(self.events)))]
            row = self.by_id[event["stream_id"]]
            jitter = rng.uniform(-MODEL_CONFIG["event_center_jitter_s"], MODEL_CONFIG["event_center_jitter_s"])
            center = int(round((0.5 * (event["t_start"] + event["t_end"]) + jitter) * RATE_HZ))
            core_start = int(np.clip(center - CORE_FRAMES // 2, 0, int(row["frames"]) - CORE_FRAMES))
            start = core_start - CONTEXT
            sample = self._window(row["stream_id"], start, CORE_FRAMES, "event")
            if not torch.any(sample["y"] == 1):
                raise ValueError("Cửa sổ event không có positive ở phần tính loss.")
            return sample
        for _ in range(100):
            row_index = int(rng.choice(len(self.rows), p=self.stream_probabilities))
            row = self.rows[row_index]
            start = int(rng.integers(self.start_counts[row_index])) - CONTEXT
            sample = self._window(row["stream_id"], start, CORE_FRAMES, "uniform")
            if torch.any(sample["y"] >= 0):
                return sample
        raise RuntimeError("Không lấy được cửa sổ có nhãn hợp lệ.")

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
            ChannelLayerNorm(channels),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            ChannelLayerNorm(channels),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.layers(x)

class FallTemporalNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        c1, c2, c3 = config["range_channels"]
        hidden = config["hidden_channels"]
        self.encoder = nn.Sequential(
            nn.Conv2d(2, c1, (3, 9), stride=(1, 4), padding=(1, 4)),
            nn.GELU(),
            nn.Conv2d(c1, c2, (3, 7), stride=(1, 4), padding=(1, 3)),
            nn.GELU(),
            nn.Conv2d(c2, c3, (1, 5), stride=(1, 2), padding=(0, 2)),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((None, config["pooled_range_bins"])),
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(3 * c3 * config["pooled_range_bins"], hidden, 1),
            nn.GELU(),
        )
        self.temporal = nn.Sequential(*[
            TemporalBlock(hidden, dilation, config["dropout"])
            for dilation in config["temporal_dilations"]
        ])
        self.head = nn.Sequential(ChannelLayerNorm(hidden), nn.Conv1d(hidden, 1, 1))
        probability = config["initial_positive_probability"]
        nn.init.constant_(self.head[-1].bias, math.log(probability / (1 - probability)))

    def forward(self, x):
        batch, radars, channels, frames, bins = x.shape
        if (radars, channels, bins) != (3, 2, 368):
            raise ValueError(f"Shape đầu vào không đúng: {tuple(x.shape)}")
        encoded = self.encoder(x.reshape(batch * radars, channels, frames, bins))
        fused = encoded.permute(0, 1, 3, 2).reshape(batch, -1, frames)
        return self.head(self.temporal(self.fusion(fused))).squeeze(1)

def masked_core_bce(logits, targets):
    core_logits = logits[:, CONTEXT:CONTEXT + CORE_FRAMES]
    if core_logits.shape != targets.shape:
        raise ValueError(f"Logits/targets không khớp: {core_logits.shape}, {targets.shape}")
    valid = targets >= 0
    values = F.binary_cross_entropy_with_logits(
        core_logits.float(), targets.clamp_min(0).float(), reduction="none"
    )
    return (values * valid).sum() / valid.sum().clamp_min(1)

train_ds = StreamWindowDataset(
    cache_index, gt_records, "train", TRAIN_RMS,
    samples_per_epoch=MODEL_CONFIG["samples_per_epoch"], seed=SEED,
)
val_ds = StreamWindowDataset(cache_index, gt_records, "val", TRAIN_RMS, seed=SEED)
train_loader = DataLoader(
    train_ds, batch_size=MODEL_CONFIG["batch_size"], shuffle=False,
    num_workers=MODEL_CONFIG["num_workers"], pin_memory=DEVICE.type == "cuda",
)
val_loader = DataLoader(
    val_ds, batch_size=MODEL_CONFIG["batch_size"], shuffle=False,
    num_workers=MODEL_CONFIG["num_workers"], pin_memory=DEVICE.type == "cuda",
)
torch.manual_seed(SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)
model = FallTemporalNet(MODEL_CONFIG).to(DEVICE)
train_ds.set_epoch(0)
batch = next(iter(train_loader))
batch_x = batch["x"].to(DEVICE, non_blocking=True)
batch_y = batch["y"].to(DEVICE, non_blocking=True)
if DEVICE.type == "cuda":
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
model.train()
started = time.perf_counter()
logits = model(batch_x)
loss = masked_core_bce(logits, batch_y)
if not torch.isfinite(loss):
    raise ValueError("Loss không hữu hạn.")
loss.backward()
gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
if not gradients or not all(torch.isfinite(gradient).all().item() for gradient in gradients):
    raise ValueError("Gradient thiếu hoặc không hữu hạn.")
gradient_norm = sum(gradient.detach().float().square().sum().item() for gradient in gradients) ** 0.5
if gradient_norm <= 0:
    raise ValueError("Gradient bằng 0.")
if DEVICE.type == "cuda":
    torch.cuda.synchronize()
elapsed = time.perf_counter() - started
valid = batch_y >= 0
batch_summary = {
    "event_windows": batch["sampling"].count("event"),
    "uniform_windows": batch["sampling"].count("uniform"),
    "negative_frames": int((batch_y == 0).sum().item()),
    "positive_frames": int((batch_y == 1).sum().item()),
    "masked_frames": int((batch_y == -1).sum().item()),
    "positive_pct_of_valid": 100 * (batch_y == 1).sum().item() / max(1, valid.sum().item()),
}
smoke_report = {
    "device": str(DEVICE), "x_shape": list(batch_x.shape), "y_shape": list(batch_y.shape),
    "logits_shape": list(logits.shape), "parameters": sum(p.numel() for p in model.parameters()),
    "initial_loss": float(loss.detach().item()), "gradient_norm": gradient_norm,
    "forward_backward_s": elapsed,
    "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None,
    "train_windows_per_epoch": len(train_ds), "train_batches_per_epoch": len(train_loader),
    "val_windows": len(val_ds), "val_batches": len(val_loader),
    "optimizer_steps": 0, "batch": batch_summary,
}
model.zero_grad(set_to_none=True)
del logits, loss, gradients, valid, batch_x, batch_y
torch.manual_seed(SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.empty_cache()
(RUN_DIR / "model_config.json").write_text(json.dumps(MODEL_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
(RUN_DIR / "gpu_smoke_test.json").write_text(json.dumps(smoke_report, ensure_ascii=False, indent=2), encoding="utf-8")
print("=== DATALOADER ===")
display(pd.DataFrame([{
    "split": "train", "windows": len(train_ds), "batches": len(train_loader), "sampling": "50% event + 50% uniform",
}, {
    "split": "val", "windows": len(val_ds), "batches": len(val_loader), "sampling": "grid; toàn bộ stream",
}]))
print("\n=== BATCH TRAIN: CHỈ 4 GIÂY TRUNG TÂM TÍNH LOSS ===")
display(pd.DataFrame([batch_summary]).round(4))
print("\n=== FORWARD / BACKWARD ===")
print(json.dumps(smoke_report, ensure_ascii=False, indent=2))
print("Chưa cập nhật trọng số. Batch loss này không phải điểm validation.")
