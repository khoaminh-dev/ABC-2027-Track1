from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math

import h5py
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from IPython.display import display

GOODIT_DATA_ROOT = Path(globals().get("GOODIT_DATA_ROOT", "/content/drive/MyDrive/ABC2027/data_abc"))
if not GOODIT_DATA_ROOT.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")
if not GOODIT_DATA_ROOT.is_dir():
    raise FileNotFoundError(GOODIT_DATA_ROOT)

GOODIT_PAPER_SPEC = {
    "doi": "10.1145/3582515.3609535",
    "implementation_origin": "independent_reconstruction_of_Figure_4_not_author_code",
    "sampling_hz": 50, "window_frames": 750, "range_bins": 184, "radars": 3,
    "window_overlap_fraction": 0.95,
    "conv_channels": [32, 64, 64, 128, 128, 128],
    "conv_kernels": [7, 5, 5, 3, 3, 3], "stride": 2,
    "padding_convention": "TensorFlow_style_SAME_as_Figure_4",
    "block_order": "Conv_ReLU_BatchNorm_as_Figure_4",
    "dense": [200, 100, 2],
    "batchnorm_eps_assumed": 0.001, "batchnorm_pytorch_momentum_assumed": 0.01,
    "initialization_assumed": "PyTorch_defaults_seed_2027",
    "filter_passband_hz": [1, 5], "butterworth_order_reported": 2,
    "chebyshev_order": None, "chebyshev_ripple_db": None,
    "filter_direction_and_initial_state": None,
    "filter_transient_drop_frames_reported": 50,
    "paper_validation": "leave_one_subject_out_by_position",
    "reported_flatten_features": 3072,
    "computed_flatten_features_from_Figure_4": 4608,
    "training_enabled": False,
}


class GoodITFigureSameConv2d(nn.Module):
    def __init__(self, cin, cout, kernel, stride=2):
        super().__init__()
        self.kernel, self.stride = kernel, stride
        self.conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=0)

    def forward(self, x):
        h, w = x.shape[-2:]
        ph = max(0, (math.ceil(h / self.stride) - 1) * self.stride + self.kernel - h)
        pw = max(0, (math.ceil(w / self.stride) - 1) * self.stride + self.kernel - w)
        x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        return self.conv(x)


class GoodITFigureCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [3, 32, 64, 64, 128, 128, 128]
        kernels = [7, 5, 5, 3, 3, 3]
        self.blocks = nn.ModuleList([
            nn.Sequential(GoodITFigureSameConv2d(channels[i], channels[i + 1], k),
                          nn.ReLU(), nn.BatchNorm2d(channels[i + 1], eps=0.001, momentum=0.01))
            for i, k in enumerate(kernels)
        ])
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4608, 200), nn.ReLU(),
                                  nn.Linear(200, 100), nn.ReLU(), nn.Linear(100, 2))

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 750, 184):
            raise ValueError("Paper-input audit requires (batch,3,750,184); no implicit crop/resize of 368 bins.")
        for block in self.blocks:
            x = block(x)
        return self.head(x)


goodit_rows = []
for split in ["train", "val"]:
    paths = sorted((GOODIT_DATA_ROOT / "streams" / split).glob("*.h5"))
    if not paths:
        raise FileNotFoundError(f"Không có HDF5 trong streams/{split}")
    for path in paths:
        with h5py.File(path, "r") as handle:
            shape = tuple(handle["cir"].shape)
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError(f"CIR shape không hợp lệ: {path}: {shape}")
            goodit_rows.append({"split": split, "file": path.name, "radars": shape[0],
                                "frames": shape[1], "bins": shape[2],
                                "paper_bin_count_matches": shape[2] == GOODIT_PAPER_SPEC["range_bins"]})
goodit_shapes = pd.DataFrame(goodit_rows)
goodit_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
goodit_rng_devices = [torch.cuda.current_device()] if goodit_device.type == "cuda" else []
with torch.random.fork_rng(devices=goodit_rng_devices):
    torch.manual_seed(2027)
    goodit_network = GoodITFigureCNN().to(goodit_device).eval()
    goodit_input = torch.randn(1, 3, 750, 184, device=goodit_device)
    with torch.no_grad():
        goodit_z, goodit_trace = goodit_input, []
        for i, block in enumerate(goodit_network.blocks, 1):
            goodit_z = block(goodit_z)
            goodit_trace.append({"layer": f"Conv{i}", "channels": goodit_z.shape[1],
                                 "time": goodit_z.shape[2], "range": goodit_z.shape[3]})
        assert goodit_z.shape == (1, 128, 12, 3)
        assert goodit_z.numel() == 4608
    goodit_logits = goodit_network(goodit_input)
    goodit_loss = F.cross_entropy(goodit_logits, torch.tensor([1], device=goodit_device))
    goodit_loss.backward()
    goodit_grads = [p.grad for p in goodit_network.parameters() if p.requires_grad]
    if any(g is None or not torch.isfinite(g).all() for g in goodit_grads):
        raise AssertionError("Gradient thiếu hoặc không hữu hạn")
    if not any(g.abs().sum().item() > 0 for g in goodit_grads):
        raise AssertionError("Toàn bộ gradient bằng 0")
    goodit_smoke = {
        "device": str(goodit_device), "input": list(goodit_input.shape),
        "output_logits": list(goodit_logits.shape),
        "parameters": sum(p.numel() for p in goodit_network.parameters()),
        "synthetic_loss_not_accuracy": float(goodit_loss.detach()),
        "forward_backward_pass": True, "optimizer_steps": 0,
        "data_used": "synthetic_tensor_only; HDF5_headers_only",
        "status": "architecture_reconstruction_only; exact_reproduction_unresolved",
    }
del goodit_network, goodit_input, goodit_z, goodit_logits, goodit_loss, goodit_grads, block

GOODIT_AUDIT_DIR = GOODIT_DATA_ROOT.parent / "goodit_reproduction" / (
    "audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
GOODIT_AUDIT_DIR.mkdir(parents=True, exist_ok=False)
goodit_sources = {name: hashlib.sha256((GOODIT_DATA_ROOT / name).read_bytes()).hexdigest()
                  for name in ["README.md", "streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]}
goodit_manifest = {"paper_spec": GOODIT_PAPER_SPEC, "smoke_test": goodit_smoke,
                   "source_sha256": goodit_sources, "data_root": str(GOODIT_DATA_ROOT),
                   "torch": str(torch.__version__), "report_directory": str(GOODIT_AUDIT_DIR)}
(GOODIT_AUDIT_DIR / "audit.json").write_text(json.dumps(goodit_manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
goodit_shapes.to_csv(GOODIT_AUDIT_DIR / "stream_headers.csv", index=False)
pd.DataFrame(goodit_trace).to_csv(GOODIT_AUDIT_DIR / "architecture_shapes.csv", index=False)
print("=== DỮ LIỆU CHALLENGE SO VỚI 184 BINS TRONG BÀI ===")
display(goodit_shapes)
print("=== CNN THEO FIGURE 4 — SAME PADDING, STRIDE 2 ===")
display(pd.DataFrame(goodit_trace))
print("Flatten tính được: 4608; Figure 4 ghi: 3072. Chưa xác nhận kiến trúc gốc của tác giả.")
print("=== KIỂM TRA TENSOR GIẢ, KHÔNG PHẢI KẾT QUẢ HUẤN LUYỆN ===")
display(pd.DataFrame([goodit_smoke]))
