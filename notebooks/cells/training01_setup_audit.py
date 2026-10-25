from pathlib import Path
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import platform
import random
import subprocess

import h5py
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from google.colab import drive

if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")

DATA_ROOT = Path("/content/drive/MyDrive/ABC2027/data_abc")
SEED = 2027
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

required = ["README.md", "streams_events.csv", "streams_composition.csv", "src/abc2027/evaluate.py"]
missing = [name for name in required if not (DATA_ROOT / name).is_file()]
if missing:
    raise FileNotFoundError(missing)

events = pd.read_csv(DATA_ROOT / "streams_events.csv")
composition = pd.read_csv(DATA_ROOT / "streams_composition.csv")
fields = {"stream_id", "segment_id", "kind", "path", "source_t0", "source_t1"}
if not fields.issubset(composition.columns):
    raise ValueError(f"Thiếu cột composition: {fields - set(composition.columns)}")
composition["split"] = composition["stream_id"].str.extract(r"^(train|val)_\d+$", expand=False)
if composition["split"].isna().any():
    raise ValueError("Có stream_id ngoài train/val hoặc sai định dạng.")
for col in ["source_t0", "source_t1"]:
    composition[col] = pd.to_numeric(composition[col], errors="raise")
if not np.isfinite(composition[["source_t0", "source_t1"]].to_numpy()).all():
    raise ValueError("Mốc thời gian nguồn không hữu hạn.")
if (composition["source_t1"] <= composition["source_t0"]).any() or (composition["source_t0"] < 0).any():
    raise ValueError("Khoảng thời gian nguồn không hợp lệ.")
if composition["path"].isna().any() or composition["path"].str.strip().eq("").any():
    raise ValueError("Thiếu đường dẫn nguồn.")
composition["source_key"] = composition["path"].str.replace("\\", "/", regex=False).str.strip()

stream_rows = []
for split in ["train", "val"]:
    paths = sorted((DATA_ROOT / "streams" / split).glob("stream_*.h5"))
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy HDF5: {split}")
    for path in paths:
        sid = f"{split}_{int(path.stem.split('_')[1]):02d}"
        with h5py.File(path, "r") as handle:
            shape = handle["cir"].shape
            serials = np.asarray(handle["radar_serials"]).reshape(-1).tolist()
            if len(shape) != 3 or shape[0] != 3 or shape[2] != 368:
                raise ValueError(f"{sid}: shape không đúng: {shape}")
            if serials != [29171, 29444, 30722]:
                raise ValueError(f"{sid}: thứ tự radar khác dự kiến: {serials}")
            stream_rows.append({"split": split, "stream_id": sid, "frames": shape[1], "hours": shape[1] / 50 / 3600})
stream_table = pd.DataFrame(stream_rows)
known_ids = set(stream_table["stream_id"])
if not set(composition["stream_id"]).issubset(known_ids) or not set(events["stream_id"]).issubset(known_ids):
    raise ValueError("Metadata tham chiếu stream không tìm thấy.")

spec = importlib.util.spec_from_file_location("official_evaluator", DATA_ROOT / "src/abc2027/evaluate.py")
official_evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official_evaluator)
gt_records = official_evaluator.load_ground_truth(DATA_ROOT / "streams_events.csv", ignore_flagged=True)
gt_table = pd.DataFrame(gt_records)
gt_table["split"] = gt_table["stream_id"].str.split("_").str[0]

def merge_intervals(intervals):
    merged = []
    for start, end in sorted((float(a), float(b)) for a, b in intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged

def intersection_seconds(left, right):
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        total += max(0.0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total

audit_rows = []
for (kind, source_key), group in composition.groupby(["kind", "source_key"], sort=True):
    train_intervals = merge_intervals(group.loc[group["split"].eq("train"), ["source_t0", "source_t1"]].to_numpy())
    val_intervals = merge_intervals(group.loc[group["split"].eq("val"), ["source_t0", "source_t1"]].to_numpy())
    train_s = sum(b - a for a, b in train_intervals)
    val_s = sum(b - a for a, b in val_intervals)
    overlap_s = intersection_seconds(train_intervals, val_intervals)
    audit_rows.append({
        "kind": kind, "source_key": source_key,
        "in_train": bool(train_intervals), "in_val": bool(val_intervals),
        "shared_path": bool(train_intervals and val_intervals),
        "train_union_s": train_s, "val_union_s": val_s, "overlap_union_s": overlap_s,
    })
source_audit = pd.DataFrame(audit_rows)
source_audit["has_overlap"] = source_audit["overlap_union_s"] > 1e-6
source_summary = source_audit.groupby("kind").agg(
    train_paths=("in_train", "sum"), val_paths=("in_val", "sum"),
    shared_paths=("shared_path", "sum"), overlapping_paths=("has_overlap", "sum"),
    train_union_s=("train_union_s", "sum"), val_union_s=("val_union_s", "sum"),
    overlap_union_s=("overlap_union_s", "sum"),
)
source_summary["val_source_overlap_pct"] = np.where(
    source_summary["val_union_s"] > 0,
    100 * source_summary["overlap_union_s"] / source_summary["val_union_s"], 0,
)

print("=== RUNTIME ===")
print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | device={DEVICE}")
if DEVICE.type == "cuda":
    print(torch.cuda.get_device_name(0))
    subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv"], check=False)
else:
    print("Chưa có GPU. Chọn runtime GPU trước khi huấn luyện.")

print("\n=== STREAM VÀ NHÃN CHẤM ĐIỂM CHÍNH THỨC ===")
overview = stream_table.groupby("split").agg(streams=("stream_id", "size"), frames=("frames", "sum"), hours=("hours", "sum"))
overview["evaluable"] = gt_table.loc[~gt_table["ignore"]].groupby("split").size().reindex(overview.index, fill_value=0)
overview["ignored"] = gt_table.loc[gt_table["ignore"]].groupby("split").size().reindex(overview.index, fill_value=0)
display(overview.round(4))

print("\n=== TRÙNG NGUỒN GIỮA TRAIN / VAL ===")
display(source_summary.round(3))
shared_sources = source_audit.loc[source_audit["shared_path"]].sort_values("overlap_union_s", ascending=False)
if len(shared_sources):
    display(shared_sources.head(20).round(3))
else:
    print("Không có đường dẫn nguồn dùng chung trong metadata.")
print("union_s: thời gian nguồn duy nhất theo từng đường dẫn; không phải thời lượng stream.")
print("Chồng đường dẫn/thời gian là bằng chứng metadata, chưa xác minh CIR giống từng frame.")
print("Giữ nguyên split chính thức; metadata nguồn chỉ dùng audit, không làm đầu vào mô hình.")
print("Mục tiêu: mean event F1 tại tIoU 0.1 / 0.3 / 0.5, với ignore-flagged.")

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
RUN_DIR = DATA_ROOT.parent / "training_reports" / RUN_ID
RUN_DIR.mkdir(parents=True, exist_ok=False)
manifest = {
    "run_id": RUN_ID, "seed": SEED, "data_root": str(DATA_ROOT),
    "python": platform.python_version(), "torch": torch.__version__,
    "cuda": torch.version.cuda, "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    "metric": "mean_event_f1@0.1,0.3,0.5", "ignore_flagged": True,
    "stage": "setup_and_source_overlap_audit",
    "sha256": {name: hashlib.sha256((DATA_ROOT / name).read_bytes()).hexdigest() for name in required},
}
(RUN_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
source_audit.to_csv(RUN_DIR / "source_overlap_by_path.csv", index=False)
source_summary.to_csv(RUN_DIR / "source_overlap_summary.csv")
overview.to_csv(RUN_DIR / "stream_overview.csv")
