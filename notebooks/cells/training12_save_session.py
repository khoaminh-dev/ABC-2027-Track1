from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import shutil
import time

import numpy as np
import pandas as pd
import torch
from IPython.display import display
from google.colab import drive

SAVE_CACHE12 = True
if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
if "RUN_DIR" not in globals() or not Path(RUN_DIR).is_dir():
    raise RuntimeError("Không tìm thấy RUN_DIR của phiên training; chưa thể sao lưu.")
save12_project = Path("/content/drive/MyDrive/ABC2027")
SAVE12_DIR = save12_project / "session_backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
SAVE12_DIR.mkdir(parents=True, exist_ok=False)
save12_records, save12_warnings = [], []
save12_started = time.perf_counter()


def save12_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save12_copy(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Nguồn không phải file thường: {source}")
    if destination.exists():
        raise FileExistsError(destination)
    before = source.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    with source.open("rb") as src, pending.open("xb") as dst:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            digest.update(block)
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"File đang bị thay đổi; chạy backup sau khi training xong: {source}")
    if pending.stat().st_size != before.st_size or save12_hash(pending) != digest.hexdigest():
        raise IOError(f"Checksum không khớp: {destination}")
    pending.replace(destination)
    return {"source": str(source), "destination": str(destination), "bytes": before.st_size, "sha256": digest.hexdigest()}


def save12_json(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(type(value).__name__)


save12_paths = {}
for save12_name in ["DATA_ROOT", "RUN_DIR", "CACHE_DIR", "BASELINE_DIR", "DECODER9_BASELINE_DIR", "CONTEXT10_DIR", "ENSEMBLE11_DIR", "BASELINE_RESUME_FROM", "CONTEXT10_RESUME_FROM"]:
    if globals().get(save12_name) is not None:
        save12_paths[save12_name] = str(globals()[save12_name])
save12_runs = {Path(RUN_DIR).resolve()}
for save12_name in ["BASELINE_DIR", "DECODER9_BASELINE_DIR", "CONTEXT10_DIR", "ENSEMBLE11_DIR"]:
    if globals().get(save12_name) is not None:
        save12_path = Path(globals()[save12_name]).resolve()
        if save12_path.is_dir() and not any(save12_path == p or p in save12_path.parents for p in save12_runs):
            save12_runs.add(save12_path)
save12_roots = sorted([p for p in save12_runs if not any(q != p and q in p.parents for q in save12_runs)])
save12_jobs = []
save12_run_map = {}
for save12_i, save12_root in enumerate(save12_roots):
    if save12_root == SAVE12_DIR.resolve() or save12_root in SAVE12_DIR.resolve().parents:
        raise ValueError("Thư mục backup nằm trong nguồn; từ chối sao chép đệ quy.")
    save12_target = SAVE12_DIR / "artifacts" / f"{save12_i:02d}_{save12_root.name}"
    save12_run_map[str(save12_root)] = str(save12_target)
    for save12_file in sorted(save12_root.rglob("*")):
        if save12_file.is_file():
            if save12_file.name.endswith((".pending", ".partial")):
                save12_warnings.append(f"Bỏ file chưa hoàn tất: {save12_file}")
                continue
            save12_jobs.append((save12_file, save12_target / save12_file.relative_to(save12_root)))
save12_cache_map = {}
if SAVE_CACHE12:
    if "cache_index" not in globals():
        raise RuntimeError("Không có cache_index. Đặt SAVE_CACHE12=False nếu chỉ muốn lưu artifacts.")
    save12_cached = cache_index.copy()
    for save12_column in ["feature_path", "target_path"]:
        for save12_source in sorted(set(save12_cached[save12_column].astype(str))):
            save12_src = Path(save12_source)
            if not save12_src.is_file():
                raise FileNotFoundError(f"Cache mất: {save12_src}. Đặt SAVE_CACHE12=False nếu chỉ lưu artifacts.")
            save12_dest = SAVE12_DIR / "cache" / (hashlib.sha256(str(save12_src.resolve()).encode()).hexdigest()[:12] + "_" + save12_src.name)
            save12_cache_map[save12_source] = str(save12_dest)
            save12_jobs.append((save12_src, save12_dest))
        save12_cached[save12_column] = save12_cached[save12_column].astype(str).map(save12_cache_map)
    save12_cached.to_csv(SAVE12_DIR / "cache_index_drive.csv", index=False)
save12_total = sum(src.stat().st_size for src, _ in save12_jobs)
print(f"Backup: {SAVE12_DIR}")
print(f"Sao chép và kiểm tra SHA-256: {len(save12_jobs)} file | {save12_total / 2**30:.2f} GiB", flush=True)
for save12_i, (save12_src, save12_dst) in enumerate(save12_jobs, 1):
    save12_records.append(save12_copy(save12_src, save12_dst))
    if save12_i % 25 == 0 or save12_i == len(save12_jobs) or save12_dst.parent.name == "cache":
        print(f"[{save12_i}/{len(save12_jobs)}] {save12_dst.name} — verified", flush=True)

save12_config = {}
for save12_name in ["SEED", "RATE_HZ", "PREPROCESS", "TRAIN_RMS", "MODEL_CONFIG", "FIT_CONFIG", "FIT_DECODERS", "DECODER_CONFIG", "CONTEXT10_MODEL_CONFIG", "CONTEXT10_FIT_CONFIG", "CONTEXT10_EVAL_DECODERS", "ENSEMBLE11_DECODER"]:
    if save12_name in globals():
        save12_config[save12_name] = globals()[save12_name]
(SAVE12_DIR / "configs.json").write_text(json.dumps(save12_config, default=save12_json, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
(SAVE12_DIR / "paths.json").write_text(json.dumps({"original_paths":save12_paths,"artifact_copies":save12_run_map,"cache_copies":save12_cache_map},ensure_ascii=False,indent=2),encoding="utf-8")
for save12_name, save12_value in list(globals().items()):
    if isinstance(save12_value, pd.DataFrame) and save12_name.startswith(("baseline_", "context10_", "ensemble11_", "decoder9_")):
        (SAVE12_DIR / "runtime_tables").mkdir(exist_ok=True)
        save12_value.to_csv(SAVE12_DIR / "runtime_tables" / f"{save12_name}.csv", index=False)
for save12_name, save12_config_name in [("model", "MODEL_CONFIG"), ("context10_model", "CONTEXT10_MODEL_CONFIG")]:
    save12_network = globals().get(save12_name)
    if isinstance(save12_network, torch.nn.Module):
        torch.save({"kind":"inference_snapshot_not_optimizer_resume", "model_state":{k:v.detach().cpu().clone() for k,v in save12_network.state_dict().items()},
                    "model_config":globals().get(save12_config_name),"train_rms":np.asarray(globals().get("TRAIN_RMS",[])).tolist()}, SAVE12_DIR / f"{save12_name}_runtime.pt")
save12_ipython = get_ipython()
save12_history = list(save12_ipython.history_manager.input_hist_raw)
save12_history_nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                     "cells":[{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(True)} for s in save12_history if s.strip()]}
(SAVE12_DIR / "executed_code_history.ipynb").write_text(json.dumps(save12_history_nb,ensure_ascii=False,indent=1),encoding="utf-8")
save12_notebook_saved = False
try:
    from google.colab import _message
    save12_response = _message.blocking_request("get_ipynb", timeout_sec=30)
    save12_notebook = save12_response.get("ipynb") if isinstance(save12_response,dict) else None
    if not isinstance(save12_notebook,dict) or "cells" not in save12_notebook:
        raise ValueError("Colab không trả về notebook.")
    (SAVE12_DIR / "colab_notebook_snapshot.ipynb").write_text(json.dumps(save12_notebook,ensure_ascii=False,indent=1),encoding="utf-8")
    save12_notebook_saved = True
except Exception as save12_error:
    save12_warnings.append(f"Không lấy được notebook đầy đủ ({type(save12_error).__name__}); đã lưu executed_code_history.ipynb, nhưng file history không có output. Hãy dùng File > Save trên Colab để giữ notebook gốc.")
save12_restore = """# Khôi phục phiên ABC2027

Không cần chạy lại training đã hoàn tất. Mount Drive, mở notebook snapshot (hoặc notebook gốc đã Save), dựng lại imports/hàm/model classes trước khi load checkpoint.

1. paths.json ghi đường dẫn gốc và bản sao artifacts; configs.json lưu các cấu hình riêng cho baseline và dilation x2.
2. Nếu có cache_index_drive.csv, đọc bảng này để dùng cache trên Drive; TRAIN_RMS lấy từ configs.json. Cache trên Drive có thể chậm; nên copy lại vào /content trước khi train rồi cập nhật feature_path/target_path. Không chạy cell 2 nếu muốn tái sử dụng cache đã lưu.
3. best.pt dùng cho inference. last.pt chứa optimizer/RNG để resume completed epochs bằng hàm training đã có; không resume từ *_runtime.pt.
4. Dilation x2 cần input 500/context 150; baseline input 400/context 100. Đừng dùng loader/config baseline cho mô hình mới.
5. Ensemble dùng hai best_val_probabilities.npz và D08; không cần cache CIR, GPU hay train lại.
6. Dữ liệu gốc và eda_reports đã ở Drive được giữ nguyên tại chỗ, không sao chép vào backup này. Không xóa các thư mục gốc.

Đây không phải ảnh chụp toàn bộ RAM/process của Colab. Không giữ GPU hoạt động và không khôi phục bước đang chạy dở. executed_code_history.ipynb có thể chứa những cell đã chạy nhiều lần, không phải notebook sạch để Run all. Khi notebook snapshot không lấy được, lưu notebook gốc bằng File > Save trước khi đóng tab.
"""
(SAVE12_DIR / "RESTORE.md").write_text(save12_restore,encoding="utf-8")
save12_inventory = []
for save12_file in sorted(SAVE12_DIR.rglob("*")):
    if save12_file.is_file() and not save12_file.name.endswith(".partial"):
        save12_record = next((r for r in save12_records if r["destination"]==str(save12_file)),None)
        save12_inventory.append({"path":str(save12_file.relative_to(SAVE12_DIR)),"bytes":save12_file.stat().st_size,
                                 "sha256":save12_record["sha256"] if save12_record else save12_hash(save12_file)})
save12_manifest = {"status":"completed_with_warnings" if save12_warnings else "completed", "created_utc":datetime.now(timezone.utc).isoformat(),
                   "python":platform.python_version(),"torch":str(torch.__version__),"cuda":torch.version.cuda,
                   "cache_saved":SAVE_CACHE12,"full_notebook_snapshot_saved":save12_notebook_saved,
                   "files":save12_inventory,"warnings":save12_warnings,"seconds":time.perf_counter()-save12_started}
(SAVE12_DIR / "backup_manifest.json").write_text(json.dumps(save12_manifest,ensure_ascii=False,indent=2),encoding="utf-8")
if json.loads((SAVE12_DIR / "backup_manifest.json").read_text(encoding="utf-8"))["status"] != save12_manifest["status"]:
    raise IOError("Không đọc lại được manifest.")
print("\nBACKUP HOÀN TẤT:", SAVE12_DIR)
print(f"{len(save12_inventory)} file | cache={SAVE_CACHE12} | notebook đầy đủ={save12_notebook_saved} | {save12_manifest['seconds']/60:.1f} phút")
for save12_warning in save12_warnings:
    print("LƯU Ý:",save12_warning)
