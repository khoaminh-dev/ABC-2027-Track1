from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import time
import numpy as np
import pandas as pd
import torch
from google.colab import drive

SAVE_SIGNAL_CACHE = True
if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
if not Path("/content/drive/MyDrive").is_dir():
    raise RuntimeError("Drive chưa mount, không ghi backup vào ổ tạm.")
for save_required in ["STUDY_DIR", "RUN_DIR", "DATA_ROOT", "PREPROCESS", "TRAIN_RMS", "cache_index"]:
    if save_required not in globals():
        raise RuntimeError(f"Thiếu {save_required}; chạy cell này trong runtime vừa hoàn tất study.")
save_project = Path("/content/drive/MyDrive/ABC2027").resolve()
save_study = Path(STUDY_DIR).resolve()
if not save_study.is_relative_to(save_project):
    raise ValueError("STUDY_DIR không thuộc ABC2027 trên Drive.")
save_final = save_study / "selected_pipeline"
for save_name in ["pipeline.json", "validation_probabilities.npz", "validation_predictions.csv"]:
    if not (save_final / save_name).is_file():
        raise FileNotFoundError(f"Study chưa export hoàn chỉnh: {save_final / save_name}")
save_pipeline = json.loads((save_final / "pipeline.json").read_text(encoding="utf-8"))
for save_member in save_pipeline["members"]:
    if not (save_final / save_member["checkpoint"]).is_file():
        raise FileNotFoundError(save_member["checkpoint"])
SAVE_DRIVE_DIR = save_project / "session_backups" / ("main_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
SAVE_DRIVE_DIR.mkdir(parents=True, exist_ok=False)
save_records, save_warnings, save_jobs = [], [], []
save_started = time.perf_counter()


def drive_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def drive_copy_verified(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Không phải file nguồn thường: {source}")
    if destination.exists() or not destination.resolve().is_relative_to(SAVE_DRIVE_DIR):
        raise ValueError(f"Đích tồn tại hoặc ngoài backup: {destination}")
    before = source.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    with source.open("rb") as src, pending.open("xb") as dst:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            dst.write(block)
            digest.update(block)
        dst.flush()
        os.fsync(dst.fileno())
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Nguồn thay đổi khi đang backup: {source}")
    if pending.stat().st_size != before.st_size or drive_sha256(pending) != digest.hexdigest():
        raise IOError(f"Backup checksum mismatch: {source}")
    pending.replace(destination)
    return {"path": str(destination.relative_to(SAVE_DRIVE_DIR)), "source": str(source),
            "bytes": before.st_size, "sha256": digest.hexdigest()}


def drive_json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(type(value).__name__)


save_roots = {save_study, Path(RUN_DIR).resolve()}
for save_variable in ["BASELINE_REFERENCE_DIR", "BASELINE_DIR", "HN_STUDY_DIR"]:
    if globals().get(save_variable) is not None and Path(globals()[save_variable]).is_dir():
        save_roots.add(Path(globals()[save_variable]).resolve())
save_roots = sorted(p for p in save_roots if not any(q != p and q in p.parents for q in save_roots))
save_root_map = {}
for save_i, save_root in enumerate(save_roots):
    if not save_root.is_relative_to(save_project) or SAVE_DRIVE_DIR.is_relative_to(save_root):
        raise ValueError(f"Nguồn không an toàn hoặc chứa chính backup: {save_root}")
    save_target = SAVE_DRIVE_DIR / "artifacts" / f"{save_i:02d}_{save_root.name}"
    save_root_map[str(save_root)] = str(save_target)
    for save_file in sorted(save_root.rglob("*")):
        if save_file.is_file():
            if save_file.name.endswith((".pending", ".partial")):
                raise RuntimeError(f"Có file chưa hoàn tất, chờ tiến trình ghi xong: {save_file}")
            save_jobs.append((save_file, save_target / save_file.relative_to(save_root)))
save_study_copy = next(Path(target) / save_study.relative_to(Path(source)) for source, target in save_root_map.items()
                       if save_study.is_relative_to(Path(source)))
save_cache = cache_index.copy()
save_cache_map = {}
if SAVE_SIGNAL_CACHE:
    for save_column in ["feature_path", "target_path"]:
        for save_source in sorted(set(save_cache[save_column].astype(str))):
            save_src = Path(save_source)
            if not save_src.is_file():
                raise FileNotFoundError(f"Cache đã mất: {save_src}; các artifact trên Drive vẫn còn.")
            if save_source not in save_cache_map:
                save_dest = SAVE_DRIVE_DIR / "cache" / (hashlib.sha256(str(save_src.resolve()).encode()).hexdigest()[:12] + "_" + save_src.name)
                save_cache_map[save_source] = str(save_dest)
                save_jobs.append((save_src, save_dest))
        save_cache[save_column] = save_cache[save_column].astype(str).map(save_cache_map)
for save_name in ["README.md", "streams_events.csv", "streams_composition.csv", "sample_submission.csv", "src/abc2027/evaluate.py"]:
    save_jobs.append((Path(DATA_ROOT) / save_name, SAVE_DRIVE_DIR / "data_metadata" / save_name))
save_bytes = sum(source.stat().st_size for source, _ in save_jobs)
print(f"Drive backup: {SAVE_DRIVE_DIR}\n{len(save_jobs)} files | {save_bytes / 2**30:.2f} GiB | copy + SHA-256", flush=True)
save_log_time = time.monotonic()
for save_i, (save_source, save_destination) in enumerate(save_jobs, 1):
    save_records.append(drive_copy_verified(save_source, save_destination))
    if save_destination.parent.name == "cache" or time.monotonic() - save_log_time > 30 or save_i == len(save_jobs):
        print(f"[{save_i}/{len(save_jobs)}] verified | {save_destination.name}", flush=True)
        save_log_time = time.monotonic()
if SAVE_SIGNAL_CACHE:
    save_cache.to_csv(SAVE_DRIVE_DIR / "cache_index_drive.csv", index=False)
save_configs = {name: globals()[name] for name in ["SEED", "RATE_HZ", "PREPROCESS", "TRAIN_RMS", "MODEL_CONFIG", "BASE_MODEL_CONFIG",
                "FIT_CONFIG", "FIT_DECODERS", "TRAIN_PLAN", "STUDY_D08", "STUDY_DECODERS", "DECODER_GRID", "study_key", "search_key"] if name in globals()}
(SAVE_DRIVE_DIR / "configs.json").write_text(json.dumps(save_configs, default=drive_json_value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
save_paths = {"study_original": str(save_study), "study_copy": str(save_study_copy),
              "selected_pipeline_copy": str(save_study_copy / "selected_pipeline"), "artifact_copies": save_root_map,
              "data_root": str(DATA_ROOT), "cache_copies": save_cache_map}
(SAVE_DRIVE_DIR / "paths.json").write_text(json.dumps(save_paths, indent=2, ensure_ascii=False), encoding="utf-8")
for save_name in ["leaderboard", "baseline_history", "stream_table", "cache_index", "hn_comparison", "hn_recall"]:
    if isinstance(globals().get(save_name), pd.DataFrame):
        (SAVE_DRIVE_DIR / "runtime_tables").mkdir(exist_ok=True)
        globals()[save_name].to_csv(SAVE_DRIVE_DIR / "runtime_tables" / f"{save_name}.csv", index=False)
save_notebook_full = False
try:
    from google.colab import _message
    save_response = _message.blocking_request("get_ipynb", timeout_sec=30)
    save_notebook = save_response.get("ipynb") if isinstance(save_response, dict) else None
    if not isinstance(save_notebook, dict) or "cells" not in save_notebook:
        raise ValueError("Không nhận được notebook từ Colab.")
    (SAVE_DRIVE_DIR / "main_with_outputs.ipynb").write_text(json.dumps(save_notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    save_notebook_full = True
except Exception as save_error:
    save_warnings.append(f"Notebook đầy đủ chưa lưu ({type(save_error).__name__}). Dùng File > Save a copy in Drive trước khi đóng tab.")
save_history = list(get_ipython().history_manager.input_hist_raw)
(SAVE_DRIVE_DIR / "executed_code_history.json").write_text(json.dumps(save_history, ensure_ascii=False, indent=1), encoding="utf-8")
save_restore_source = DRIVE_RESTORE_TEMPLATE.replace("__BACKUP_PATH_JSON__", json.dumps(str(SAVE_DRIVE_DIR)))
save_restore_nb = {"nbformat": 4, "nbformat_minor": 5,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": [{"cell_type": "markdown", "id": "restore-help", "metadata": {}, "source": [
        "# Mở lại kết quả đã lưu — không train/search\n",
        "Chạy cell dưới để mount Drive, kiểm tra artifacts và mở bảng điểm/xác suất/config/cache index. Không chạy main Run all chỉ để xem kết quả. Cache tồn tại trên Drive; nếu train tiếp nên copy cache vào ổ runtime để tăng tốc, không cần tính lại preprocessing.\n"]},
        {"cell_type": "code", "id": "restore-results", "metadata": {}, "execution_count": None, "outputs": [], "source": save_restore_source.splitlines(True)}]}
(SAVE_DRIVE_DIR / "RESTORE_RESULTS.ipynb").write_text(json.dumps(save_restore_nb, ensure_ascii=False, indent=1), encoding="utf-8")
(SAVE_DRIVE_DIR / "RESTORE.md").write_text(
    "Mở RESTORE_RESULTS.ipynb để xem kết quả, không cần GPU, train hoặc search lại.\n"
    "main_with_outputs.ipynb là snapshot notebook nếu lấy được từ Colab; executed_code_history.json không chứa output và không phải notebook Run all sạch.\n"
    "artifacts chứa toàn study (12 best/last checkpoints, 47 ứng viên decoder/ensemble khi study hoàn tất), selected_pipeline và các run nguồn.\n"
    "cache_index_drive.csv chứa đường dẫn cache đã sao chép; TRAIN_RMS và preprocessing trong configs.json. Cache không cần fit lại.\n"
    "best.pt dùng inference; last.pt dùng resume optimizer/RNG theo recipe gốc. Không cần resume run đã hoàn tất.\n"
    "Không snapshot toàn bộ RAM/GPU. Muốn tiếp tục training cần dựng lại class/hàm từ notebook và đúng config; đây không phải full process restore.\n"
    "Dữ liệu radar gốc vẫn ở DATA_ROOT trên Drive, không nhân đôi toàn dataset. Backup không xóa hoặc đổi artifacts gốc.\n",
    encoding="utf-8")
save_known = {record["path"]: record for record in save_records}
save_inventory = []
for save_file in sorted(SAVE_DRIVE_DIR.rglob("*")):
    if save_file.is_file():
        save_relative = str(save_file.relative_to(SAVE_DRIVE_DIR))
        save_inventory.append(save_known.get(save_relative) or {"path": save_relative, "bytes": save_file.stat().st_size, "sha256": drive_sha256(save_file)})
save_manifest = {"status": "completed_with_warnings" if save_warnings else "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
    "cache_saved": SAVE_SIGNAL_CACHE, "full_notebook_saved": save_notebook_full, "warnings": save_warnings,
    "python": platform.python_version(), "torch": str(torch.__version__), "files": save_inventory,
    "selected_candidate": save_pipeline["candidate"], "mean_event_f1": save_pipeline["report"]["ranking_score"]["f1_mean"],
    "seconds": time.perf_counter() - save_started}
save_manifest_path = SAVE_DRIVE_DIR / "backup_manifest.json"
save_manifest_path.write_text(json.dumps(save_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
if json.loads(save_manifest_path.read_text(encoding="utf-8")) != save_manifest:
    raise IOError("Không đọc lại được manifest.")
print(f"BACKUP VERIFIED | {len(save_inventory)} files | cache={SAVE_SIGNAL_CACHE} | notebook={save_notebook_full}")
print("Open later:", SAVE_DRIVE_DIR / "RESTORE_RESULTS.ipynb")
print(f"Selected: {save_pipeline['candidate']} | mean F1={save_manifest['mean_event_f1']:.5f}")
for save_warning in save_warnings:
    print("LƯU Ý:", save_warning)
