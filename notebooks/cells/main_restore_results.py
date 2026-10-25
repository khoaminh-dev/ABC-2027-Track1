from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from IPython.display import display
from google.colab import drive

BACKUP_DIR = Path(__BACKUP_PATH_JSON__)
VERIFY_CACHE_HASHES = False
if not Path("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
manifest = json.loads((BACKUP_DIR / "backup_manifest.json").read_text(encoding="utf-8"))
if manifest["status"] not in ["completed", "completed_with_warnings"]:
    raise RuntimeError("Backup chưa hoàn tất.")
for record in manifest["files"]:
    path = (BACKUP_DIR / record["path"]).resolve()
    if not path.is_relative_to(BACKUP_DIR.resolve()) or not path.is_file() or path.stat().st_size != record["bytes"]:
        raise IOError(f"File thiếu hoặc sai size: {record['path']}")
    if VERIFY_CACHE_HASHES or Path(record["path"]).parts[0] != "cache":
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != record["sha256"]:
            raise IOError(f"Checksum mismatch: {record['path']}")
paths = json.loads((BACKUP_DIR / "paths.json").read_text(encoding="utf-8"))
configs = json.loads((BACKUP_DIR / "configs.json").read_text(encoding="utf-8"))
STUDY_DIR = Path(paths["study_copy"])
if not STUDY_DIR.resolve().is_relative_to(BACKUP_DIR.resolve()):
    raise ValueError("Study path ngoài backup; cập nhật paths.json nếu bạn di chuyển backup.")
FINAL_DIR = STUDY_DIR / "selected_pipeline"
pipeline = json.loads((FINAL_DIR / "pipeline.json").read_text(encoding="utf-8"))
leaderboard = pd.read_csv(STUDY_DIR / "decoder_ensemble_search" / "leaderboard.csv")
with np.load(FINAL_DIR / "validation_probabilities.npz", allow_pickle=False) as saved:
    VAL_PROBABILITIES = {sid: saved[sid].copy() for sid in saved.files}
validation_predictions = pd.read_csv(FINAL_DIR / "validation_predictions.csv")
TRAIN_RMS = np.asarray(configs["TRAIN_RMS"], dtype=np.float64)
PREPROCESS = configs["PREPROCESS"]
cache_index_drive = pd.read_csv(BACKUP_DIR / "cache_index_drive.csv") if manifest["cache_saved"] else None
print(f"RESTORED | {pipeline['candidate']} | mean event F1={pipeline['report']['ranking_score']['f1_mean']:.5f} | train/search steps: 0")
display(leaderboard.head(15).round(5))
display(pd.DataFrame(pipeline["members"]))
print("Decoder:", pipeline["decoder"])
print("Artifacts checksum PASS; cache:", "SHA-256 verified" if VERIFY_CACHE_HASHES else "size checked; SHA-256 verified at backup creation")
print("Đã mở kết quả và cấu hình; chưa dựng lại model/dataloader hay toàn bộ runtime.")
