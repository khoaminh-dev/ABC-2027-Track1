"""Append a Drive backup cell, preserving all existing notebook output."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def backup_source():
    directory = ROOT / "notebooks/cells"
    restore = (directory / "main_restore_results.py").read_text(encoding="utf-8")
    source = (directory / "main_save_drive.py").read_text(encoding="utf-8")
    ast.parse(restore)
    return "DRIVE_RESTORE_TEMPLATE = " + repr(restore) + "\n\n" + source


def main():
    path = ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb"
    original = path.read_bytes()
    notebook = json.loads(original)
    kept = []
    for cell in notebook["cells"]:
        if cell.get("id", "").startswith("main-drive-backup-"):
            break
        kept.append(cell)
    if any(c.get("outputs") for c in notebook["cells"][len(kept):]):
        raise RuntimeError("Existing backup cell has output; preserve it before replacement.")
    backup = ROOT / "tmp/notebook_backups" / ("main_before_drive_backup_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".ipynb")
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup)
    source = backup_source()
    ast.parse(source)
    text = """## Lưu toàn bộ study và cache vào Google Drive

Chạy cell này **sau khi search hoàn tất** trong runtime hiện tại. Không Run all lại chỉ để backup. `/content/drive/MyDrive` chính là Drive được mount; `/content/abc2027_training_*` mới là cache tạm sẽ mất khi reset.

Cell giữ nguyên artifacts gốc và tạo một snapshot riêng gồm toàn study, best/last checkpoints, decoder/ensemble results, pipeline được chọn, cấu hình, code/notebook và cache tín hiệu. Mặc định `SAVE_SIGNAL_CACHE=True`: cần thêm khoảng **12.2 GiB + dung lượng study** trên Drive; sao chép và kiểm tra checksum có thể mất nhiều phút. Đừng đóng runtime trước dòng `BACKUP VERIFIED`. Nếu Drive hết quota, giải phóng/nâng dung lượng rồi chạy lại; không coi backup lỗi là đã hoàn tất.

Sau này mở **RESTORE_RESULTS.ipynb** trong thư mục backup để xem bảng điểm, xác suất và cấu hình mà không train/search lại, không cần GPU. Notebook restore chỉ mở artifacts, không tự dựng toàn bộ model/trainer. Nếu cần training tiếp, dùng cache index đã lưu (hoặc copy cache về runtime để đọc nhanh), không phải tiền xử lý lại.

Colab snapshot được lấy trước khi cell backup kết thúc nên không chứa output cuối của chính cell này. Nếu Colab không cho lấy notebook, cell báo rõ; dùng **File → Save a copy in Drive** để giữ đầy đủ notebook và output. Dữ liệu radar gốc đã ở Drive nên không sao chép thêm một bản dataset.
"""
    notebook["cells"] = kept + [
        {"cell_type": "markdown", "id": "main-drive-backup-help", "metadata": {}, "source": text.splitlines(True)},
        {"cell_type": "code", "id": "main-drive-backup-code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(True)},
    ]
    if path.read_bytes() != original:
        raise RuntimeError("Main changed during edit; retry against latest version.")
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["cells"][:len(kept)] == kept
    print(f"PASS: preserved {len(kept)} cells/outputs; appended one Drive backup cell; local backup={backup}")


if __name__ == "__main__":
    main()
