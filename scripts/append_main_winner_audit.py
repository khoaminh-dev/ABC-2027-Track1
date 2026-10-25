"""Build one standalone, CPU-only artifact-audit cell in main."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"


def definition(file, name):
    source = (CELLS / file).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node) + "\n"


def audit_helpers():
    decode = definition("training04_evaluation_pipeline.py", "decode_probabilities").replace("def decode_probabilities(", "def ma_decode(")
    metric = definition("training04_evaluation_pipeline.py", "metric_row").replace("def metric_row(", "def ma_metric(")
    same = definition("training07_error_audit.py", "audit7_assert_same").replace("audit7_assert_same", "ma_assert_same")
    tables = definition("training07_error_audit.py", "audit7_tables").replace("audit7_tables", "ma_tables")
    tables = tables.replace("decoder, rate):", "decoder, rate, theta=0.3):")
    tables = tables.replace('AUDIT7_CONFIG["theta"]', "theta").replace('stream_report["by_theta"]["0.3"]', 'stream_report["by_theta"][f"{theta:.1f}"]')
    assert "AUDIT7_CONFIG" not in tables
    return "\n".join([decode, metric, same, tables])


def audit_source():
    body = (CELLS / "main_winner_audit.py").read_text(encoding="utf-8")
    marker = 'if not Path("/content/drive/MyDrive").is_dir():'
    imports, run = body.split(marker, 1)
    return imports + audit_helpers() + "\n" + marker + run


def main():
    path = ROOT / "notebooks/experiments/01_cnn_tcn_sweep.ipynb"
    original = path.read_bytes()
    notebook = json.loads(original)
    preserved = []
    for cell in notebook["cells"]:
        if cell.get("id", "").startswith("main-winner-audit-"):
            break
        preserved.append(cell)
    if any(c.get("outputs") for c in notebook["cells"][len(preserved):]):
        raise RuntimeError("Audit already has captured outputs; preserve before editing.")
    source = audit_source()
    ast.parse(source)
    backup = ROOT / "tmp/notebook_backups" / ("main_before_winner_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".ipynb")
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup)
    intro = """## Audit phương án thắng — chạy riêng, không train/search lại

Chạy **chỉ cell dưới** sau search, hoặc trong runtime mới. Cell tự mount Drive và nạp evaluator, GT, metadata, các probability/CSV đã lưu; **không cần chạy cell 1, không cần cache CIR hay GPU**. Nếu artifact đã chuyển chỗ, sửa `AUDIT_STUDY_DIR`, `AUDIT_DATA_ROOT`, `AUDIT_BASELINE_DIR` ở đầu phần thực thi.

So sánh baseline lịch sử/D08, single tốt nhất, ensemble 35/34/05. Kiểm tra artifact, decoder/tie-break đủ độ chính xác; chấm lại 12 single và các ensemble đã chọn bằng D08 cố định để tách phần lợi ích hậu xử lý. Đây không phải sweep mới, không chọn decoder mới. Sau đó audit GT/FP/FN, recall loại té, từng stream, biên TP và event được/mất match tại tIoU 0.3/0.5/0.7; chọn tối đa bốn ví dụ xác suất để xem cụ thể.

Kết quả lưu trực tiếp vào `ABC2027/audit_reports/winner_<timestamp>/`, không đổi checkpoint hoặc pipeline đã chọn. Cell chỉ đọc artifact để tính số tham số/dung lượng checkpoint, **chưa đo tốc độ inference hoặc VRAM**. Điểm D08 giữ checkpoint hiện tại nên chưa loại ảnh hưởng của việc chọn checkpoint trên val. Không kết luận cải thiện test độc lập hay nguyên nhân tín hiệu chỉ từ các bảng này.

Backup cũ vẫn giữ kết quả trước audit; thư mục audit mới tự nằm trên Drive. Muốn lưu cả source cell và output mới, dùng **File → Save a copy in Drive** cho main.
"""
    notebook["cells"] = preserved + [
        {"cell_type": "markdown", "id": "main-winner-audit-help", "metadata": {}, "source": intro.splitlines(True)},
        {"cell_type": "code", "id": "main-winner-audit-code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(True)},
    ]
    if path.read_bytes() != original:
        raise RuntimeError("Main changed during assembly; retry.")
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["cells"][:len(preserved)] == preserved
    print(f"PASS: kept {len(preserved)} cells/output; appended one standalone audit cell; backup={backup}")


if __name__ == "__main__":
    main()
