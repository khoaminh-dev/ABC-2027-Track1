"""Package the selected 0.81771 ensemble; never overwrite the training notebooks."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks/cells"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def definitions(name, selected):
    source = read(name)
    tree = ast.parse(source)
    return '\n\n'.join(ast.get_source_segment(source, node) for node in tree.body
                         if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in selected)


def sources():
    helpers = definitions("training03_model_smoke.py", {"ChannelLayerNorm", "TemporalBlock", "FallTemporalNet"})
    helpers += '\n\n' + definitions("training02_prepare_cache.py", {"feature_chunk"})
    helpers += '\n\n' + definitions("training04_evaluation_pipeline.py", {"decode_probabilities", "write_and_score_events", "metric_row", "state_fingerprint"})
    helper_imports = 'import math\nimport time\nimport gc\nimport shutil\nfrom torch import nn\nfrom torch.utils.data import Dataset, DataLoader\nfrom scipy.signal import lfilter\n'
    code = [read("baseline_latest_setup.py"), helper_imports + helpers + '\n\n' + read("baseline_latest_artifacts.py"),
            read("baseline_latest_inference.py"), read("baseline_latest_validate.py"), read("baseline_latest_export.py")]
    digest = hashlib.sha256('\n\n'.join(code).encode()).hexdigest()
    code[0] = f'LATEST_IMPLEMENTATION_SHA256 = "{digest}"\n' + code[0]
    bundled = list(code)
    code[0] = f'LATEST_NOTEBOOK_SOURCES = {bundled!r}\n' + code[0]
    return code


def main():
    intro = """# Baseline latest — ensemble_35, development mean event F1 0.81770833

**Mục đích:** khôi phục đúng bốn checkpoint đã thắng trong main, chạy lại từ CIR validation,
đối chiếu probability/CSV/evaluator rồi lưu một gói baseline độc lập lên Drive.
Không train lại, không quét decoder, không sử dụng kết quả ignored-supervision.
Điểm 0.81771 là development sau chọn cấu hình nhiều lần, không phải điểm test độc lập.

Chọn GPU và **Run all**. Mặc định đọc `selected_pipeline` của study cũ;
nếu đã di chuyển artifacts, sửa `SELECTED_DIR` và chạy lại. Không tự tìm/chọn một winner khác.
Thiếu checkpoint thì dừng, không tự train hay thay mô hình.

Pipeline: 3 radar × 368 range bins, 50 Hz → EMA residual tau 3 s + frame difference →
RMS đã fit trên train và asinh → bốn shared CNN–TCN → trung bình probability 25% mỗi mô hình →
hysteresis high .80 / low .30 → merge .40 s → minimum duration .20 s.
Input 8 s, core 4 s, ngữ cảnh 2 s mỗi phía: đây không phải detector online nhân quả.
327,213 tham số/mô hình; tổng 1,308,852 tham số.

Không đọc tín hiệu train để fit lại RMS. Nhãn validation chỉ vào evaluator và bảng phân tích,
không vào hàm dự đoán. Giữ nguyên ignore-flagged chính thức.
Mốc tham chiếu @tIoU .3: TP=53, FP=8, FN=14; F1@.1/.3/.5 = .875/.828125/.75.

Kết quả mới và bản sao checkpoint nằm trong `MyDrive/ABC2027/baseline_latest/<run_id>/`;
không sửa main, baseline 0.72 hay study cũ. Cache tín hiệu validation lưu Drive, bản sao runtime để đọc nhanh.
Run all sau khi mất runtime không train lại; cache hợp lệ được dùng lại.
Sai khác CUDA nhỏ được kiểm tra bằng tolerance; nếu CSV/điểm thay đổi, notebook báo lỗi thay vì gắn điểm cũ.

Đây là notebook **khôi phục/inference**, không phải tái huấn luyện từ đầu.
Recipe huấn luyện gốc được lưu trong manifest/study đi kèm nếu còn tại đường dẫn nguồn.
Hàm `latest_predict_folder(...)` ở phần cuối có thể tạo CSV cho thư mục HDF5 không có nhãn;
không tự chạy test và không nộp kết quả ra ngoài.
"""
    titles = ["Thiết lập nguồn checkpoint và nơi lưu Drive", "Dựng kiến trúc, khóa cấu hình và kiểm tra artifacts",
              "Inference từ CIR — không nhận ground truth", "Chạy lại validation và đối chiếu điểm", "Lưu gói baseline và hàm inference cho stream mới"]
    cells = [dict(cell_type="markdown", id="latest-intro", metadata={}, source=intro.splitlines(True))]
    for i, (title, source) in enumerate(zip(titles, sources()), 1):
        ast.parse(source)
        cells.extend([dict(cell_type="markdown", id=f"latest-title-{i}", metadata={}, source=[f"## {i}. {title}\n"]),
                      dict(cell_type="code", id=f"latest-code-{i}", metadata={}, source=source.splitlines(True), execution_count=None, outputs=[])])
    destination = ROOT / "notebooks/baselines/02_ensemble_08177_restore.ipynb"
    if destination.exists():
        old = json.loads(destination.read_text(encoding="utf-8"))
        if old.get("metadata", {}).get("baseline_latest") != "ensemble35_v1" or any(c.get("outputs") or c.get("execution_count") is not None for c in old["cells"]):
            raise RuntimeError("Refusing to replace an executed/user notebook.")
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={"baseline_latest": "ensemble35_v1", "accelerator": "GPU",
              "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    destination.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding="utf-8")
    print(f"Created {destination}: 5 executable cells; restore/inference only")


if __name__ == "__main__":
    main()
