"""Build the read-only input/signal/error analysis notebook for the best 0.83204 pipeline."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "notebooks" / "cells"
DESTINATION = ROOT / "notebooks" / "analysis" / "06_latest083_input_signal_error_analysis.ipynb"


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def sources():
    code = [
        read("latest083_analysis_setup.py"),
        read("latest083_analysis_input.py"),
        read("latest083_analysis_patterns.py"),
        read("latest083_analysis_radar.py"),
        read("latest083_analysis_architecture.py"),
        read("latest083_analysis_errors.py"),
        read("latest083_analysis_summary.py"),
    ]
    archive = "\n\n".join(code)
    digest = hashlib.sha256(archive.encode()).hexdigest()
    code[0] += f"\nANALYSIS_IMPLEMENTATION_SHA256 = {digest!r}\n"
    code[0] += "(AUDIT_DIR / 'analysis_source.py').write_text(" + repr(archive) + ", encoding='utf-8')\n"
    return code


INTRO = """# Phân tích input và lỗi của baseline tốt nhất 0,83204

Notebook này thực hiện đúng sáu yêu cầu phân tích: **input → pattern tín hiệu → từng radar → kiến trúc → case lỗi → điểm yếu và thí nghiệm**.
Nguồn duy nhất là pipeline đã train bởi `notebooks/baselines/04_latest_083204_train.ipynb`.

## Không được nhầm mốc baseline

- **Nguồn chính:** 4 base CNN–TCN + 2 context CNN–TCN + event rescue, development mean event F1 khoảng **0,83204**.
- Không thay bằng baseline lịch sử 0,72 hoặc ensemble E35 0,81771.
- Cell đầu tự tìm run `latest_event_rescue_*` có `completion.json=COMPLETE`, kiểm tra candidate, 6 checkpoint, manifest, evaluator và điểm đã lưu.
- Nếu có nhiều lần chạy đúng notebook, notebook chọn artifact COMPLETE có điểm cao nhất để phân tích và ghi rõ đường dẫn nguồn.

## Quy tắc phương pháp

1. Không train, không gọi optimizer, không đổi decoder, không chọn lại winner.
2. Validation chỉ dùng phân tích lỗi. Không đưa validation vào RMS, scaler, sampler hoặc model fit.
3. CIR được xử lý liên tục từ đầu stream để EMA không bị reset tại crop minh họa.
4. Composition/action metadata chỉ nối vào **sau** khi prediction đã cố định, phục vụ audit false alarm.
5. Mỗi kết luận tách thành **bằng chứng đo được** và **giả thuyết cần thí nghiệm**.
6. Radar RMS/correlation/dominance không được diễn giải thành causal model importance nếu chưa có ablation.

## Chi phí và đầu ra

CPU đủ dùng. Notebook đọc 5 stream validation, tạo trace gọn trên Drive; lần đầu có thể mất vài phút.
Mọi CSV, hình và báo cáo lưu tại:
`ABC2027/audit_reports/latest083_input_signal_error/<timestamp>/`.

Hoàn tất chỉ khi có `completion.json` với `status=COMPLETE`. Notebook không sửa artifacts nguồn và không tạo submission.
"""

SECTIONS = [
    ("Khóa đúng baseline tốt nhất và evaluator", """**Quy trình.** Tìm run hoàn tất của notebook 0,83204, kiểm tra manifest/checkpoint family, nạp probability và prediction đã chốt, rồi chấm lại bằng evaluator đi kèm bundle.

**Cách đọc kết quả.** Đường dẫn run, score và TP/FP/FN phải trùng artifacts nguồn. Nếu lệch, notebook dừng trước mọi phân tích.
"""),
    ("Biểu diễn input và cửa sổ thật", """**Quy trình.** Tái tạo EMA residual và frame difference liên tục từ CIR thật. Chọn một ca Chute04 khó, vẽ 8 giây gồm 2 giây context trái, 4 giây core và 2 giây context phải; chồng GT, prediction và probability.

**Cách đọc kết quả.** Vùng vàng là 200 frame được giữ/tính loss. Hai vùng context được CNN nhìn thấy nhưng không đóng góp trực tiếp vào loss hoặc output stream.
"""),
    ("Pattern trước, trong và sau té", """**Quy trình.** Với mọi GT và false alarm, đo RMS/peak trước 2 giây, trong interval và sau 2 giây; đối chiếu TP, FN, FP và action metadata của false alarm.

**Cách đọc kết quả.** Tỷ lệ `during/pre > 1` nghĩa tín hiệu mạnh hơn nền ngay trước đó. Đây là mô tả, chưa phải bằng chứng nguyên nhân model quyết định.
"""),
    ("Thống kê và tương quan ba radar", """**Quy trình.** Đo peak/ratio theo radar và loại té, radar dominant/weak, số radar vượt P95 nền diagnostic, tương quan zero-lag và best-lag ±1 giây.

**Cách đọc kết quả.** Radar mạnh ở một ca không nhất thiết quan trọng nhất với CNN. Chỉ ablation cố định recipe trên train/OOF mới kiểm tra đóng góp bổ sung.
"""),
    ("Kiến trúc baseline và biến đổi tensor", """**Quy trình.** Đọc thật 6 checkpoint từ selected_pipeline, đếm tham số và lập bảng shape qua shared CNN, concat radar, TCN, head và nhánh context.

**Cách đọc kết quả.** Trục time giữ 400 frame xuyên suốt encoder; trục signal giảm 368→92→23→12→4; output 400 logits nhưng core chỉ có 200 frame.
"""),
    ("Xuất FN, FP và lỗi biên", """**Quy trình.** Dùng đúng one-to-one matching của evaluator tại tIoU 0,3/0,5. Xuất bảng lỗi và tối đa 12 hình case gồm ba radar, GT, ignore, prediction và probability.

**Cách đọc kết quả.** `reason_evidence` là hình học/probability đã đo. `hypothesis_not_proven` chỉ là câu hỏi cho thí nghiệm, không phải kết luận.
"""),
    ("Tổng kết điểm yếu và thí nghiệm có căn cứ", """**Quy trình.** Gộp lỗi theo loại té, thời lượng, tín hiệu và boundary; ưu tiên thí nghiệm theo đúng bằng chứng vừa đo; lưu REPORT, source và manifest.

**Cách đọc kết quả.** Mỗi đề xuất có evidence, protocol chống leakage và tiêu chí thành công. Không có đề xuất nào được coi là cải thiện trước khi chạy paired experiment.
"""),
]


def main():
    code = sources()
    if len(code) != len(SECTIONS):
        raise AssertionError("Section/source mismatch")
    cells = [{"cell_type": "markdown", "id": "a83-analysis-intro", "metadata": {}, "source": INTRO.splitlines(True)}]
    for index, ((title, explanation), source) in enumerate(zip(SECTIONS, code), 1):
        ast.parse(source)
        cells.extend([
            {"cell_type": "markdown", "id": f"a83-analysis-title-{index}", "metadata": {},
             "source": (f"## {index}. {title}\n\n" + explanation).splitlines(True)},
            {"cell_type": "code", "id": f"a83-analysis-code-{index}", "metadata": {},
             "execution_count": None, "outputs": [], "source": source.splitlines(True)},
        ])
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {
            "latest083_input_signal_error_analysis": "v1",
            "source_training_notebook": "notebooks/baselines/04_latest_083204_train.ipynb",
            "accelerator": "CPU",
            "language_info": {"name": "python"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
    }
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if old.get("metadata", {}).get("latest083_input_signal_error_analysis") != "v1" or any(
            cell.get("outputs") or cell.get("execution_count") is not None for cell in old["cells"]
        ):
            raise RuntimeError("Refusing to overwrite executed/user notebook")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Created {DESTINATION}: {len(code)} executable cells; baseline training notebook untouched")


if __name__ == "__main__":
    main()
