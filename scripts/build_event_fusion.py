"""Build only the new event-level fusion notebook; refuse executed destinations."""
import ast
import hashlib
import json
from pathlib import Path

from build_ensemble_audit import sources as audit_sources
from build_ensemble_retrain import definitions

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/experiments/04_event_level_fusion.ipynb"
NOTES = ROOT / "reports/research/event_fusion_protocol_v1.md"


def read(name):
    return (ROOT / "notebooks/cells" / name).read_text(encoding="utf-8")


def postprocessing_library():
    return ("from pathlib import Path\nimport hashlib\nimport json\nimport math\nimport numpy as np\nimport pandas as pd\nimport torch\n\n"
            + definitions("training04_evaluation_pipeline.py", ["decode_probabilities"])
            + "\n" + read("event_fusion_core.py") + "\n" + read("event_fusion_replay.py"))


def sources():
    setup = audit_sources()[0]
    old_path = 'DATA_ROOT.parent / "audit_reports" / "ensemble_context_comparison" / RUN_ID'
    assert setup.count(old_path) == 1
    setup = setup.replace(old_path, 'DATA_ROOT.parent / "event_fusion_experiments" / RUN_ID')
    setup = setup.replace("PLOT_SIGNAL = True", "PLOT_SIGNAL = False").replace("MAX_CASE_FIGURES = 12", "MAX_CASE_FIGURES = 6")
    setup += "\n" + read("event_fusion_core.py")
    code = [setup, read("event_fusion_protocol.py"), read("ensemble_audit_load.py"),
            read("event_fusion_run.py"), read("event_fusion_analysis.py"),
            read("event_fusion_plots.py"), read("event_fusion_export_report.py")]
    library = postprocessing_library()
    notes = NOTES.read_text(encoding="utf-8")
    archive = "# Source archive, not standalone entry point: embedded EF_* payloads are provided by the notebook.\n" + "\n\n".join(code)
    digest = hashlib.sha256((archive + library + notes).encode()).hexdigest()
    code[0] += f"\nEF_IMPLEMENTATION_SHA256 = {digest!r}\nEF_SOURCE_ARCHIVE = {archive!r}\nEF_POSTPROCESSING_LIBRARY = {library!r}\nEF_RESEARCH_NOTES = {notes!r}\n"
    return code


INTRO = """# Event-level context rescue — 9 cấu hình cố định

Notebook mới, không sửa các notebook/run đã có. **CPU → Run all**; không train lại, không cần runtime cũ.
Cần study context-state và published validation H5 trên Drive. Sửa `DATA_ROOT`/`STUDY_DIR` ở cell đầu nếu đã di chuyển.

## Vì sao làm thí nghiệm này?

Audit vừa rồi cho thấy context tìm được một số cú té mà ensemble cũ bỏ sót, nhưng trộn probability có thể làm chúng
tụt dưới ngưỡng .8. Ta thử **giữ event gốc + thêm event context độc lập**, thay vì chỉ trung bình xác suất.
Đây là giả thuyết cần kiểm tra, **chưa có điểm mới**, không đảm bảo vượt .82385.

## Chốt trước khi chạy

- Ba control: old E35, context D08, blend E35.
- Sáu policy: anchor {old, blend} × gate {none, single strong, dual moderate}; không mở thêm grid.
- Giữ nguyên biên anchor; chỉ thêm context D08 không overlap. Gate tính trên proposal, không dùng GT.
- Score ưu tiên anchor trước context, bảo toàn thứ tự matching cũ. Score này là **ranking**, không phải xác suất.
- Objective BTC: mean event F1 @tIoU .1/.3/.5, ignore-flagged; control được phép thắng.
- Protocol viết trước chấm fusion, nhưng dựa trên audit development đã xem, không phải blind preregistration.

Không có GPU training/inference mới. Hash CIR trên Drive có thể mất vài phút; log từng stream.
Notebook xuất mọi kết quả, kể cả âm, audit từng proposal/GT, hình xác suất thật và báo cáo tiếng Việt.
Không fit lại scaler; không đưa validation vào loss; không đổi dữ liệu/checkpoint/decoder nguồn.

## Lưu trữ và đọc kết quả

Mọi output nằm ở `ABC2027/event_fusion_experiments/<UTC timestamp>/`, **không chỉ /content**.
`REPORT.md` là báo cáo chính; `research_protocol.md` chứa lịch sử/giả thuyết/phương pháp/giới hạn để viết báo cáo.
Chỉ khi có `completion.json` với COMPLETE mới coi là chạy xong.
Cuối notebook xuất bản sao sáu checkpoint + rule + CSV + module + checksum + notebook replay.
`restore_cached_validation.ipynb` tái tạo CSV validation đã lưu, **không phải inference test mới**.
Module `ef_apply_selected` nhận probabilities label-free cho dữ liệu mới; cần nối member inference trước khi dùng test.

Đây là thí nghiệm rescue-only: không loại FP anchor, không sửa biên. Development đã dùng nhiều vòng chọn cấu hình;
điểm/leave-one-stream-out không phải test hoặc CV độc lập. Không gửi submission tự động.
"""


def main():
    if DESTINATION.exists():
        previous = json.loads(DESTINATION.read_text(encoding="utf-8"))
        if previous.get("metadata", {}).get("event_fusion") != "v1" or any(
            c.get("outputs") or c.get("execution_count") is not None for c in previous["cells"]):
            raise RuntimeError("Refusing to replace an executed/user notebook")
    titles = ["Thiết lập Drive và hàm xử lý", "Ghi protocol cố định trước khi chấm fusion",
              "Kiểm tra artifacts và tái lập control", "Chạy sáu policy, bảo toàn anchor và xếp hạng",
              "Phân tích đầy đủ TP/FP/FN, gate, kiểu té và stream", "Hình dễ đọc từ probabilities đã lưu",
              "Xuất bundle, kiểm thử replay và lưu báo cáo hoàn chỉnh"]
    cells = [{"cell_type": "markdown", "id": "ef-intro", "metadata": {}, "source": INTRO.splitlines(True)}]
    for i, (title, source) in enumerate(zip(titles, sources()), 1):
        ast.parse(source)
        cells.extend([{"cell_type": "markdown", "id": f"ef-title-{i}", "metadata": {}, "source": [f"## {i}. {title}\n"]},
                      {"cell_type": "code", "id": f"ef-code-{i}", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(True)}])
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "event_fusion": "v1", "language_info": {"name": "python"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Created {DESTINATION}: 7 executable cells; no previous notebooks modified")


if __name__ == "__main__":
    main()
