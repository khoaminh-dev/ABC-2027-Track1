"""Create a NEW read-only-artifact analysis notebook; never modify training notebooks."""
import ast
import json
from pathlib import Path
from build_ensemble_retrain import definitions

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/analysis/03_ensemble_context_error_audit.ipynb"


def read(name):
    return (ROOT / 'notebooks/cells' / name).read_text(encoding='utf-8')


def sources():
    helpers = definitions('training04_evaluation_pipeline.py', ['decode_probabilities', 'write_and_score_events', 'metric_row'])
    helpers += definitions('training02_prepare_cache.py', ['feature_chunk'])
    return [read('ensemble_audit_setup.py') + '\nPRED_COLUMNS = ["stream_id", "t_start", "t_end", "score"]\n' + helpers + '\n' + read('ensemble_audit_helpers.py'),
            read('ensemble_audit_load.py'), read('ensemble_audit_tables.py'), read('ensemble_audit_plots.py'), read('ensemble_audit_summary.py')]


INTRO = """# Audit lỗi: ensemble 0,81771 — context mean — blend 0,82385

**Notebook mới, độc lập. Không train; không sửa notebook/checkpoint hiện có.**
CPU → kiểm tra `DATA_ROOT`, `STUDY_DIR` → **Run all**. Không cần chạy lại main hoặc các notebook train.
Mặc định đọc study `context_state_27d7d2cfc24d83e87dfa` đã hoàn tất và bundle `selected_pipeline` của study đó.
Không cần giữ runtime cũ. Cần các H5 validation và artifacts trên Drive còn nguyên.

## Câu hỏi cần trả lời

1. Context cứu được những GT nào, và blend có giữ được các ca đó không?
2. Bộ thắng F1 ít FP hơn nhưng mất TP nào? Riêng Chute04 và các loại khác ra sao?
3. FN thuộc nhóm xác suất thấp, có activation nhưng không có event, overlap/tIoU thấp hay cạnh tranh matching?
4. Biên có thực sự tốt hơn khi so **trên cùng GT đều match**, không so hai tập TP khác nhau?
5. Các mô hình thành viên có bất đồng hoặc lệch thời điểm peak khiến xác suất trung bình bị hạ không?

Ba operating point thực tế: `old__E35`, `context__D08`, `blend__E35`.
Ngoài ra chấm đủ ma trận **3 family × 2 decoder đã chốt trước**, giúp phân biệt thay đổi mô hình và decoder.
Đây là đọc lại sáu cấu hình đã có trong leaderboard, **không sweep mới/không chọn lại winner**.
Blend có 4 old member × .1875 và 2 context member × .125; context mean có 2 member × .5.

## Độ tin cậy và giới hạn

Kiểm tra checksum bundle, fingerprint weights, RMS/scaler, metadata/evaluator, xác suất và CSV đã lưu.
Mặc định hash cả CIR validation. Matching TP/FP/FN lấy nguyên từ evaluator BTC, evaluable ưu tiên trước ignore ±2 s.
Những bảng FP đối chiếu giữa bộ là **overlap hình học nhiều-đối-nhiều**, không giả vờ là cùng một prediction.
Biểu đồ probability là dữ liệu đã lưu của model; tín hiệu radar tính từ **published CIR thật** với EMA liên tục từ đầu stream.
Không dựng tín hiệu giả, không reset EMA tại crop minh họa, không dùng source LIARA.
RMS/train RMS không phải SNR; p_max trong GT không phải event score; peak lệch không chứng minh nguyên nhân vật lý.
GT và thông tin loại té chỉ dùng phân tích. Không thêm validation vào train hay fit lại scaler.

Tất cả 67 GT evaluable được phân tích (nếu đúng release), mọi prediction được phân loại tại tIoU .3/.5.
Chọn tối đa 12 hình lớn, một ca/một file; có nhận xét định lượng dưới từng hình. Ca chọn có chủ đích, không đại diện tỷ lệ lỗi.
Đặt `PLOT_SIGNAL=False` nếu chỉ cần probability; đặt `MAX_CASE_FIGURES` nhỏ hơn để xem ít hình.
CPU đủ dùng; đọc/hash CIR trên Drive có thể mất vài phút. Không gọi optimizer, không inference lại network.

Kết quả mới lưu vào `ABC2027/audit_reports/ensemble_context_comparison/<timestamp>/`:
metrics, recall từng loại/dataset/stream, GT transitions, FP correspondence, common-TP boundary errors,
probability/member disagreement, hình, `README.md` có nhận xét và manifest.
Chạy lại tạo thư mục báo cáo mới; không ghi vào study nguồn. Không tự gửi submission.
Validation đã dùng chọn cấu hình nhiều lần; điểm và kiểm tra leave-one-stream-out **không phải test/CV độc lập**.
"""


def main():
    code = sources()
    titles = ['Thiết lập đường dẫn và hàm phân tích', 'Đối chiếu artifacts, tái dựng ba family và chấm sáu cấu hình cố định',
              'Phân tích đầy đủ GT, FP/FN, biên và độ nhạy theo stream', 'Biểu đồ so sánh và các ca minh họa từ dữ liệu thật',
              'Nhận xét, hướng kiểm tra và lưu báo cáo Drive']
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'id': 'audit-intro', 'source': INTRO.splitlines(True)}]
    for i, (title, source) in enumerate(zip(titles, code)):
        ast.parse(source)
        cells.extend([{'cell_type': 'markdown', 'metadata': {}, 'id': f'audit-title-{i}', 'source': [f'## {i+1}. {title}\n']},
                      {'cell_type': 'code', 'metadata': {}, 'id': f'audit-code-{i}', 'execution_count': None, 'outputs': [], 'source': source.splitlines(True)}])
    if DESTINATION.exists():
        old = json.loads(DESTINATION.read_text(encoding='utf-8'))
        if old.get('metadata', {}).get('ensemble_context_audit') != 'v1' or any(c.get('outputs') or c.get('execution_count') is not None for c in old['cells']):
            raise RuntimeError('Refusing to replace an executed/user notebook')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells, 'metadata': {
        'ensemble_context_audit': 'v1', 'language_info': {'name': 'python'},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}}
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'Created {DESTINATION}: 5 executable cells; training notebooks untouched')


if __name__ == '__main__':
    main()
