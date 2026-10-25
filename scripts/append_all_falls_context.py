"""Append context-analysis cells without changing existing sources or outputs."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = [
('prepare', '8. Mở rộng sang toàn bộ kiểu té', 'Nếu runtime còn sống, chạy tiếp từ đây sau phần 7. Nếu đã reset, Run all để dựng lại biến và dùng cache. Các cell mới độc lập về kết quả: không sửa output cũ, không train hoặc tuning. Toàn bộ bảng/hình mới lưu vào thư mục con trên Drive.'),
('traces', '9. Chuỗi đặc trưng gọn trên toàn stream', 'Đọc lại raw CIR một lượt để lấy trace liên tục cho mọi vị trí, giữ trạng thái EMA từ đầu stream. Cache gọn trên Drive; lần sau bỏ qua nguồn không đổi và kiểm tra checksum. Không tạo cache tensor CIR đầy đủ. P95 hoạt động fit chỉ trên train ngoài mọi nhãn fall ±2s. Muốn ép đọc lại raw, đổi version; kiểm tra resume dựa trên path/size/mtime/config và checksum cache, không rehash raw mỗi lần.'),
('windows', '10. Đối chứng ngẫu nhiên, khó và cửa sổ trượt', 'Mỗi event evaluable ở cả bốn kiểu có control cùng stream/thời lượng: một ngẫu nhiên, một gần nhất theo năng lượng ba radar. Toàn cửa sổ control tránh mọi fall ±2s. Control có thể tái sử dụng; ghi số lần, không xem là mẫu độc lập. Lấy toàn bộ FP của các candidate ở tIoU .3; FP có thể chồng GT, không mặc định negative sạch. Grid core 4s stride 2s ±4s context được tạo không dựa vào GT; các nhãn audit gắn sau.'),
('descriptors', '11. Diễn biến thời gian, range và phối hợp radar', 'Đo đa thang 0.2/0.5/1/2s, đỉnh/nhịp chuyển động, thay đổi trước–sau, phân bố bốn vùng range, centroid theo thời gian và tương quan/độ lệch radar. Smoothing dùng cả tương lai, phục vụ phân tích offline; không phải độ trễ online. Lag dương nghĩa radar thứ hai chậm hơn radar thứ nhất theo tương quan; không diễn giải thành vận tốc. Bỏ lag search trên grid để giảm chi phí. Train không có prediction nên không gọi train là TP/FN.'),
('compare', '12. So sánh có phân tầng, không trộn kiểu té', 'Bảng tách loại té/dataset/TP-FN/junction. So sánh cặp với control, rồi tìm ví dụ train gần nhất cùng loại/vị trí bằng scaler fit chỉ trên train. Khoảng cách là gợi ý xem hình, không phải xác suất OOD. Thời lượng hàng xóm được báo riêng, không khẳng định đã match thời lượng. Không chọn đặc trưng hay architecture bằng p-value hàng loạt trên validation.'),
('evidence', '13. Hồ sơ ca lỗi và gói kết quả đầy đủ', 'Mỗi kiểu chọn tối đa một TP và một FN theo p_max thấp nhất, cộng bốn FP score cao của ensemble35; đây là chọn có chủ đích. Mở ca khác bằng deep_plot("gt_0378"). Lưu hình và toàn bộ CSV vào ZIP trên Drive để gửi đọc, tránh mất các bảng không hiển thị trong output notebook. Các bảng GT-aligned chỉ giải thích; chỉ các đặc trưng cửa sổ grid không phụ thuộc biên GT mới là ứng viên dùng khi test, và chưa được kiểm chứng cải thiện.'),
]

def new_cells():
    source = (ROOT/'notebooks/cells/all_falls_context_audit.py').read_text(encoding='utf-8')
    chunks = {}
    for block in source.split('# %% ')[1:]:
        name, body = block.split('\n', 1)
        chunks[name.strip()] = body
    cells = []
    for name, title, note in SECTIONS:
        ast.parse(chunks[name])
        cells.extend([
            {'cell_type':'markdown','id':f'all-falls-{name}-help','metadata':{},'source':('## '+title+'\n\n'+note+'\n').splitlines(True)},
            {'cell_type':'code','id':f'all-falls-{name}','metadata':{},'source':chunks[name].splitlines(True),'execution_count':None,'outputs':[]}])
    return cells

def main():
    path = ROOT/'notebooks/analysis/02_fall_error_analysis.ipynb'
    original = path.read_bytes()
    nb = json.loads(original)
    split = next((i for i,c in enumerate(nb['cells']) if c.get('id','').startswith('all-falls-')), len(nb['cells']))
    if any(c.get('outputs') for c in nb['cells'][split:]):
        raise RuntimeError('Phần mở rộng có output; không ghi đè.')
    preserved = nb['cells'][:split]
    nb['cells'] = preserved + new_cells()
    backup = ROOT/'tmp/notebook_backups'/('chute04_before_context_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.ipynb')
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup)
    if path.read_bytes() != original:
        raise RuntimeError('Notebook vừa thay đổi; dừng để bảo vệ outputs.')
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    assert json.loads(path.read_text(encoding='utf-8'))['cells'][:split] == preserved
    print(f'PASS: preserved {split} cells including outputs; appended 6 code cells. Backup: {backup}')

if __name__=='__main__':
    main()
