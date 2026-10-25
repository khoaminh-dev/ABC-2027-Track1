"""Append bounded hypothesis diagnostics, preserving all captured notebook outputs."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
SECTIONS=[
('contract','14. Các giả thuyết và hợp đồng kiểm chứng','Runtime còn sống: chạy tiếp từ đây sau phần 13. Nếu reset: Run all, tận dụng cache trên Drive. Đọc đủ cả bốn loại té, TP/FN/FP/ignored và controls; không hứa một phép đo giải quyết được mọi lỗi. Không train, không sửa nhãn, không tự chọn decoder.'),
('probabilities','15. Phân mảnh xác suất, các bước decoder và lệch pha ensemble','Giữ nguyên xác suất/trọng số. Đối chiếu low-only → high-gated → merge → duration để tìm bước đổi overlap; các stage có thể tăng hoặc giảm tIoU và không tương đương matching toàn bộ event. Đo khác biệt thành viên trên cùng đoạn, không dịch thời gian để tối ưu điểm. Peak của đường gần 0 không có ý nghĩa nhận dạng.'),
('ema','16. Junction và bộ nhớ EMA — kiểm tra phản thực','Dùng raw-window cache hiện có, không đọc lại toàn bộ CIR. Với event có incoming boundary trước GT trong cửa sổ, tính chính xác chênh lệch nếu background EMA được reset bằng frame tại boundary. Chỉ định lượng nhạy cảm của đặc trưng, không inference mô hình, không chứng minh junction gây FN. Không áp dụng reset theo metadata khi test. Tỷ lệ sai khác RMS có thể >1 do thành phần tín hiệu giao thoa; không gọi là tỷ lệ năng lượng giả.'),
('features','17. Đặc trưng bổ sung và độ tin cậy range','Tính đồng nhất trên event, control, FP và grid: hoạt động đồng thời radar, entropy bốn vùng range, centroid có điều kiện hỗ trợ năng lượng và không lặp, ngữ cảnh 1/2/4s, biến đổi CIR trước–sau. Các ngưỡng/floor từ train ngoài nhãn fall ±2s, không phải nhiễu vật lý hay SNR. Khi ít frame hợp lệ thì trả NaN và báo số mẫu. Grid không dùng GT khi tính feature, nhưng dùng tương lai nên chỉ phù hợp offline.'),
('specificity','18. Tính phân biệt, đối chứng khó và độ nhạy theo stream','Đánh giá 15 đặc trưng đã chốt, không fit classifier/threshold. Hướng tăng/giảm chốt bằng train; AUC trên grid chỉ là chẩn đoán, không phải event F1 và không phải test độc lập. Không lấy max(AUC,1−AUC) trên val. Loại core chồng ignored khi tạo nhóm đánh giá; nhóm negative chỉ toàn cửa sổ sạch nhãn. Báo thiếu giá trị, control tái sử dụng, phân tầng loại/vị trí và bỏ từng stream; không báo p-value giả định các cửa sổ độc lập.'),
('report','19. Hồ sơ đầy đủ và gói kết quả để đọc','Xuất bảng từng event, tất cả FN/FP của reference, hàng xóm train gần nhất và một TP mỗi kiểu để đối chiếu; hình chọn có chủ đích, không đại diện tỷ lệ lỗi. Figure/CSV/report/manifest và kết quả vòng trước được đóng ZIP trên Drive. Checklist vẫn phân biệt quan sát với nguyên nhân; chỉ sau khi đọc số liệu mới đề xuất thí nghiệm mô hình.'),
]

def new_cells():
    source=(ROOT/'notebooks/cells/all_falls_hypothesis_audit.py').read_text(encoding='utf-8')
    chunks={}
    for part in source.split('# %% ')[1:]:
        key,body=part.split('\n',1)
        chunks[key.strip()]=body
    result=[]
    for key,title,note in SECTIONS:
        ast.parse(chunks[key])
        result.extend([
            {'cell_type':'markdown','id':f'hypothesis-{key}-help','metadata':{},'source':('## '+title+'\n\n'+note+'\n').splitlines(True)},
            {'cell_type':'code','id':f'hypothesis-{key}','metadata':{},'source':chunks[key].splitlines(True),'execution_count':None,'outputs':[]}])
    return result

def main():
    path=ROOT/'notebooks/analysis/02_fall_error_analysis.ipynb'
    original=path.read_bytes(); nb=json.loads(original)
    split=next((i for i,c in enumerate(nb['cells']) if c.get('id','').startswith('hypothesis-')),len(nb['cells']))
    if any(c.get('outputs') for c in nb['cells'][split:]):
        raise RuntimeError('Phần mới đã có output; không ghi đè.')
    preserved=nb['cells'][:split]
    backup=ROOT/'tmp/notebook_backups'/('chute04_before_hypotheses_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.ipynb')
    backup.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,backup)
    nb['cells']=preserved+new_cells()
    if path.read_bytes()!=original:
        raise RuntimeError('Notebook vừa thay đổi, dừng để bảo vệ output.')
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    assert json.loads(path.read_text(encoding='utf-8'))['cells'][:split]==preserved
    print(f'PASS: preserved {split} cells/output; appended sections 14–19; backup={backup}')

if __name__=='__main__':
    main()
