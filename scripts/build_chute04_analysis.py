"""Assemble a self-contained Colab notebook; never alter main or baseline."""
import ast
import json
from pathlib import Path
from append_main_winner_audit import audit_helpers, definition

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = [
('setup', '1. Thiết lập và kiểm tra nguồn', 'Chạy từ đầu trên Colab CPU. Sửa các đường dẫn Drive nếu đã di chuyển artifacts. Không cần chạy main/baseline. Không nạp checkpoint hay huấn luyện.'),
('artifacts', '2. Đối chiếu kết quả và phân nhóm lỗi', 'Giữ nguyên decoder của từng phương án. Đánh giá toàn bộ validation bằng evaluator chính thức rồi mới lọc Chute04. D1 thiếu sẽ được báo rõ. Bỏ min-duration chỉ là phép kiểm tra tác động một bước decoder, không phải sweep.'),
('inventory', '3. Hồ sơ toàn bộ Chute04 và nhóm đối chứng', 'Bao gồm cả ignored, nhưng không chấm chúng như negative. Đo các kiểu té khác để đối chiếu. Chọn một control cùng stream, gần bằng thời lượng cho mỗi Chute04 evaluable; toàn cửa sổ tránh mọi nhãn fall ±2s. Control không đồng nghĩa ADL đã xác nhận. Không chọn theo lỗi hoặc biên độ. Source metadata chỉ dùng audit.'),
('signals', '4. Đọc tín hiệu thật và lưu cache Drive', 'Lần đầu đọc liên tục 18 stream để giữ đúng trạng thái EMA từ đầu stream; chỉ lưu các cửa sổ cần xem. Có thể tốn thời gian I/O Drive; không cần cache toàn bộ 12 GiB. Chạy lại sẽ kiểm tra checksum cache và nguồn path/size/mtime, rồi bỏ qua stream hoàn tất. Nếu sửa raw mà giữ cả size/mtime, đổi CFG.version để ép tính lại. Không ghi đè artifacts training.'),
('features', '5. Đo đặc trưng có thể giải thích', 'Đo riêng pre/core/post, từng radar: RMS, đỉnh/tốc độ tăng, thời gian hoạt động, phân bố năng lượng theo range bin, frame lặp. Thêm tương quan radar, mức phụ thuộc radar và thay đổi CIR trước–sau. Ngưỡng mô tả hoạt động fit chỉ từ control train. Đây không phải SNR/Doppler. Biên pha dựa trên GT chỉ phục vụ điều tra; khi test phải tính trên cửa sổ không biết trước vị trí té.'),
('plots', '6. Xem toàn bộ Chute04 validation evaluable', 'Mỗi event là một hình lớn riêng, ba cột radar, gồm CIR trung bình, hai heatmap, RMS và xác suất. Lưu tất cả hình, mặc định chỉ hiển thị bốn. Hai loại heatmap có thang riêng dùng chung giữa ca/radar, lấy từ train; giá trị vượt giới hạn chỉ bão hòa màu. RMS chung trục giữa radar trong cùng ca. Đỏ: GT evaluable; xám: ignored ±2s; nét đứt: event đang xem. Train không có probability trong notebook này, không suy đoán TP/FN. Muốn mở ca bất kỳ: `plot_case(window_table.set_index("window_id").loc["gt_0387"].to_dict() | {"window_id": "gt_0387"}, True)`.'),
('comparisons', '7. Đối chiếu, bằng chứng và câu hỏi còn mở', 'Biểu đồ hiển thị từng event và trung vị, kèm số mẫu. Bảng riêng phân tầng theo dataset/split; không lấy khác biệt tổng thể làm bằng chứng nhân quả. Control và other fall trong hình là validation; train Chute04 là tham chiếu riêng. Không dùng p-value hàng loạt để chọn đặc trưng trên 14 ca. Bảng giả thuyết là checklist để thảo luận, không phải kết luận tự động. Mọi điểm là development; cần kiểm chứng độc lập cho thay đổi sau này.'),
]

def build():
    source = (ROOT / 'notebooks/cells/chute04_analysis.py').read_text(encoding='utf-8')
    chunks = {}
    for block in source.split('# %% ')[1:]:
        name, body = block.split('\n', 1)
        chunks[name.strip()] = body.strip() + '\n'
    cells = [{'cell_type':'markdown', 'id':'chute04-intro', 'metadata':{}, 'source':[
        '# Chute04 — hiểu lỗi trước khi thay đổi mô hình\n\n',
        'Notebook điều tra độc lập: kiểm kê → kiểm tra lỗi → tín hiệu thật → đặc trưng → đối chiếu. ',
        '**Run all không train, không tìm decoder, không sửa main/baseline.**\n\n',
        'Tất cả bảng, hình và cache nằm trên Drive. Dùng File → Save a copy in Drive để lưu cả notebook/output; manifest không tự lưu giao diện Colab. ',
        'Sau reset runtime, Run all notebook này để nạp lại artifacts và dùng lại cache. Lần đọc tín hiệu đầu tiên có thể lâu hơn các cell chấm điểm.\n'] }]
    for name, title, note in SECTIONS:
        body = chunks[name]
        if name == 'setup':
            body = body.replace("if not Path('/content/drive/MyDrive').is_dir():", audit_helpers() + '\n' + definition('training02_prepare_cache.py', 'feature_chunk') + "\nif not Path('/content/drive/MyDrive').is_dir():", 1)
        ast.parse(body)
        cells.extend([
            {'cell_type':'markdown','id':f'chute04-{name}-help','metadata':{},'source':('## '+title+'\n\n'+note+'\n').splitlines(True)},
            {'cell_type':'code','id':f'chute04-{name}','metadata':{},'execution_count':None,'outputs':[],'source':body.splitlines(True)}])
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'chute04_analysis.ipynb'}},'nbformat':4,'nbformat_minor':5}

if __name__ == '__main__':
    path = ROOT / 'notebooks/analysis/02_fall_error_analysis.ipynb'
    if path.exists() and any(c.get('outputs') for c in json.loads(path.read_text(encoding='utf-8'))['cells']):
        raise RuntimeError('Notebook có outputs; không ghi đè.')
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(path)
