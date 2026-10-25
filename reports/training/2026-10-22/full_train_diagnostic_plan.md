# Cell 14 — chẩn đoán toàn bộ train

Trạng thái: đã viết, kiểm tra local với dữ liệu tổng hợp; chưa nhận output Colab. Không có kết quả train mới được suy đoán trong tài liệu này.

## Hợp đồng thí nghiệm

- Yêu cầu Cell 13 khôi phục PASS; kiểm tra lại signature dữ liệu/cấu hình/RMS và hash model epoch 12.
- Baseline input 400 frame, core 200, context 100 mỗi phía, 50 Hz; D08 high 0.35, low 0.20, gap 0.20 s, min duration 0.60 s.
- Không optimizer, không đổi kiến trúc, không tune decoder, không reset preprocessing theo segment nguồn.
- Grid dataset tái sử dụng chính _window/chuẩn hóa/padding của StreamWindowDataset. Nhãn nội bộ audit_grid chỉ chọn nhánh grid trong Dataset, không đổi split gốc, không đưa metadata vào model.
- Không dùng train_loader đã sampling 50/50. Mỗi frame thuộc đúng một core; kiểm tra frame trùng/thiếu và core cuối ngắn.
- Inference đủ 13 stream train; validation dùng probabilities đã lưu và đối chiếu lại với output khôi phục. Không tái inference validation không cần thiết.
- Matching dùng _match_stream của evaluator chính thức, cùng thứ tự dự đoán và ưu tiên evaluable trước ignored. Kiểm tra TP/FN của bảng event khớp report chính thức ở tIoU 0.3 và 0.5.
- GT id theo thứ tự toàn bộ streams_events.csv, giống các audit trước; gắn fall_type/dataset/event_id chỉ sau inference để phân tích.

## Đầu ra

Điểm train và validation; recall từng loại té ở tIoU 0.3/0.5; thống kê p_max/p_mean và tỷ lệ frame vượt high trong GT; các nhóm hình học FN; tối đa 12 FN Chute04 mỗi split trên màn hình (đầy đủ trong file); hai hình recall và phân bố xác suất Chute04. Các CSV, train probabilities NPZ, PNG và manifest lưu vào thư mục mới dưới RUN_DIR. Không ghi đè run baseline hoặc sửa output cũ.

Train là in-sample diagnostic; validation đã được dùng chọn checkpoint/decoder, không phải test độc lập. Khoảng cách train–val chỉ gợi ý hướng kiểm tra, không tự chứng minh overfitting, thiếu tín hiệu hay sai nhãn. P_max là cực đại trong GT, không phải score prediction, và không có frame vượt high trong GT không đồng nghĩa không có prediction chồng GT.

## Kiểm tra local

`python -X utf8 notebooks/cells/test_full_train_diagnostic.py`: PASS grid phủ kín, core cuối, padding, chuẩn hóa trùng Dataset gốc, không sửa index; bảo toàn RNG/mode; từ chối trùng/thiếu coverage; one-to-one matching, ignored GT, phân loại FN, tính xác suất GT; đồng nhất source/notebook. Test xác suất float32 cho phép sai khác 1e-7 do vector hóa; dữ liệu đầu vào cửa sổ đối chiếu chính xác với Dataset gốc.

`python -X utf8 notebooks/cells/test_restore_baseline.py`: tiếp tục PASS sau khi thêm cell.

Kiểm tra dùng cache NPY tổng hợp và evaluator thực; không đọc HDF5 hoặc nạp checkpoint Drive/GPU tại máy local. Hai helper kiểm thử nằm trong notebooks/cells/test_*.py, không phải cell để chạy trên Colab.
