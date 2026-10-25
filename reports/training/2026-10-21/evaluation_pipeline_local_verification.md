# Kiểm tra cục bộ pipeline đánh giá

Ngày: 21/10/2026. Lệnh: `python scripts/verify_training04.py`. Tất cả kiểm tra đạt. Chưa chạy cell này trên Colab hoặc CIR thật; chưa có điểm mô hình đã huấn luyện.

## Thay đổi

- Thêm cell thứ tư vào `notebooks/02_Training_Colab.ipynb`; nguồn riêng tại `notebooks/cells/training04_evaluation_pipeline.py`.
- Giữ nguyên nguồn ba cell đầu và output Colab đã lưu. Không thêm comment code hoặc lời nhắc dừng/gửi kết quả vào cell mới.
- Cell mới kiểm tra decoder/evaluator bằng dữ liệu tổng hợp, chấm sample submission chính thức, chạy inference toàn val bằng model hiện tại, ghép core rồi mới decode toàn stream. Không optimizer step, không tuning threshold.
- Decoder mặc định: high 0.5, low 0.3; giữ low-threshold component có ít nhất một frame đạt high, ghép gap tối đa 0.2 s, giữ event dài ít nhất 0.2 s sau ghép. Score là trung bình xác suất trên khoảng cuối, gồm gap đã ghép. Đây là cấu hình kiểm tra pipeline, không phải ngưỡng tối ưu.
- Dự đoán không dùng nhãn để loại vùng ignore; evaluator chính thức xử lý nhãn sau. Không xuất t_alarm giả. Latency trong report mặc định là độ lệch predicted start, không phải độ trễ báo động thực tế.
- Lưu CSV prediction, JSON report/config/hash, xác suất từng stream và bảng kiểm tra vào thư mục riêng trong RUN_DIR trên Drive. Mỗi lần chạy có tên riêng; không ghi đè lần trước.

## Bằng chứng kiểm tra

1. Cú pháp Python/JSON notebook, nguồn cell khớp file riêng, notebook có bốn cell và output trước được giữ.
2. Sample submission và GT thật từ gói challenge, evaluator chính thức: mean F1 = 0.3150912106135987; median absolute start error tại 0.3 = 0.32 s; false alarms/hour tại 0.3 = 48.808264866184004. Trong kiểm tra local, thời lượng lấy từ điểm cuối composition, tổng 368,790 frame ở 50 Hz; không đọc HDF5. Cell Colab sử dụng stream_table đã lấy shape HDF5 ở cell đầu.
3. Event đầu/cuối stream, event qua ranh giới core, khoảng nửa mở, empty submission, duplicate prediction tính FP, evaluable được match trước ignore ±2 s.
4. Hysteresis, gap merge, minimum duration và mean score; chặn NaN/Inf, probability ngoài [0,1], sai shape và cấu hình không hợp lệ.
5. Chạy toàn bộ cell với toy model và tín hiệu tổng hợp trên lưới 368,790 frame. Tín hiệu có một event qua ranh giới core mỗi stream; ghép lại giữ đúng 3.9-4.5 s. Target giả đều -1 nhưng prediction không bị xóa. Đây là kiểm tra cơ chế, không phải hiệu năng radar.
6. Chặn thiếu/trùng coverage, core ngoài stream và logits không hữu hạn; cắt đúng core cuối không đủ 200 frame.
7. Giữ nguyên state mô hình, chế độ train/eval, trạng thái RNG sau inference và trong nhánh lỗi; không gradient/optimizer update. Xác suất ghi ra đọc lại khớp.

## Giới hạn và cách đọc output Colab

231 batch val sẽ chạy model thật trên cache; chưa đo tốc độ hoặc RAM thực của lượt này. Với trạng thái model chưa huấn luyện từ cell 3, score có thể bằng 0; không dùng nó để kết luận kiến trúc kém hoặc bắt đầu dò threshold trên noise. Mục đích là xác minh pipeline trước tiny-overfit và huấn luyện dài.

Chưa thay AdaptiveAvgPool2d để xử lý nondeterministic backward; cell này chỉ inference. Cảnh báo và giới hạn tái lập của cell 3 vẫn được giữ trong hồ sơ.
