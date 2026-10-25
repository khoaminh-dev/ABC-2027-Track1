# Chuẩn bị huấn luyện: runtime và split

Nguồn kết quả: người dùng gửi output Colab, được lưu ở `setup_colab_output.txt`. Không nhận ảnh thực tế dù văn bản có token `svg`. Chưa có model hoặc điểm validation. Không xác nhận trực tiếp các file đã được ghi vào Drive; chỉ xác nhận output người dùng cung cấp.

GPU Tesla T4 được PyTorch nhận qua CUDA. Các phiên bản và tên thiết bị chưa chứng minh forward/backward thành công; cần kiểm tra batch thực tế ở bước dựng mô hình.

Số stream, frame và event khớp EDA: train 13 stream / 6.1819 giờ / 186 evaluable / 173 ignored; val 5 stream / 2.0488 giờ / 67 evaluable / 52 ignored. Không đổi split chính thức, không tạo random window split.

Không có đường dẫn nguồn dùng chung giữa train và val cho cả ADL, fall, other. Do đó cũng không có chồng thời gian trên cùng đường dẫn trong audit này. Đây là kết quả theo khóa đường dẫn trong metadata, không phải kiểm tra tín hiệu trùng byte, xác minh danh tính người, hay chứng minh độc lập toàn bộ bối cảnh. Không dùng kết quả này để suy ra mức tổng quát hóa sang căn phòng hoặc vị trí khác.

`train_union_s` và `val_union_s` là tổng độ dài hợp các khoảng thời gian trên từng đường dẫn; phần nguồn được dùng lặp lại trong cùng split chỉ tính một lần. Không so trực tiếp tổng này với thời lượng stream để đếm dữ liệu bị thiếu. Tần suất lặp ADL trong train vẫn là yếu tố quan trọng khi lấy mẫu huấn luyện.

## Bước chuẩn bị baseline

Baseline dự kiến là mô hình định vị theo thời gian: giữ ba radar và 368 range bin; đầu vào hai kênh residual sau EMA 3 giây và sai phân liên tiếp. EMA dùng toàn bộ quá khứ trong stream, reset chỉ ở đầu stream, không reset theo đoạn nguồn hay cửa sổ. Đây là lựa chọn baseline cần ablation, chưa phải cấu hình tốt nhất; EMA không bảo đảm loại bỏ shortcut theo vị trí/bối cảnh và sai phân không phải Doppler/SNR.

Cache feature float32 ở ổ tạm Colab `/content`, không di chuyển/giải nén lại dữ liệu Drive và không ghi đè stream gốc. Cache này mất khi runtime bị thu hồi; thống kê, cấu hình và nhãn tổng hợp được lưu vào `training_reports/<run_id>` trên Drive. Kích thước tăng gấp đôi CIR float32 do có hai kênh. Không dùng metadata composition làm feature hay reset bộ lọc theo junction.

RMS theo radar/kênh fit trên toàn bộ frame train (kể cả vùng bị ignore, vì đây là thống kê tín hiệu không dùng nhãn), không fit trên val. Dữ liệu cache chưa chuẩn hóa; khi đưa vào model dùng `asinh(feature/train_rms)`, không chuẩn hóa riêng từng cửa sổ. Kiểm tra một cửa sổ 8 giây trong train chỉ để kiểm tra shape và nhãn, chưa xác định sampler hoặc kiến trúc cuối cùng.

Nhãn frame: 1 trên fall evaluable, 0 ngoài các vùng bị che và ngoài evaluable fall, -1 trong ignored event mở rộng ±2 giây. Positive evaluable được ưu tiên nếu chồng vùng ignore. Việc mask loss này là một chính sách huấn luyện bảo thủ theo vùng bỏ qua, không tương đương toàn bộ greedy event matching của evaluator; val vẫn phải suy luận toàn stream, không dùng nhãn để che dự đoán khi inference. Nhãn 0 không có nghĩa tất cả là ADL đã xác minh; bao gồm các bối cảnh khác ngoài fall.

Metric chọn mô hình: mean event F1 tại tIoU 0.1 / 0.3 / 0.5 với evaluator chính thức và ignore-flagged. Chưa quyết định class weight bằng tỷ lệ frame thô; cần xét sampler trước để tránh bù mất cân bằng hai lần. Không cân bằng lại val và không đánh giá bằng frame accuracy làm metric chính.
