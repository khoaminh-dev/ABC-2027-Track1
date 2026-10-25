# Kiểm tra pipeline trên Colab: kết quả và diễn giải

Nguồn: output người dùng gửi ngày 21/10/2026, không phải chạy local. Không có ảnh/SVG thực tế hoặc file probability/report gốc từ Drive. Đã nhập output văn bản vào cell 4 notebook, không sửa code hoặc tạo cell 5.

- Năm nhóm kiểm tra tổng hợp đều PASS; sample submission chính thức cho mean event F1 0.31509, khớp mốc README và kiểm tra local.
- Inference đã đi hết 231 batch và 368,790 frame của năm stream validation, tương ứng 2.0488 giờ tín hiệu ở 50 Hz. Thời gian 26.8 giây là inference trong hàm (gồm lấy batch và ghép core); không phải tổng thời gian toàn cell, training epoch, hay độ trễ báo động online.
- Cell chỉ forward ở chế độ eval/inference, không backward hoặc optimizer step. Cache đã được chuẩn bị, model 327,213 tham số và các frame được xử lý theo batch; thời gian ngắn không đồng nghĩa chỉ đọc một ít dữ liệu.
- Mô hình vẫn ở trạng thái khởi tạo trong workflow này. Median probability khoảng 0.0733 và max toàn val là 0.20569, thấp hơn cả low 0.30 và high 0.50 của decoder cố định. Vì vậy không có event, TP=0, FP=0, FN=67 và F1=0 là kết quả nhất quán.
- Không báo động giả không đồng nghĩa mô hình tốt: nó đang bỏ sót toàn bộ event evaluable. Không có matched event nên các lỗi start/end là None, không phải lỗi bằng 0.
- Không hạ threshold chỉ để làm đẹp điểm của mạng chưa học. Median giữa stream gần nhau cũng chưa chứng minh khả năng khái quát hóa hay chuẩn hóa tốt.
- Baseline năng lượng phát hiện 34/67 event ở tIoU 0.3 (recall khoảng 50.75%), đồng thời có 100 FP (48.81/h). Precision là 34/(34+100), khoảng 25.37%. Sáu prediction khác bị ignore. Đây là kết quả baseline chính thức, không phải mạng hiện tại.
- Từ F1@0.1=0.35821 xuống F1@0.5=0.24876 và F1@0.7=0.0597 cho thấy độ nhạy với yêu cầu khớp biên; cần phân tích matching trước khi quy mọi lỗi cho một nguyên nhân.
- Kiểm tra này xác nhận đường inference/evaluation chạy được, không chứng minh model học được hay đảm bảo toàn bộ pipeline không còn lỗi.

Bước tiếp theo hợp lý: tiny-overfit tập train nhỏ có positive và negative bằng bản sao model, không dùng val để tối ưu trọng số và không làm nhiễm checkpoint baseline. Nếu loss giảm và mô hình học được nhãn nhỏ, bắt đầu baseline training nhiều epoch, chọn checkpoint bằng mean event F1 chính thức. Giữ sampling có kiểm soát, ghi false alarms và độ chính xác biên; không chỉ nhìn training loss.

