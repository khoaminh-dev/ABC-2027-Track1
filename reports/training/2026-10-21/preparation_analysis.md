# Dữ liệu sẵn sàng cho baseline định vị thời gian

Nguồn: output Colab người dùng cung cấp, lưu ở `preparation_colab_output.txt`. Đã hoàn thành 18 dòng tiến độ. Không có file cache/config Drive được đính kèm để xác minh trực tiếp; không nhận ảnh dù tin nhắn có token `svg`. Chưa có model được huấn luyện hoặc điểm validation.

## Kết quả và ý nghĩa

- Train: 18,008 positive frame = 360.16 giây, đúng 1.6184% toàn stream và 186 event evaluable từ EDA. Val: 6,732 frame = 134.64 giây, 1.8254%, 67 event. Không có dấu hiệu positive bị mất trong bước ánh xạ nhãn theo bảng tổng hợp; bảng này chưa tự kiểm tra mọi ranh giới riêng lẻ.
- Train có 49,394 masked frame = 987.88 giây, 4.4390%; val 16,040 = 320.80 giây, 4.3494%. Chúng gồm ignored và biên ±2 giây nên lớn hơn tỷ lệ thời lượng ignored-only trong EDA. Không diễn giải 4.4% thành tỷ lệ tín hiệu lỗi/mất gói.
- Phần còn lại mang nhãn 0: 93.9427% train, 93.8252% val. Đây là ngoài fall evaluable và ngoài vùng che, không phải toàn bộ đều đã được xác minh ADL sạch. Trong frame train thực sự được tính loss, positive chỉ khoảng 1.6935%, negative/positive khoảng 58.05. Không dùng thẳng 58 làm class weight khi đã lấy mẫu thiên về event.
- RMS residual ba radar cùng bậc 2.48–2.99e-4; RMS sai phân radar 29444/30722 lớn hơn 29171 khoảng 3.17/3.50 lần. Đây là scale toàn train theo kênh, không phải SNR, chất lượng phát hiện hay độ quan trọng mô hình. Chuẩn hóa theo radar/kênh tránh một scale lớn tự lấn kênh khác, nhưng không chứng minh đã loại shortcut vị trí.
- Cửa sổ kiểm tra đúng 400 frame/8 giây, 3 radar, 2 kênh, 368 range bin, float32; target int8. Chưa kiểm tra forward/backward GPU ở bước này.

## Lựa chọn baseline kế tiếp — cần thực nghiệm, chưa phải cấu hình tốt nhất

Một encoder range dùng chung cho ba radar, ghép đặc trưng theo thứ tự radar rồi TCN dự đoán một logit/frame. Giữ trục thời gian 50 Hz; nén trục range bằng convolution. Đây là mô hình nhỏ để có baseline có thể kiểm tra, sau đó mới ablate fusion, feature, độ dài ngữ cảnh, sampler và loss. Chưa chọn kiến trúc cuối hay tuyên bố đạt điểm cao.

Mỗi đầu vào 8 giây, chỉ phần giữa 4 giây tính loss/sử dụng dự đoán. Hai phía có 2 giây context; receptive field theo thời gian cấu hình này là 129 frame (64 frame ngữ cảnh mỗi phía, span 2.56 giây). Không dùng normalization theo cả trục thời gian để tránh khiến receptive field thực vượt mô tả. Đây là mô hình non-causal/offline có dùng tương lai, không phải detector không độ trễ; chưa tối ưu `t_alarm`.

Train lấy 50% cửa sổ quanh event evaluable (chọn event đồng xác suất, jitter ±1 giây), 50% cửa sổ uniform trên các vị trí core hợp lệ của train; nhóm uniform vẫn có thể chứa fall, không phải bộ negative đã xác minh. Loại cửa sổ có toàn bộ core bị mask. BCE không nhân class weight thêm (pos_weight=1), không dùng accuracy làm metric chính. Không dùng composition/path nguồn làm feature hoặc sampler. Việc chọn event đồng xác suất giúp tăng cơ hội thấy fall ngắn; chưa cân bằng theo người/vị trí/type/source ADL.

Một epoch được định nghĩa là 1,024 lượt lấy cửa sổ, không phải đi qua mỗi frame train đúng một lần. Mỗi batch 8 có bốn event-centered và bốn uniform. Đây là cấu hình khởi đầu sẽ điều chỉnh theo tốc độ/học thực tế, không phải epoch budget cuối cùng.

Val dùng grid core 200 frame không chồng, có context, bao phủ mọi frame kể cả đầu/cuối stream; padding đầu/cuối không phải dữ liệu thật. Grid phụ thuộc độ dài stream, không phụ thuộc nhãn, không cân bằng, không chọn riêng ví dụ dễ. Khi suy luận toàn stream, ghép bằng core_start/core_length, không dùng y/ignore mask để che dự đoán. Chính thức chấm ở event-level với evaluator, không thay bằng frame BCE.

Kiểm tra batch sắp chạy chỉ forward/backward để phát hiện lỗi shape, mask, NaN/gradient và ước lượng bộ nhớ. Không gọi optimizer.step và không báo initial loss thành chất lượng mô hình. Kiểm tra này chưa xác nhận hội tụ, F1 hoặc latency.
