# Kết quả học thuộc tập train nhỏ trên Colab

Ngày ghi nhận: 21/10/2026. Nguồn: output người dùng và hai PNG gốc; không truy cập trực tiếp runtime/Drive, chưa nhận JSON/NPZ/checkpoint. Không thêm cell 6 hay thay đổi code huấn luyện trong lượt phân tích này.

## Kết luận

Kiểm tra học thuộc đạt mục tiêu đã đặt: 80 optimizer steps trên bản sao, masked BCE từ 0.60150 xuống 0.01391, frame F1 từ 0 lên 0.9923. Đây là bằng chứng tốt rằng cấu hình hiện tại có khả năng học các nhãn của tám cửa sổ được chọn, không bị mắc ở nghiệm luôn đoán background. Không chứng minh khả năng khái quát hóa hay điểm challenge.

Tám core có 1,600 frame = 32 giây tính loss, gồm 326 positive (20.375%), 1,274 negative và không có masked frame. Đầu vào tám cửa sổ 8 giây là 64 giây tín hiệu được tái sử dụng qua các bước. Không phải 80 lần quét toàn bộ tập train. Tốc độ 5.2 giây phản ánh tập nhỏ được đưa lên device và tái dùng; không ngoại suy trực tiếp thời gian epoch có đọc cache/validation/checkpoint.

## Nhận xét hình đường học

![Đường học do người dùng cung cấp](tiny_overfit_learning_curves_original.png)

- Loss có dao động và một đỉnh ban đầu, sau đó giảm rõ; từ khoảng step 30 đến 80 giảm tương đối đều. Không có dấu hiệu phân kỳ trên đường được gửi. Biểu đồ không chứa norm gradient nên không kết luận thêm về ổn định gradient ở từng bước.
- Step 20: loss đã giảm nhưng F1 vẫn 0. Với threshold 0.5, điều này không đồng nghĩa mạng hoàn toàn không học: đầu ra có thể thay đổi mà chưa qua ngưỡng. Không có snapshot probability step 20 để xác định chi tiết.
- Step 40: F1 khoảng 0.8994; negative-frame FPR tăng tạm thời lên 0.0361. Mạng bắt đầu dự đoán fall nhưng còn nhầm nền.
- Step 60 và 80: F1 tăng lên khoảng 0.9800 và 0.9923, FPR giảm. Status và số step phù hợp cơ chế dừng sớm sau hai lần đo liên tiếp đủ điều kiện; code dùng giá trị chưa làm tròn để xét ngưỡng.

## Nhận xét hình xác suất theo thời gian

![Tám cửa sổ trước/sau học do người dùng cung cấp](tiny_overfit_windows_original.png)

- Bốn cửa sổ fall: đường xanh sau học cao trong phần lớn vùng đỏ và thấp ngoài vùng đỏ. Mạng không chỉ gán nhãn cho cả cửa sổ; đã tạo vùng dự đoán bám khoảng fall được gán nhãn trên các ví dụ này.
- Chuyển tiếp vẫn hữu hạn; nhìn hình train_10 thấy đầu vùng dự đoán còn chuyển dốc sát biên, không phải mọi frame đều hoàn hảo. Không định lượng sai số onset/offset hay suy event F1 từ ảnh; cần probability gốc và decoder/evaluator để đo.
- Bốn cửa sổ background: đường xanh thấp hơn rõ so với trước học và không thấy vượt ngưỡng 0.5. Chỉ chứng minh trên bốn mẫu nền này, không phải false alarms/hour trên hàng giờ stream.
- Dữ liệu được chọn có chủ đích và nằm trong train; kết quả bám nhãn rất sát cũng có thể là ghi nhớ các mẫu/bối cảnh. Chưa kiểm tra model học đặc trưng có khả năng chuyển sang người hoặc stream khác.

## Ý nghĩa các con số

- Sau học: TP frame=322, FP frame=1, FN frame=4; do đó TN=1,273 và tổng 1,600 frame hợp lệ. F1=644/649≈0.99230; recall=322/326≈0.98773; precision=322/323≈0.99690.
- Trung bình P(fall) trên positive tăng 0.07311 → 0.96031, trên negative giảm 0.07925 → 0.00431. Đã có sự tách hai lớp trên tập nhỏ này. Chưa phải bằng chứng xác suất được calibration tốt.
- Bốn FN ở 50 Hz tương đương 0.08 giây frame bị bỏ sót cộng dồn; không có nghĩa mỗi event chỉ sai biên 0.08 giây. Không dùng con số này làm sai số thời gian chính thức.
- Không có masked frame trong batch thật này nên lần chạy này không trực tiếp thử hành vi mask trên dữ liệu thật; kiểm tra tổng hợp trước đó đã kiểm tra logic mask.
- Cảnh báo adaptive pooling backward vẫn xuất hiện: chưa bảo đảm bitwise reproducibility. Giữ nguyên cảnh báo trong hồ sơ; không coi nó là bằng chứng mô hình không học hoặc hứa độ lệch không ảnh hưởng điểm.
- Model gốc vẫn 0 updates theo output và kiểm tra hash trong code. Bản sao đã học chỉ dùng chẩn đoán, không dùng checkpoint này để khởi động training chính.

## Quyết định tiếp theo

Đủ cơ sở chuyển sang baseline training có kiểm soát, chưa cần tăng độ phức tạp model. Bắt đầu từ model gốc; dùng sampler trên toàn train, bật dropout lại theo cấu hình training. Đánh giá toàn val, chọn checkpoint bằng mean event F1 tại tIoU 0.1/0.3/0.5 và theo dõi false alarms, precision/recall và lỗi biên. Không dùng frame F1 của tiny-overfit làm mục tiêu chọn kiến trúc, không yêu cầu val phải đạt 99%.

Giới hạn việc dò decoder; ghi rõ threshold cố định hoặc tập ứng viên nhỏ được xác định trước. Model chưa có bất kỳ kết quả validation sau huấn luyện nào ở thời điểm này. Mục tiêu điểm cao không thay thế bước đo khả năng khái quát hóa.
