# EDA Cell 2: phân bố nhãn và thời lượng fall

Ngày ghi nhận: 2026-10-21, múi giờ Asia/Saigon. Chưa có giờ chạy chính xác.

## Nguồn và phạm vi

- Kết quả do người dùng chạy trên Google Colab rồi dán trong cuộc trò chuyện, không phải một lượt chạy Colab do trợ lý trực tiếp thực hiện.
- Output chữ được chép vào `cell02_colab_output.txt`. Bảng được chuẩn hóa thành các dòng phân cách tab, lặp lại chỉ mục split để có thể đọc lại. Không khôi phục được HTML gốc của dataframe từ bản dán.
- Ảnh gốc được lưu nguyên byte tại `cell02_plots_original.png`, không dựng lại bằng dữ liệu local.
- Môi trường do Cell 1 ghi nhận: Python 3.13.15, NumPy 2.1.3, pandas 2.2.3, h5py 3.14.0, SciPy 1.16.3, Matplotlib 3.10.0; Tesla T4 15.360 MiB, driver 580.82.07.
- Data root trên Colab: `/content/drive/MyDrive/ABC2027/data_abc`. Bản dữ liệu local dùng đường dẫn khác.
- Notebook chỉ đọc header CIR, serial radar và hai CSV. Chưa đọc toàn bộ timestamp hay kiểm tra toàn bộ CIR. Thời lượng tính theo T/50 giống evaluator.
- Đánh giá nhãn theo `--ignore-flagged`: ignored_eval = ignore OR quality_low OR needs_review. Đây là trạng thái chấm điểm, không phải một lớp hành vi.

## 1. Metadata hợp lệ trong phạm vi đã kiểm tra

478 event và 2.346 segment không có ID trùng theo khóa đang dùng, không có khoảng thời gian không hữu hạn/âm/đảo đầu cuối/vượt giới hạn hoặc stream ID không tồn tại.

Điều này không chứng minh thời điểm gán nhãn chính xác về mặt hành vi, dữ liệu CIR không hỏng, tín hiệu đủ chất lượng, hoặc split không rò rỉ chủ thể/recording. Các kiểm tra đó chưa được thực hiện trong Cell 2.

## 2. Mất cân bằng chủ yếu là fall so với nền

Train có 359 fall trong 6,1819 giờ; validation có 119 fall trong 2,0488 giờ. Mọi khoảng fall được gán nhãn, bao gồm các fall bị ignore, chỉ chiếm 2,9479% thời gian train và 3,3548% thời gian validation. Phần còn lại nằm ngoài khoảng fall được gán nhãn, không được diễn giải toàn bộ là ADL vì còn pre/post-fall context và other.

Một dự đoán luôn là nền có thể đạt frame accuracy xấp xỉ 97% nhưng không phát hiện fall nào. Đây là minh họa về mất cân bằng, không phải kết quả mô hình đã chạy. Cần dùng event F1 và false alarms/giờ, không chọn mô hình theo frame accuracy đơn thuần.

## 3. Hình trái: gần một nửa fall không được chấm như positive

- Train: 186/359 evaluable = 51,81%; 173/359 ignored = 48,19%.
- Validation: 67/119 evaluable = 56,30%; 52/119 ignored = 43,70%.
- Phần xanh là fall được chấm. Phần cam là fall bị ignore khi bật `--ignore-flagged`, không phải false positive và không phải non-fall.
- Mọi explicit_ignore đều false nhưng quality_low/needs_review vẫn làm phát sinh ignore. Hai nguyên nhân có thể giao nhau, nên tổng số ignore phải lấy phép OR.
- Không biến các fall bị ignore thành negative. Một baseline huấn luyện có thể mask các vùng không đáng tin cậy, sau đó so sánh cách dùng nhãn yếu bằng ablation. Chính sách mask train cần được thiết kế và ghi lại riêng, không tự động đồng nhất với toàn bộ quy tắc matching event của evaluator.

## 4. Dataset 3 là điểm hạn chế quan trọng của validation

Train Dataset 3 có 120 fall nhưng chỉ 16 evaluable (13,33%); validation Dataset 3 có 39 fall và không có fall evaluable. Vì vậy 170/186 (91,40%) fall train evaluable đến từ Dataset 1–2; toàn bộ 67 fall validation evaluable cũng đến từ Dataset 1–2.

Public validation không đo recall/định vị true positive trên fall Dataset 3. Các dự đoán không khớp positive nhưng đè lên ignore zone được xử lý theo evaluator; không được suy rộng rằng mọi false alarm trong Dataset 3 đều bị bỏ qua. Cần kiểm tra tín hiệu Dataset 3 để hiểu low quality, không suy ra nguyên nhân vật lý chỉ từ các bảng này. Chưa có bằng chứng ở đây về thành phần Dataset 3 trong test.

## 5. Hình giữa: fall được chấm thường dài khoảng hai giây

Fall evaluable có median 1,82 giây ở train và 2,00 giây ở validation; mean tương ứng 1,936 và 2,010 giây. Phân vị 90% là 2,920/2,848 giây; cực đại 5,00/4,40 giây.

Hai tập có vùng tập trung nhìn tương tự quanh 1–3 giây, nhưng biểu đồ là số đếm thô: train có 186 event, validation chỉ 67. Không suy ra tỷ lệ khác biệt từ chiều cao cột chưa chuẩn hóa, cũng chưa kết luận hai phân phối tương đương bằng kiểm định.

Biên sự kiện quan trọng: nếu fall thật dài 2 giây và prediction dài 4 giây bao trọn nó, tIoU tối đa chỉ 0,5; với fall 1,82 giây thì chỉ 0,455. Đây là ví dụ hình học, không phải kết quả mô hình. Context đầu vào có thể dài hơn fall, nhưng không nên bắt đầu ra luôn bằng độ dài cửa sổ.

## 6. Hình phải: các loại fall không lệch nghiêm trọng về số lượng

Số đếm evaluable đọc từ biểu đồ đính kèm:

| Fall type | Train | Validation |
| --- | ---: | ---: |
| Chute01 | 42 | 14 |
| Chute02 | 52 | 19 |
| Chute03 | 51 | 20 |
| Chute04 | 41 | 14 |
| Tổng | 186 | 67 |

Chute02/03 nhiều hơn nhẹ. Mất cân bằng lớn hơn là fall–nền và chất lượng nhãn theo dataset, không phải bốn loại fall. Biểu đồ không cho biết loại nào khó hơn, cũng chưa cung cấp ánh xạ chắc chắn từ Chute01–04 sang hướng ngã. Đây vẫn là challenge phát hiện fall nhị phân và định vị thời gian; chưa có cơ sở để bắt buộc mô hình phân loại bốn kiểu.

## 7. Segment không phải mẫu độc lập hay số người

Train có 1.381 ADL + 359 fall + 18 other = 1.758 segment; validation có 463 + 119 + 6 = 588 segment. Tổng cộng 2.346. Số segment không cho tỷ lệ thời gian ADL vì độ dài khác nhau và có crossfade. Các segment có thể tái sử dụng các phần recording nguồn; chưa được xem là 2.346 mẫu độc lập. Cần kiểm tra grouping theo recording/chủ thể trong một bước riêng, không trộn danh tính fall và ADL giữa hai corpus.

## Hàm ý và bước EDA tiếp theo (đề xuất, chưa thực hiện)

1. Xem raw CIR và tín hiệu thay đổi theo thời gian của một số fall evaluable/ignored, tách theo dataset và cả ba radar; so sánh với ADL chuyển động mạnh.
2. Kiểm tra NaN/Inf, timestamp và động học radar ở phạm vi rộng hơn. Phân biệt tín hiệu yếu với nhãn biên khó.
3. Trước khi huấn luyện, audit recording nguồn và thiết kế split/fold tránh rò rỉ. Không dùng composition hay quality flag như feature suy luận test.
4. Validation chỉ có 67 positive được chấm: một FN làm recall thay đổi khoảng 1/67 = 1,49 điểm phần trăm; không đồng nghĩa F1 thay đổi cố định như vậy. Cần hạn chế tuning dồn trên public validation.

Chưa huấn luyện mô hình, chưa đề xuất bỏ toàn bộ Dataset 3, chưa có kết luận về điểm test hoặc tính mới học thuật từ bước EDA này.
