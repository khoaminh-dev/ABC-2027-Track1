# Thí nghiệm decoder trên validation — 2026-10-21

## Kết quả chính

Giữ nguyên checkpoint epoch 12 và probability, thử 13 cấu hình được định trước. D08 chỉ tăng thời lượng dự đoán tối thiểu từ 0,20 lên 0,60 giây; high=0,35, low=0,20, merge gap=0,20 giây giữ nguyên. Đây là lọc khoảng dự đoán sau khi ghép, không sửa nhãn hay thay đổi trọng số.

| Chỉ số | D00 | D08 |
|---|---:|---:|
| Mean event F1 (tIoU 0,1/0,3/0,5) | 0,72000 | 0,75058 |
| F1@0,1 | 0,78667 | 0,81119 |
| F1@0,3 | 0,73333 | 0,76923 |
| F1@0,5 | 0,64000 | 0,67133 |
| TP / FP / FN @0,3 | 55 / 28 / 12 | 55 / 21 / 12 |
| Precision@0,3 | 0,66265 | 0,72368 |
| Recall@0,3 | 0,82090 | 0,82090 |
| False alarms/hour@0,3 | 13,66631 | 10,24974 |
| Median absolute start error@0,3 (s) | 0,18 | 0,18 |
| Mean absolute end error@0,3 (s) | 0,376 | 0,376 |

Tăng 3,05828 điểm phần trăm F1; giảm 25% FP tại tIoU 0,3. Tổng prediction giảm 98 xuống 89: tại ngưỡng này bỏ 7 FP được chấm và 2 prediction bị ignore, giữ đúng 55 GT đã phát hiện. Không có GT mới được phát hiện; 12 FN vẫn còn.

## Đọc hai hình

Biểu đồ xếp hạng: thời lượng tối thiểu 0,4–0,6 giây có lợi trong phạm vi đã thử. Bỏ ghép khoảng (D09) làm mean F1 giảm 6,59119 điểm phần trăm, phù hợp với khả năng prediction bị phân mảnh; chưa chứng minh nguyên nhân tín hiệu. Hạ high xuống 0,25 (D01) tăng một TP@0,3 nhưng làm mean F1 giảm. D12 có F1@0,1 cao hơn D08 nhưng thua metric chính; không chọn theo một ngưỡng riêng.

Biểu đồ theo stream: val_00 tăng 5,8057 pp, val_02 tăng khoảng 1,7350 pp, val_03 tăng 6,0606 pp; val_01 và val_04 không đổi. Lợi ích không chỉ đến từ một stream. Tuy nhiên val_03 chỉ có 5 GT evaluable, nên biến động phần trăm cần đọc kèm số đếm.

Đường F1 theo tIoU: D08 nằm trên D00, nhưng cả hai vẫn giảm rõ khi yêu cầu overlap khắt khe hơn. F1 tăng không có nghĩa biên dự đoán chính xác hơn: D08 chỉ loại khoảng ngắn; biên của các khoảng giữ lại không đổi. Sai số biên trên TP@0,3 cũng không đổi.

## Không được kết luận quá mức

- Recall giữ nguyên tại tIoU 0,3, không phải mọi ngưỡng. Từ F1 hiển thị, 67 GT và tổng 89 prediction, nghiệm số nguyên duy nhất cho D08 tại tIoU 0,1 là TP=58, FP=18, FN=9, ignored=13. D00 trước đó có TP=59. Vì vậy có đánh đổi một match lỏng tại 0,1 để giảm FP. Số đếm D08 tại 0,1 và 0,5 là suy ra, không phải JSON gốc đã nhận; lưu riêng cùng phương pháp trong decoder_experiment_derived_counts.csv.
- Chute04 vẫn chỉ TP=6/14, recall=42,86%; chưa giải quyết điểm yếu nhận diện. Train có 41 event Chute04 evaluable, không đủ cơ sở quy lỗi đơn giản cho thiếu số lượng loại này.
- Cả 5 lần chọn decoder trên 4 stream đều chọn D08. Đây là dấu hiệu ổn định trong bộ 13 ứng viên và checkpoint hiện tại, không phải cross-validation độc lập: checkpoint đã được chọn bằng toàn bộ validation.
- 0,75058 là kết quả development validation đã dùng chọn decoder, không phải điểm test/leaderboard hay ước lượng không thiên lệch về khả năng tổng quát.
- Không biến ngưỡng 0,60 giây thành giả định mọi fall ngắn đều không hợp lệ. Prediction ngắn có thể là một phần của fall thật.

## Hướng tiếp theo đề xuất, chưa thực hiện

Dùng D08 làm ứng viên tham chiếu hiện tại, giữ D00 để so sánh công bằng các thí nghiệm mô hình. Không mở rộng tìm kiếm decoder liên tục trên cùng 67 GT.

Thí nghiệm ưu tiên: mở rộng receptive field thời gian của TCN có kiểm soát, điều chỉnh context cửa sổ tương ứng để tránh thiếu ngữ cảnh tại phần tính loss/inference. Giữ preprocessing, normalization train-only, radar fusion, loss và sampling ổn định; dùng ngân sách huấn luyện và quy tắc chọn checkpoint tương đương. So sánh cả D00 và D08 cố định, mean F1 chính thức, FP/giờ, recall Chute04 và sai lệch biên. Đây là giả thuyết thử nghiệm, chưa có bằng chứng mô hình mới sẽ tốt hơn. Nếu có cải thiện mới kiểm tra nhiều seed.

Không dùng vị trí/loại té/biên segment nguồn để điều khiển inference; không sửa nhãn từ vài ví dụ validation; không khẳng định tín hiệu mạnh đồng nghĩa fall dễ nhận diện.

## Lưu trữ và trạng thái

Toàn bộ bảng được chép từ tin nhắn vào decoder_experiment_colab_output.txt và các CSV displayed; giữ độ làm tròn đã hiển thị, không giả là file gốc Colab. Hai PNG gốc được sao chép nguyên byte, SHA-256 ghi trong decoder_experiment_capture_manifest.json. Text và hai hình đã nhúng vào output của cell training-decoder-experiment trong notebooks/02_Training_Colab.ipynb. Không thay source, không thay output tám cell trước, không chạy huấn luyện/inference trên máy này.

D08 vẫn là ứng viên, chưa áp dụng vào decoder baseline, trọng số hoặc submission. Chưa viết cell tiếp theo.
