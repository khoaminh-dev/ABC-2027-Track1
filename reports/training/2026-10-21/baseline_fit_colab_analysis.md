# Kết quả baseline đầu tiên trên Colab

Ngày ghi nhận: 21/10/2026. Nguồn: file văn bản và PNG gốc người dùng cung cấp. Đã đọc đầy đủ log và xem hình; chưa nhận best.pt, last.pt, history.csv, probability NPZ hay prediction CSV gốc từ Drive. Số liệu trong các bảng/capture có độ chính xác hiển thị, không thay thế JSON báo cáo đầy đủ.

Run do người dùng báo:

`/content/drive/MyDrive/ABC2027/training_reports/20261021T102934_656346Z/baseline_20261021T121809_411669Z`

## 1. Kết quả chính

- Hoàn thành 20 epoch, 5,120 optimizer steps; early stopping đúng sau tám epoch 13-20 không vượt mốc epoch 12. Mỗi epoch lấy mẫu 2,048 cửa sổ từ train, không quét toàn bộ mọi frame train. Tổng số lượt cửa sổ được lấy mẫu là 40,960; không khẳng định đây là 40,960 cửa sổ duy nhất.
- Checkpoint tốt nhất: epoch 12, mean event F1 = 0.72000, trung bình tại tIoU 0.1/0.3/0.5. F1 riêng là 0.78667 / 0.73333 / 0.64000; F1 tại 0.7 = 0.42667, chỉ số này không tham gia mean xếp hạng.
- Decoder được chọn: high 0.35, low 0.20, merge gap 0.20 s, minimum duration 0.20 s, score trung bình xác suất trên khoảng cuối sau ghép. Đây là một trong ba ứng viên đã định trước, chưa phải một cuộc tìm kiếm hậu xử lý rộng.
- Theo mã cell 6, model sau khi kết thúc được load lại state epoch tốt nhất. Log không cho phép kiểm tra trực tiếp file trên Drive hoặc checksum model hiện tại.

## 2. So sánh cùng protocol validation

Nguồn baseline năng lượng: output cell 4 do người dùng cung cấp và README. Cùng 67 evaluable event, ignore-flagged, cùng thời lượng validation khoảng 2.0488 giờ.

| Chỉ số | Energy sample chính thức | Mạng baseline epoch 12 |
| --- | ---: | ---: |
| Mean event F1 @ 0.1/0.3/0.5 | 0.31509 | 0.72000 |
| F1 @ 0.3 | 0.33831 | 0.73333 |
| TP event @ 0.3 | 34 | 55 |
| FP prediction @ 0.3 | 100 | 28 |
| FN event @ 0.3 | 33 | 12 |
| Precision @ 0.3 (tính từ counts) | 25.37% | 66.27% |
| Recall @ 0.3 (tính từ counts) | 50.75% | 82.09% |
| False alarms/hour @ 0.3 | 48.80826 | 13.66631 |
| Start MAE, giây, trên matched TP @ 0.3 | 0.51647 | 0.43491 |
| Median absolute start error, giây, matched TP @ 0.3 | 0.32000 | 0.18000 |
| End MAE, giây, matched TP @ 0.3 | 0.39765 | 0.37600 |

Mean F1 tăng 0.40491, tương đương khoảng 40.49 điểm phần trăm. Thêm 21 TP, giảm 21 FN và 72 FP tại 0.3; false alarms giảm khoảng 72% do cùng thời lượng. Sai số biên của hai model tính trên hai tập matched event khác nhau, vì vậy không coi chênh MAE là cải thiện cặp từng event.

Ở epoch 12 có 15 prediction khác bị loại bởi quy tắc ignore tại 0.3. Không cộng chúng vào FP hoặc TP. Tỷ lệ TP/FP/FN và số ignored prediction thay đổi theo tIoU; không suy count ở threshold khác từ F1 làm tròn.

## 3. Nhận xét ba biểu đồ

![Biểu đồ training do người dùng cung cấp](baseline_fit_training_curves_original.png)

### Loss train

Loss giảm từ khoảng 0.3506 xuống 0.0088. Tại epoch tốt nhất, loss khoảng 0.0265. Đây là loss trên cửa sổ train được lấy mẫu lại mỗi epoch; không phải loss trên một tập đánh giá cố định. Xu hướng cho thấy mô hình tiếp tục fit train sau epoch 12.

### Mean event F1 validation

Điểm tăng từ 0.5146 ở epoch 1 lên 0.7200 ở epoch 12, có dao động ở giữa. Từ epoch 13 đến 20 không vượt mốc này; epoch 20 còn 0.6667, thấp hơn khoảng 0.0533. Kết hợp loss train tiếp tục giảm, đây là dấu hiệu khả năng tổng quát hóa đã bão hòa và có thể quá khớp. Chưa có validation loss/phân tích calibration hoặc nhiều seed để chốt nguyên nhân.

Đường decoder cố định và chọn trong ba decoder tương đối gần nhau ở phần lớn giai đoạn sau; lợi ích chọn ngưỡng trên hình nhỏ hơn mức tăng qua các epoch. Chưa nhận decoder_history.csv nên không nêu số chính xác cho fixed decoder epoch 12. Đường này giúp theo dõi tác động lựa chọn ngưỡng, không thay thế ablation độc lập.

Vạch xanh đứng ở epoch 12 là checkpoint được chọn. Bám checkpoint này hợp lý hơn việc dùng trọng số cuối epoch 20. Việc chọn checkpoint và decoder trên validation làm điểm 0.72 trở thành điểm phát triển, chưa chứng minh kết quả trên held-out test hoặc thứ hạng challenge.

### False alarms/hour

Báo động giả giảm từ khoảng 48-62/h trong hai epoch đầu xuống khoảng 13-18/h ở phần sau. Kết hợp recall epoch 12 là 82.09%, sự cải thiện không chỉ đến từ việc mô hình im lặng hơn. Tuy vậy, 28 FP trên khoảng hai giờ còn là một nguồn mất điểm lớn.

FA/h ở epoch 12 và 20 đều khoảng 13.67 nhưng mean F1 khác nhau: chỉ nhìn số báo động giả không đủ để chọn model. Cần đồng thời xét TP/FN và chất lượng khớp khoảng thời gian.

## 4. Điểm nghẽn cần xác minh

1. **Prediction không khớp:** 28 FP tại 0.3 có thể là báo nhầm trên hoạt động, chia một cú ngã thành nhiều event, hoặc có phát hiện quanh fall nhưng khoảng thời gian không đủ tIoU. Không được gọi toàn bộ 28 là ADL bị phân loại sai.
2. **Event không được match:** 12 FN có thể thật sự không được phát hiện, xác suất quá thấp, bị lọc duration/threshold, hoặc đã có prediction nhưng sai biên. Cần matching và probability gốc để phân biệt.
3. **Định vị biên:** F1 giảm từ 0.78667 ở 0.1 xuống 0.64000 ở 0.5 và 0.42667 ở 0.7 cho thấy độ nhạy với yêu cầu khớp khoảng thời gian. Không mặc định mọi suy giảm do start trễ; cần đo signed start/end error, độ dài prediction/GT và fragmentation.
4. **Start error:** median 0.18 s nhưng mean khoảng 0.435 s gợi ý một số trường hợp lệch nhiều hơn phần trung tâm. Cả hai chỉ tính trên 55 matched event tại 0.3, không bao gồm 12 FN. Không dùng chúng để nói toàn bộ event được định vị chính xác 0.18 s.
5. **Kết quả theo nhóm:** chưa có breakdown từng stream, vị trí nguồn hoặc loại fall. Vẫn không thể đo recall vị trí Dataset 3 trên val vì không có event evaluable ở nhóm đó; metadata chỉ dùng audit.

Nhãn challenge có bất định thời gian đã nêu trong README. Cần giữ nguyên GT chính thức khi chấm; độ bất định không phải lý do chỉnh nhãn val cho phù hợp prediction.

## 5. Bước tiếp theo đề xuất

Giữ epoch 12 làm mốc. Cell kế tiếp nên đọc best checkpoint/report/probabilities để kiểm tra nhất quán, tái dựng official matches, phân nhóm FP/FN và xem một số ví dụ lỗi trên timeline. Audit tất cả threshold chính thức, không chỉ 0.3; đo biên signed và sai số thời lượng.

Sau khi biết lỗi chính, mới thử một thay đổi có kiểm soát: decoder/boundary nếu đã nhận ra fall mà khoanh sai; hard-negative mining chỉ từ train nếu báo nhầm động tác; ngữ cảnh dài hơn hoặc fusion nếu bỏ sót fall yếu. Chưa có bằng chứng để tăng model, thêm ViT hoặc train dài hơn ngay. Tuning decoder thêm vẫn phải giới hạn và ghi số cấu hình đã thử.

Lượt phân tích này chỉ lưu/nhận xét evidence; chưa tạo cell 7, chưa thay cấu hình hoặc chạy thêm training.
