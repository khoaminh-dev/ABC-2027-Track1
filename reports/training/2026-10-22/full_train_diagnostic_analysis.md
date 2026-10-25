# Full-train diagnostic: mô hình khớp train rất tốt, khoảng cách tổng quát hóa lớn

Ngày nhận kết quả: 22/10/2026. Baseline epoch 12, D08 cố định, không optimizer step. Nguồn là output và ba PNG người dùng gửi; không truy cập trực tiếp runtime Colab. Bảng được chuyển sang plain text và lưu cùng output Cell 14 trong notebook 02; giữ toàn bộ số hiển thị. Hai PNG xác suất là bản trùng byte, lưu cả hai trên đĩa nhưng chỉ hiển thị một bản trong notebook.

## Kết luận chính

Kết quả ủng hộ mạnh một vấn đề tổng quát hóa, phù hợp với overfitting hoặc học đặc trưng không ổn định giữa train/val. Không còn cơ sở ưu tiên giả thuyết mô hình thiếu năng lực khớp các event train Chute04: 41/41 đã match ở cả tIoU 0.3 và 0.5. Tuy nhiên, fit train tốt không tự xác định nguyên nhân là radar identity, bối cảnh ADL, vị trí, người thực hiện hay nhãn. Chưa chứng minh mô hình nhớ từng bản ghi hoặc thiếu khả năng học quy luật chuyển động tổng quát.

## 1. Tổng thể

| Chỉ số | Train in-sample | Validation development |
|---|---:|---:|
| Mean event F1 | 0.96373 | 0.75058 |
| F1@0.5 | 0.96373 | 0.67133 |
| F1@0.7 | 0.96373 | 0.44755 |
| TP / FP / FN @0.3 | 186 / 14 / 0 | 55 / 21 / 12 |
| False alarms/hour @0.3 | 2.26469 | 10.24974 |
| Start MAE @0.3 (s) | 0.02301 | 0.43491 |
| End MAE @0.3 (s) | 0.03484 | 0.37600 |

Khoảng cách mean F1 khoảng 21.32 điểm phần trăm, không phải giảm 21.32% tương đối. FP/hour validation cao hơn khoảng 4.53 lần. Sai số biên tính trên tập TP khác nhau; không phải so sánh từng cặp cùng event hoặc độ trễ online. Các F1 train được in giống nhau tới tIoU 0.7 cho thấy biên train rất sát, nhưng không suy diễn toàn bộ matched pairs nếu chưa đọc report đầy đủ. Train vẫn có 14 FP, nên không gọi detector hoàn hảo. 72 ignored predictions train không được xem là TP, FP hoặc bằng chứng cả 72 thật sự phát hiện fall.

5,569 cửa sổ grid / 697 batch, inference 89.3 s, mọi frame được báo phủ đúng một lần. Đây không phải kết quả trên sampler event/uniform cân bằng. Không huấn luyện mới.

## 2. Hình recall

[Ảnh gốc](full_train_recall_original.png).

- Train đạt recall 100% cho cả bốn loại tại tIoU 0.3 và 0.5. Chute04 train 41 event, tương đương Chute01 42 event, không phải ít hơn một bậc độ lớn.
- Validation Chute04 chỉ 6/14 ở 0.3 và 5/14 ở 0.5. Chute04 chiếm 8/12 FN ở 0.3, khoảng 66.7% số bỏ sót.
- Chute02/03 tốt hơn ở 0.3, nhưng recall đều giảm khi tăng tIoU. Chute01 11/14 xuống 9/14. Vấn đề biên không chỉ riêng Chute04.
- Đây là phát hiện event theo loại GT, không phải accuracy phân loại bốn kiểu té. Các cột chỉ 14 event ở Chute04 val: một TP tương đương 7.14 điểm phần trăm recall, nên cần đọc số đếm bên cạnh phần trăm.
- Legend che một phần nhãn cột train Chute01 trong ảnh gốc. Giữ nguyên ảnh làm bằng chứng; số chính xác có trong bảng. Nếu xuất báo cáo sau này, render lại từ bảng với legend ngoài trục, không chỉnh sửa âm thầm ảnh gốc.

## 3. Hình xác suất Chute04: hai nhóm lỗi khác nhau

[Ảnh gốc](full_train_chute04_probability_original.png). Mọi event evaluable Chute04 đều có mặt trong hình, không phải ví dụ chọn có chủ đích. Màu là trạng thái match tại tIoU 0.3, không phải nhãn positive/negative của tín hiệu.

Train: p_max gần 1 ở tất cả event; median p_mean 0.98344 và median fraction_ge_high 1.0. Không chỉ lóe đỉnh cao, mô hình giữ xác suất cao gần suốt GT.

Validation chia rõ:

1. Năm FN p_max rất thấp, từ 0.00009 đến 0.02422; không frame nào trong GT vượt high 0.35. Thay đổi high nhẹ quanh 0.25–0.65 không trực tiếp tạo được trigger trong các khoảng này. Hạ high cực thấp chưa được kiểm nghiệm và có nguy cơ tăng FP; không coi đó là giải pháp ưu tiên.
2. Ba FN có p_max cao (0.94503, 0.96674, 0.99636), nhưng fraction_ge_high chỉ 0.16000, 0.35366, 0.18000. Hai prediction chồng GT nhưng tIoU thấp; gt_0470 không có prediction cuối cùng chồng GT dưới D08 dù có đỉnh cao. Điểm cao ở một vài frame không bảo đảm event hợp lệ sau hysteresis/merge/min_duration. Chưa kết luận chính xác bước decoder nào gây ra trường hợp này từ bảng tổng hợp.

Median p_max validation 0.97750 dễ che khuất năm event bị bỏ sót gần hoàn toàn. Median p_mean chỉ 0.24625 và median fraction_ge_high 0.26683 cho thấy dự đoán chưa phủ ổn định GT. Tỷ lệ frame vượt high không phải độ dài một đoạn liên tục, cũng không phải tIoU hay score event. P_max thấp không chứng minh tín hiệu vật lý yếu hoặc vắng chuyển động.

## 4. Quyết định thí nghiệm tiếp theo

Ưu tiên một thí nghiệm augmentation/tổng quát hóa thay vì tăng model/context hoặc chỉ train baseline lâu hơn. Ứng viên đầu tiên giữ như kế hoạch nghiên cứu: radar permutation sau chuẩn hóa, cùng permutation cho toàn cửa sổ và cả cặp kênh EMA/delta. Đây là giả thuyết giảm phụ thuộc thứ tự góc nhìn; không phải kết luận radar identity là nguyên nhân.

Huấn luyện từ cùng khởi tạo/seed baseline để đối chứng sạch; giữ kiến trúc, preprocessing, label mask, sampler 50/50, loss, lịch học và budget tối đa. Không warm-start epoch 12 rồi gọi đó là phép so sánh một thay đổi với baseline. Giữ D08 cố định ở đánh giá so sánh; không đồng thời thêm RadarDropout, focal loss hoặc tăng sampling Chute04. Nếu sau này fine-tune, ghi thành một thí nghiệm khác với budget/khởi tạo riêng.

Mean event F1 vẫn là tiêu chí chính, đồng thời kiểm tra F1@0.5, FP/hour, recall Chute04 và event gained/lost. Không chấp nhận tuyên bố cải thiện tổng thể chỉ vì Chute04 tăng trong khi metric chính giảm. Một seed có thể là screening; nếu lợi ích nhỏ thì cần kiểm tra biến động seed trước khi xem là bền vững. Val hiện đã dùng nhiều lần chọn mô hình và decoder; chưa có test độc lập.

Boundary head/multi-scale TCN vẫn là nhánh sau: phù hợp nhóm có đỉnh nhưng khoảng dự đoán chưa tốt, không nên kỳ vọng tự cứu năm event xác suất gần zero. Không cần thêm một vòng audit chỉ để xác nhận train fit: Cell 14 đã trả lời câu hỏi đó.

Giữ baseline+D08 0.75058 và ensemble 0.75524 làm đối chứng; không tự thay submission hoặc triển khai cấu hình mới. Chưa viết hoặc chạy Cell 15 trong lượt phân tích này.
