# Phân tích audit checkpoint epoch 12

Nguồn: bảng kết quả người dùng gửi trong hội thoại và năm ảnh PNG gốc. Đã lưu toàn bộ số liệu hiển thị và nhúng các ảnh vào output cell 7. Văn bản được chép lại với header row_index và khoảng trắng chuẩn hóa; không phải file stdout/CSV nguyên gốc. Chưa nhận probability NPZ, prediction CSV hoặc settings gốc. Không tái tạo ba hình chưa được gửi: boundary_errors, case02, case05.

## Kết luận chính

Baseline đạt mean event F1 0,72. Lỗi không chỉ đến từ mức ngưỡng hoặc mất cân bằng fall/background: khi đối chiếu toàn bộ 12 FN tại tIoU 0,3 với metadata, 8 FN thuộc Chute04. Đây là ưu tiên điều tra mới, không phải kết luận đã biết nguyên nhân vật lý.

| Loại té | Evaluable val | TP @0,3 | FN @0,3 | Recall |
|---|---:|---:|---:|---:|
| Chute01 | 14 | 11 | 3 | 78,57% |
| Chute02 | 19 | 19 | 0 | 100% |
| Chute03 | 20 | 19 | 1 | 95% |
| Chute04 | 14 | 6 | 8 | 42,86% |

Các loại khác gộp lại: 49/53 = 92,45% recall. Chute04 chiếm 14/67 = 20,9% số GT evaluable nhưng 8/12 = 66,7% số FN. Chute04 tại Dataset 1 có 6 FN trong 9 GT, tại Dataset 2 có 2 FN trong 5 GT. Nhóm nhỏ nên chưa kết luận nguyên nhân là vị trí; Dataset 1/2 là nhãn vị trí của nguồn, không phải ba benchmark độc lập.

Đây là recall phát hiện sự kiện phân tầng theo nhãn GT, không phải accuracy phân loại bốn loại té. Mô hình hiện dự đoán fall/background; không có precision hay F1 riêng từng loại từ phép đối chiếu này. Dataset 3 không có GT evaluable trong validation nên không có kết luận recall cho vị trí đó.

Phép đối chiếu dùng chỉ số dòng gt_id cùng stream_id, t_start, t_end, cờ evaluable; kiểm tra tất cả đều khớp metadata local. Denominator là toàn bộ 67 GT evaluable. CSV kết quả và hash metadata lưu riêng trong archive. Không sử dụng thông tin này như feature đầu vào inference.

## Hai nhóm FN khác nhau

- Sáu FN không có prediction chồng GT. Năm trường hợp có p_max rất thấp: 0,0001; 0,0002; 0,0004; 0,0008; 0,0242. Cả năm thuộc Chute04. Việc giảm nhẹ high threshold từ 0,35 không thể tạo sự kiện trong các vùng xác suất thấp hơn cả low threshold 0,20 này; giảm ngưỡng rất sâu có rủi ro false positives và không phải giải pháp đã kiểm chứng.
- Trường hợp còn lại (Chute03, gt_0420) có p_max 0,4655 nhưng chỉ 2,72% frame GT vượt high. Cần xem các run trên low/high và minimum duration; không kết luận nguyên nhân chỉ từ peak. Vượt high ở một vài frame không bảo đảm có event sau decoder.
- Sáu FN có prediction chồng GT nhưng tIoU <0,3, dù p_max từ 0,9450 tới 0,9989. Mô hình đã cho xác suất cao ở ít nhất một phần GT; vấn đề liên quan khoảng thời gian dự đoán. gt_0448 có 100% frame GT vượt high nhưng vẫn best_tiou 0,2135: biểu hiện phù hợp với prediction bao quá rộng quanh GT, không phải thiếu peak. Cần CSV prediction để xác định chính xác khoảng đó.

28 FP gồm 19 không chồng GT evaluable, 9 chồng nhưng tIoU thấp. Không có nhóm cạnh tranh GT đã được ghép trong bảng này. Một lỗi định vị có thể đồng thời sinh FP và FN; không cộng 9 FP và 6 FN thành 15 tình huống độc lập. Không chồng nhãn không tự chứng minh nhầm ADL.

## Diễn giải năm ảnh đã nhận

1. Overview: val_00 chứa 11/28 FP và 6/12 FN; val_00 + val_02 chứa 19/28 FP và 9/12 FN. Tuy vậy GT không phân bố đều giữa stream; val_03/val_04 chỉ có 5/4 GT, điểm rất nhạy với một sự kiện. F1 giảm từ 0,78667 tại tIoU 0,1 xuống 0,64 tại 0,5, cho thấy yêu cầu định vị làm mất thêm nhiều match. tIoU 0,7 chỉ là chẩn đoán, không nằm trong mean F1 xếp hạng.
2. Case01, val_01 pred_0037: một vùng xác suất gần 1 tạo FP ngay trước GT kế cận; sau đó có prediction TP. Peak lớn không bảo đảm prediction đúng sự kiện. Chưa biết vùng trước GT là chuyển động chuẩn bị, một hoạt động khác, ranh giới ghép hoặc vấn đề nhãn. Không nên tùy tiện ghép hai prediction vì có thể làm giảm tIoU.
3. Case03, val_00 gt_0387: xác suất gần 0 suốt GT [1508,10; 1510,10], có phản ứng cao xuất hiện muộn hơn bên phải cửa sổ. Không đủ bằng chứng gán phản ứng sau đó cho chính cú té hoặc khẳng định nhãn sai.
4. Case06, val_02 gt_0429: tương tự, xác suất thấp trong GT [309,90; 311,90] và cao sau đó. Cùng với case03 đều là Chute04 tại Dataset 1, tạo lý do cụ thể để so sánh CIR và ngữ cảnh của Chute04 đúng/sai.
5. Case04, val_02 gt_0444: xác suất tăng gần cuối GT và kéo dài sau GT; best_tiou chỉ 0,087. Một đỉnh cao không khắc phục việc khoảng dự đoán thiếu phần đầu và dư phần sau.

Các ví dụ được chọn có chủ đích, không phải mẫu ngẫu nhiên. Chưa có raw CIR của các cửa sổ này trong output vừa gửi; biểu đồ chỉ là probability và interval.

## Không dịch toàn bộ dự đoán theo các hình FN

Trong 55 TP tại tIoU 0,3, start signed mean = −0,0996 s, median = −0,06 s; end mean = +0,1164 s, median = +0,12 s. TP có xu hướng bao rộng nhẹ: duration mean +0,216 s, median +0,16 s. Nhưng mean absolute duration error = 0,6662 s và P90 = 1,616 s, nên không có căn cứ cắt đều mỗi biên một lượng cố định cho mọi prediction.

34 TP bắt đầu sớm, 19 muộn, 2 bằng GT; 34 TP kết thúc muộn, 19 sớm, 2 bằng GT. Các sai lệch này chỉ xét TP, không bao gồm 12 FN. Không thể kết luận có độ trễ toàn cục từ vài hình FN, cũng không thể dùng thống kê TP để phủ nhận khó khăn của nhóm FN.

Đã đọc lại source: target [start,end) ở 50 Hz; dataset trả core_start=input_start+100; loss dùng logits[:,100:300]; inference lấy cùng core rồi đặt lại vào core_start. Không thấy sai lệch context 100 frame trong các bước này khi kiểm tra tĩnh. Đây không phải xác minh end-to-end cache/CIR/nhãn trên runtime của người dùng. Artifact PASS xác nhận tính nhất quán của exports và evaluator, không xác nhận mọi nhãn vật lý hay mọi mapping nguồn đều đúng.

## Thứ tự cải thiện cập nhật

1. Kiểm tra có mục tiêu Chute04: so sánh CIR của các trường hợp đúng và sai, cùng một vài trường hợp TRAIN; căn GT, tín hiệu ba radar, probability, phạm vi source segment. Metadata chỉ dùng chẩn đoán. Không đổi GT hay tự dịch prediction theo loại/vị trí từ validation.
2. Chạy một thử nghiệm decoder nhỏ đã định trước trên probabilities cố định, đánh giá mean F1 và biến động theo stream, không chỉ tIoU 0,3. Giữ baseline gốc, tránh search rộng lặp lại trên 67 GT. Decoder có thể giúp nhóm interval sai nhưng không hứa cứu được nhóm xác suất gần 0.
3. Nếu lỗi Chute04 là biểu diễn/ngữ cảnh, xây một ablation training tập trung vào các trường hợp TRAIN tương ứng (sampling, ngữ cảnh, fusion thích nghi hoặc boundary supervision tùy raw audit). Nếu FP chủ yếu là nền khó, khai thác hard negatives trên TRAIN và giữ đúng ignore mask. Không lấy ví dụ validation làm training.
4. Đánh giá cùng evaluator, lưu metric phân tầng và sau đó kiểm tra nhiều seed khi đã chọn được thay đổi có ích. Điểm vẫn là development validation đã được dùng chọn checkpoint và hướng cải thiện, không phải đánh giá test độc lập hay bảo đảm thứ hạng.

Chưa viết cell 8, chưa thay model/decoder hoặc chạy training mới trong lượt phân tích này.
