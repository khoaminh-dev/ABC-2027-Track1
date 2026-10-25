# Ensemble 50/50 với D08 cố định — kết quả được gửi 2026-10-22

## Quyết định hiện tại

Ensemble đạt mean event F1 0,75524, cao nhất trong các cấu hình đã báo cáo, hơn baseline+D08 0,46620 điểm phần trăm. Với mục tiêu ưu tiên metric challenge, giữ ensemble như ứng viên có development score cao nhất; đồng thời giữ nguyên baseline đơn vì biên thời gian và Chute04 tốt hơn. Không tự thay model, decoder hoặc submission. Chưa có đánh giá test độc lập; chênh nhỏ, một cặp checkpoint, không có cơ sở khẳng định ý nghĩa thống kê hoặc cải thiện tổng quát.

## Phân rã điểm

| Metric | Baseline+D08 | Ensemble+D08 | Chênh (pp) |
|---|---:|---:|---:|
| Mean F1@0,1/0,3/0,5 | 0,75058 | 0,75524 | +0,46620 theo output |
| F1@0,1 | 0,81119 | 0,83916 | +2,797 |
| F1@0,3 | 0,76923 | 0,76923 | 0 |
| F1@0,5 | 0,67133 | 0,65734 | -1,399 |
| F1@0,7 (không thuộc metric chính) | 0,44755 | 0,36364 | -8,391 |

Lợi ích mean F1 đến từ tIoU lỏng 0,1, đủ bù phần giảm ở 0,5. Không gọi ensemble tốt hơn ở mọi tiêu chí hoặc cải thiện localization. Ở tIoU 0,3 vẫn 55 TP / 21 FP / 12 FN, precision 0,72368, recall 0,82090, false alarms/hour 10,24974. Không giảm tổng báo động giả ở ngưỡng này. Ignored predictions 13 → 14; đó không phải TP hay FP được chấm.

Median absolute start error 0,18 → 0,20 s; mean absolute end error 0,37600 → 0,42255 s. Tập TP khác nhau nên không phải so sánh sai số từng cặp trên cùng event, và không phải đo độ trễ cảnh báo online.

## Hai mô hình bổ sung nhau đến đâu?

Ở tIoU 0,3: 50 GT cùng được match, 5 chỉ baseline match, 1 chỉ dilation x2 match, 11 cả hai không match. Union là 56/67 GT nhưng đây chỉ là tập kết quả biết từ GT; không phải detector có thể chọn đúng nhánh lúc test, không phải upper bound bảo đảm của averaging. Ngữ cảnh dài chỉ đóng góp một GT mới ở ngưỡng này, trong khi bỏ mất năm GT baseline có.

Ở tIoU 0,5: 40 cùng match, 8 chỉ baseline, 3 chỉ dilation x2, 16 cả hai không match. Union 51/67; ensemble thực tế chỉ 47 TP, thấp hơn baseline 48 TP.

## Cùng tổng TP không có nghĩa cùng event

Tại 0,3, ensemble giữ 54 TP, thêm 1, mất 1; 11 GT vẫn FN:

- Thêm gt_0420, Chute03, val_01, [1452,92; 1455,86): baseline không match, dilation x2 tIoU 0,7075, ensemble 0,6735.
- Mất gt_0412, Chute04, val_01, [1236,76; 1237,98): baseline tIoU 0,8507; dilation x2 và ensemble không match.

Tại 0,5 giữ 45, thêm 2 (gt_0420 và gt_0439/Chute02), mất 3 (gt_0370/Chute03, gt_0412/Chute04, gt_0423/Chute03), vẫn FN 17. gt_0423 từng có tIoU 0,9481 trên baseline. NaN ở matched_tiou chỉ có nghĩa không được evaluator match tại ngưỡng đó; không chứng minh không có prediction chồng GT, hay xác suất bằng 0. Cần xem đường probability/interval để phân biệt giảm peak, rút ngắn, ghép dài hoặc cạnh tranh one-to-one; không kết luận cơ chế từ bảng này.

## Loại té và stream

Chute04 không cải thiện: tại 0,3 giảm 6/14 → 5/14; tại 0,5 giảm 5/14 → 4/14. Chute03 tại 0,3 tăng 19/20 → 20/20 nhưng tại 0,5 giảm 17/20 → 16/20. Không mô tả recall 100% ở 0,3 là phân loại hoàn hảo.

Theo stream: val_01 mean F1 0,8376 → 0,8596; val_02 0,7460 → 0,7805; val_03 0,7273 → 0,6154; val_00 và val_04 giữ nguyên số hiển thị. FP@0,3 giảm một ở val_01, một ở val_02, tăng hai ở val_03; tổng FP vẫn 21. val_03 chỉ có 5 GT evaluable, nên phần trăm dễ biến động. Điểm toàn bộ do evaluator gộp event, không lấy trung bình năm stream.

## Hướng tiếp theo đề xuất, chưa triển khai

Không mở rộng dò tỷ trọng liên tục trên 67 GT validation. Lưu ensemble 50/50 làm ứng viên metric tốt nhất, giữ baseline làm đối chứng mô hình đơn. Inference triển khai ensemble cần cả hai mạng; chi phí tăng nhưng chưa benchmark thực tế, không gọi là tăng đúng gấp đôi.

Ưu tiên phân biệt thiếu khả năng học Chute04 với thiếu khả năng tổng quát: inference toàn bộ train với checkpoint baseline, dùng decoder cố định và evaluator giống validation, báo recall theo loại té và phân bố probability trên GT. Điểm train là in-sample diagnostic, tuyệt đối không gộp với val hoặc gọi là bằng chứng tổng quát. Nếu train cũng bỏ sót nhiều, xem sampling/tín hiệu mục tiêu; nếu train cao mà val thấp, ưu tiên regularization/augmentation hoặc tính đa dạng, thay vì tăng context tiếp. Chưa chốt thay đổi architecture/loss/sampling khi chưa có số đo này.

## Lưu trữ

Toàn bộ sáu bảng từ tin nhắn được lưu trong ensemble_colab_output.txt và các ensemble_displayed_*.csv, giữ số đã làm tròn, thêm row_index và chuẩn hóa khoảng trắng. Không nhận PNG của lần chạy này, không chèn hình synthetic thay thế. Cell 11 trong notebook 02 được bổ sung output text; mọi source và các cell khác (bao gồm cell backup) giữ nguyên. Không có log xác nhận backup hoàn tất trong tin nhắn này, nên chưa xác nhận việc sao lưu Drive thành công.
