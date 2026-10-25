# Thí nghiệm tăng ngữ cảnh TCN — kết quả Colab

## Kết luận thực nghiệm

Chưa thay baseline bằng dilation x2. Với D08 cố định, baseline epoch 12 đạt mean event F1 0,75058, dilation x2 epoch 15 đạt 0,74510: giảm 0,54847 điểm phần trăm theo bảng hiển thị. Đây là một seed trên development validation đã dùng chọn checkpoint và decoder, không đủ kết luận ngữ cảnh dài luôn kém hoặc mức chênh có ý nghĩa thống kê.

| Chỉ số với D08 | Baseline | Dilation x2 |
|---|---:|---:|
| Mean event F1 | 0,75058 | 0,74510 |
| F1@0,1 | 0,81119 | 0,85294 |
| F1@0,3 | 0,76923 | 0,75000 |
| F1@0,5 | 0,67133 | 0,63235 |
| F1@0,7 (diagnostic) | 0,44755 | 0,42647 |
| TP / FP / FN @0,3 | 55 / 21 / 12 | 51 / 18 / 16 |
| Precision@0,3 | 0,72368 | 0,73913 |
| Recall@0,3 | 0,82090 | 0,76119 |
| False alarms/hour@0,3 | 10,24974 | 8,78549 |
| Median absolute start error@0,3 (s) | 0,18 | 0,32 |
| Mean absolute end error@0,3 (s) | 0,37600 | 0,35451 |

Mô hình mới bớt ba FP nhưng cũng có ít hơn bốn TP tại tIoU 0,3; recall giảm khoảng 5,97 pp, FP giảm 14,29%. Không thể gọi đây là bốn event cụ thể bị mất mà chưa đối chiếu ID: có thể tồn tại cả event mới tìm được và event cũ không còn match. F1@0,1 tăng 4,175 pp nhưng F1@0,5 giảm 3,898 pp. Kết quả phù hợp với vấn đề khớp thời gian ở ngưỡng nghiêm hơn; không chứng minh mô hình chỉ sai biên hay một cơ chế tín hiệu cụ thể.

Median start error tăng, end MAE giảm nhẹ; hai phép đo tính trên tập TP khác nhau. Chưa thể diễn giải như so sánh sai số trên cùng event hoặc độ trễ cảnh báo online.

## Theo loại té và stream

Với D08 tại tIoU 0,3:

- Chute01: 11/14 → 8/14 (78,57% → 57,14%).
- Chute02: 19/19 → 19/19.
- Chute03: 19/20 → 19/20.
- Chute04: 6/14 → 5/14 (42,86% → 35,71%).

Mục tiêu cải thiện Chute04 chưa đạt. Các số này là recall detection theo nhãn GT, không phải accuracy phân loại kiểu té. Số TP bằng nhau ở Chute02/03 cũng không tự chứng minh cùng event được giữ.

Mean event F1 theo stream, D08: val_00 0,6822 → 0,6491; val_01 0,8376 → 0,8829; val_02 0,7460 → 0,7667; val_03 0,7273 → 0,6154; val_04 0,7500 → 0,6667. Hai stream tăng, ba stream giảm; không suy ra mô hình mới kém trên mọi trường hợp. val_04 cùng TP/FP/FN@0,3 nhưng mean F1 giảm, cho thấy chỉ nhìn số đếm ở một tIoU là chưa đủ. Điểm tổng do evaluator gộp events, không lấy trung bình năm stream.

## Diễn giải ba panel trong hình gốc

1. Training loss: đường dilation x2 thường thấp hơn baseline, cuối run 0,0037. Khả năng fit sampled train không phải vấn đề chính. Loss thấp hơn không chuyển thành lợi thế validation ổn định; có dấu hiệu khoảng cách train/validation, nhưng không xác định nguyên nhân overfitting hoặc shortcut chỉ từ đường này. Windows thay đổi theo epoch nên không phải loss của một tập train cố định.
2. Validation với cùng quy tắc chọn ba decoder: dilation x2 tốt nhất epoch 15, mean F1 0,7386, rồi không vượt mốc trong tám epoch tiếp theo; dừng ở epoch 23 đúng patience. Baseline tốt nhất 0,7200 theo cùng quy tắc. Mô hình mới có điểm tốt nhất cao hơn trong quy tắc lựa chọn này, nhưng không vượt baseline khi dùng D08 đã chốt.
3. So sánh checkpoint với decoder cố định: D00 baseline 0,72000 so với dilation x2 0,70345; D08 baseline 0,75058 so với dilation x2 0,74510. Không có mâu thuẫn giữa 0,7386 trong log và 0,70345 cuối bảng: log là decoder tốt nhất trong ba cấu hình mỗi epoch, bảng cuối ép D00/D08. Bản capture không ghi decoder thắng epoch 15 nên không đoán high/low cụ thể. Chưa rà toàn bộ epoch bằng D08; không khẳng định đây là checkpoint tốt nhất có thể của mô hình mới dưới D08, và không thay quy tắc chọn hậu nghiệm trong thí nghiệm này.

## Chi phí và cảnh báo

Đã chạy 23 epoch × 256 batch = 5.888 optimizer updates theo cấu hình. Tổng thời gian epoch hiển thị là 1.731 giây (~28,85 phút), chưa bao gồm mọi thời gian ghi checkpoint và xử lý cuối; không phải wall-clock toàn run. Cảnh báo adaptive_avg_pool2d_backward_cuda liên quan đến thiếu bảo đảm deterministic cho toán tử này, không phải bằng chứng training bị lỗi. Chỉ một seed và không bảo đảm bitwise CUDA, nên không gán toàn bộ chênh lệch cho ngữ cảnh.

## Bước tiếp theo đề xuất — chưa chạy/chưa viết cell mới

Giữ baseline+D08 làm cấu hình tham chiếu có điểm cao nhất trong những cấu hình đã báo cáo ở đây. Giữ checkpoint dilation x2 để kiểm tra tính bổ sung thay vì xóa.

Ưu tiên thử nghiệm ít chi phí, định trước: đối chiếu GT match giữa hai mô hình tại tIoU 0,3/0,5, sau đó đánh giá trung bình probability 50/50 trên toàn stream bằng D08 cố định. Không dò nhiều tỷ trọng hay threshold. Probability không chắc được calibration, và trung bình có thể làm loãng prediction tốt; cải thiện không được bảo đảm. Nếu không tăng metric chính hoặc không hỗ trợ lỗi khó, không giữ ensemble. Đây vẫn là development validation, không kiểm định độc lập.

Chưa có cơ sở tăng context tiếp hoặc kéo dài training cùng run. Nếu ensemble không hữu ích, xem xét thí nghiệm regularization/sampling tiếp theo với một thay đổi có kiểm soát; chưa đưa thêm kiến trúc hay thay nhãn vào run hiện tại.

## Bằng chứng lưu trữ

Log và PNG người dùng gửi được giữ nguyên byte trong temporal_context_colab_output.txt và temporal_context_colab_original.png, có SHA-256 trong temporal_context_capture_manifest.json. Bốn bảng và 23 epoch được parse thành năm CSV displayed, giữ độ làm tròn của capture; đây không phải CSV/JSON/checkpoint gốc từ Drive. Notebook 02 đã nhúng text và hình vào output cell 10, source tất cả cell và output chín cell trước giữ nguyên. Bản local không chạy lại huấn luyện/inference hoặc thay baseline.
