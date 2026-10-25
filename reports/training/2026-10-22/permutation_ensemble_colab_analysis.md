# Ensemble baseline/permutation 50/50 — kết quả người dùng chạy Colab

Ngày ghi nhận: 22/10/2026. Nguồn: bảng người dùng dán trực tiếp trong hội thoại và ảnh `codex-clipboard-27d37c31-bdab-4cc4-bead-2d7f35dd22fd.png`. Text được chép sang `permutation_ensemble_colab_output.txt`, giữ các hàng/chỉ số hiển thị; không phải file stdout tải trực tiếp từ Colab. Ảnh gốc được sao chép byte-for-byte sang `permutation_ensemble_comparison_original.png`. Output trong notebook lịch sử cũng là kết quả người dùng cung cấp, không phải thực thi cục bộ.

Baseline epoch 12, permutation epoch 13; đối chiếu artifacts PASS; optimizer steps 0. User chưa gửi đường dẫn thư mục ensemble cụ thể; không suy đoán timestamp. Không thay checkpoint, decoder hoặc submission. Notebook RunAll giữ sạch, chỉ notebook lịch sử được nhúng kết quả.

## Quyết định

Không dùng ensemble này thay baseline: mean event F1 giảm từ 0,75058 xuống 0,71368, chênh lệch -3,69075 điểm phần trăm theo output. Việc hai mô hình nhận ra một số GT khác nhau không đảm bảo trung bình xác suất sẽ tăng điểm.

| Chỉ số | Baseline | Ensemble | Diễn giải |
|---|---:|---:|---|
| Mean event F1 | 0,75058 | 0,71368 | Giảm điểm chính |
| F1@0,1 | 0,81119 | 0,83333 | Tăng ở ngưỡng overlap lỏng |
| F1@0,3 | 0,76923 | 0,73077 | Giảm |
| F1@0,5 | 0,67133 | 0,57692 | Giảm khoảng 9,44 điểm phần trăm |
| TP/FP/FN @0,3 | 55/21/12 | 57/32/10 | Thêm ròng 2 TP, thêm 11 FP |
| Precision @0,3 | 0,72368 | 0,64045 | Giảm |
| Recall @0,3 | 0,82090 | 0,85075 | Tăng |
| False alarms/h @0,3 | 10,24974 | 15,61864 | Tăng khoảng 52,4% |
| TP @0,5 | 48 | 45 | Giảm ròng 3 TP |

Các cột TP/FP/FN, precision, recall và FA/h trong bảng tổng hợp người dùng là tại tIoU 0,3. Mean event F1 dùng 0,1/0,3/0,5; 0,7 chỉ là chẩn đoán phụ. Không lấy trung bình F1 từng stream để thay điểm gộp.

## Nhận xét hình

Hình trái: đường ensemble chỉ vượt baseline tại tIoU 0,1, thấp hơn ở 0,3/0,5/0,7. Ensemble tăng khả năng bắt được sự kiện ở tiêu chuẩn overlap lỏng, nhưng chất lượng khoảng dự đoán và/hoặc FP làm mất lợi thế ở tiêu chuẩn chặt hơn. Hình này không đủ xác định riêng lỗi biên bắt đầu, kết thúc, phân mảnh hay gộp sự kiện.

Hình phải: tại 0,3 giữ 53 TP, thêm 4, mất 2; tại 0,5 giữ 41, thêm 4 nhưng mất 7. Không chỉ đếm sự kiện mới cứu được; phải tính các TP baseline bị đánh mất.

## Chute04 và bằng chứng event-level

Chute04 @0,3 tăng 6/14 → 8/14, nhưng @0,5 giảm 5/14 → 4/14. Ba GT Chute04 mới được match @0,3 là gt_0363, gt_0386, gt_0470; mất gt_0454. Ba match mới có tIoU lần lượt 0,3235/0,3636/0,4340: chưa đạt 0,5. Không kết luận Chute04 đã được giải quyết.

Đáng chú ý: gt_0367 được cả hai mô hình đơn match @0,3 (0,3148 và 0,3290) nhưng ensemble không match. Tương tự, gt_0404 được cả hai mô hình đơn match @0,5 (0,7704 và 0,6646) nhưng ensemble không match tại 0,5. Trung bình xác suất rồi qua hysteresis/merge/min-duration không phải hợp các danh sách event; kết quả matching có thể mất ngay cả khi hai mô hình đơn đều match. NaN ở bảng không cho biết cụ thể overlap bằng 0 hay nguyên nhân mất match.

Median absolute start error tăng 0,18 → 0,30 giây; end MAE tăng 0,37600 → 0,46982 giây. Đây là thống kê trên tập TP riêng của từng ứng viên, không phải so sánh ghép cặp hoặc độ trễ online.

## Theo stream

9 trong 11 FP tăng thêm nằm ở val_03 (+6) và val_04 (+3). val_01 đạt 18/18 TP @0,3 nhưng mean F1 vẫn giảm 0,8376 → 0,8167; recall tại một ngưỡng không đủ đánh giá mục tiêu đa ngưỡng. val_02 có mean F1 hiển thị bằng nhau nhưng TP/FP/FN @0,3 khác nhau, không phải mâu thuẫn. val_04 ngắn nên FA/h nhạy với vài FP; không suy ra chắc chắn một nguyên nhân tín hiệu hoặc domain cụ thể.

## Hướng tiếp theo đề xuất, chưa triển khai

Giữ baseline+D08 (0,75058) làm mô hình đơn tham chiếu; baseline+dilation ensemble trước đó vẫn có điểm development cao nhất đã ghi nhận (0,75524), nhưng cải thiện nhỏ chưa chứng minh tổng quát hóa tốt hơn. Đóng nhánh permutation toàn phần và trung bình 50/50 này ở mức ablation, không xóa artifacts.

Ưu tiên thử một augmentation nhẹ giữ nguyên danh tính radar: gain jitter biên độ ở train, không hoán đổi radar, không thay mốc thời gian/nhãn. Giữ baseline architecture, ngân sách, sampling, protocol checkpoint và D08 để cô lập tác động. Đây là giả thuyết thử nghiệm tiếp theo, không phải phương pháp đã được kết quả này chứng minh; cần chốt mức gain và vị trí áp dụng trước khi train, không đồng thời thêm dropout/loss/model mới.

Không tiếp tục quét tỷ trọng ensemble hoặc chỉnh riêng từng stream trên 67 GT validation. Validation đã dùng nhiều lần để phát triển; các điểm là development, không phải test độc lập. Chưa viết/chạy cell mới trong lần phân tích này.
