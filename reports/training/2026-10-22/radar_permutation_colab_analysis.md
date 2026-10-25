# Radar permutation — kết quả Colab ngày 22/10/2026

## Nguồn và phạm vi

Log nguyên bản: `radar_permutation_colab_output.txt`; hình nguyên bản: `radar_permutation_training_original.png`. Đã sao chép và đối chiếu SHA256 với hai attachment của người dùng. Kết quả do người dùng chạy trên Colab, không phải kết quả chạy GPU tại máy này. Log và hình được nhúng vào notebook lịch sử `02_Training_Colab.ipynb`, cell `training15_radar_permutation`; mã nguồn không đổi. Notebook `03_RunAll_Colab.ipynb` và bản desktop vẫn giữ sạch để Run all.

Run: `/content/drive/MyDrive/ABC2027/training_reports/20261022T122027_592395Z/radar_permutation15_20261022T122429_492667Z`.

Khởi tạo/cửa sổ/nhãn: PASS. Chạy 21 epoch, 5.376 optimizer steps; checkpoint được chọn ở epoch 13. Sáu thứ tự radar có tổng 43.008 cửa sổ (=21×2.048); mỗi thứ tự khoảng 16,5–16,8%. Điều này xác nhận phân bố lấy mẫu gần đều, không chứng minh phép tăng cường phù hợp về mặt vật lý.

## Kết luận chính

Không thay baseline bằng mô hình permutation. Với D08 cố định, mean event F1 giảm **8,39161 điểm phần trăm**. Đây là thí nghiệm không cải thiện mục tiêu tổng thể, dù có bổ sung khả năng nhận diện một số ca Chute04.

| Chỉ số validation | Baseline epoch 12 | Permutation epoch 13 |
|---|---:|---:|
| Mean event F1 (tIoU 0,1/0,3/0,5) | 0,75058 | 0,66667 |
| F1@0,1 | 0,81119 | 0,79470 |
| F1@0,3 | 0,76923 | 0,71523 |
| F1@0,5 | 0,67133 | 0,49007 |
| F1@0,7 (phụ) | 0,44755 | 0,31788 |
| TP / FP / FN @0,3 | 55 / 21 / 12 | 54 / 30 / 13 |
| Báo động giả/giờ @0,3 | 10,24974 | 14,64248 |
| Start MAE (giây), TP@0,3 | 0,43491 | 0,62926 |
| End MAE (giây), TP@0,3 | 0,37600 | 0,48444 |

FP tăng 9, báo động giả/giờ tăng khoảng 42,9%. So sánh sai lệch biên dựa trên các tập TP khác nhau, không phải phép đo ghép cặp và không phải độ trễ cảnh báo online.

## Đọc ba biểu đồ

1. Loss trên cửa sổ train được lấy mẫu giảm từ 0,3939 xuống 0,0196. Mô hình vẫn tối ưu được loss; loss thấp không tự chứng minh tổng quát hóa tốt hoặc recall toàn train cao.
2. Điểm dùng để chọn checkpoint dao động sau giai đoạn đầu; tốt nhất 0,62917 ở epoch 13 và không cải thiện trong 8 epoch tiếp theo. Dừng ở epoch 21 phù hợp patience=8. Điểm này dùng decoder theo protocol chọn checkpoint, **khác** điểm D08 cuối cùng 0,66667. Chưa có căn cứ để tiếp tục train cùng cấu hình.
3. Với D08, chênh lệch nhỏ ở tIoU 0,1 nhưng lớn ở 0,5 và 0,7: khả năng khớp khoảng thời gian là một điểm yếu nổi bật. Đây không chỉ là vấn đề số lượng sự kiện; đồng thời có cả sự kiện bị giảm xác suất nhận diện.

## Chute04: có tiến bộ cục bộ nhưng đánh đổi lớn

| Loại té | TP@0,3 baseline → permutation | TP@0,5 baseline → permutation |
|---|---:|---:|
| Chute01 | 11/14 → 12/14 | 9/14 → 7/14 |
| Chute02 | 19/19 → 18/19 | 17/19 → 14/19 |
| Chute03 | 19/20 → 16/20 | 17/20 → 10/20 |
| Chute04 | 6/14 → 8/14 | 5/14 → 6/14 |

Chute04 tăng ròng 2 TP@0,3: thêm 3, mất 1. Hai ca từng có xác suất rất thấp được cứu là `gt_0363` (p_max 0,00080 → 0,99464) và `gt_0386` (0,02422 → 0,98772). Nhưng `gt_0454` mất match dù p_max vẫn 0,99736: xác suất đỉnh cao chưa đủ để khớp khoảng GT.

Toàn bộ loại té: tại tIoU 0,3 thêm 5 nhưng mất 6 TP; tại 0,5 thêm 5 nhưng mất 16 TP. NaN ở matched_tiou chỉ nghĩa là không được match tại ngưỡng đó, không khẳng định không có overlap hoặc không có tín hiệu.

## Diễn giải và bước tiếp theo

Giả thuyết cần kiểm chứng: hoán vị đều toàn bộ radar làm mất thông tin thứ tự/vị trí hữu ích hoặc ép tính bất biến quá mạnh. Kết quả một seed chưa đủ kết luận cơ chế; log còn cảnh báo CUDA backward không deterministic và không nêu GPU hiện tại. Không suy GPU từ thời gian chạy.

Giữ baseline+D08 làm mô hình đơn tham chiếu. Ensemble baseline+dilation trước đó đạt 0,75524 trên cùng validation development; không thay bằng permutation đơn. Không sửa checkpoint, decoder baseline hay submission.

Nếu tiếp tục, bước ít tốn chi phí là kiểm tra **một ensemble xác suất baseline/permutation 50/50 chốt trước**, dùng D08 cố định và probability đã lưu; không cần train lại, không quét nhiều tỷ trọng trên 67 GT. Đây chỉ là kiểm tra tính bổ sung, không hứa tăng điểm. Không ưu tiên 75/25 để cứu các FN gần-zero: tại các frame baseline gần 0, trọng số permutation 0,25 giới hạn xác suất trộn quanh 0,25, dưới ngưỡng high=0,35. Ngay cả 50/50 vượt ngưỡng cũng không đảm bảo duration/tIoU đúng.

Nếu ensemble không cải thiện, ưu tiên ablation tăng cường nhẹ **giữ nguyên danh tính radar**, thay vì tiếp tục permutation toàn phần hoặc kéo dài cùng run. Mỗi lần chỉ thay một yếu tố và giữ protocol đánh giá thống nhất. Chưa thực hiện ensemble hoặc thí nghiệm mới trong lần ghi nhận này.

Validation đã được dùng nhiều lần để phát triển; các điểm trên không phải ước lượng test độc lập, và chênh lệch nhỏ không phải bằng chứng có ý nghĩa thống kê.
