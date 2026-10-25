# Sửa Untitled5.ipynb thành notebook Run all

Ngày: 22/10/2026. Nguồn: C:/Users/admin/OneDrive/Desktop/Untitled5.ipynb. Bản gốc giữ nguyên, sao lưu byte-identical thành Untitled5_user_original.ipynb trong thư mục này (SHA256 50F2B3E7E245DE48DA42D904FBD0FA351392694A72FDD46A930E6C86CD9841A1).

## Lỗi thực tế đã đọc

Notebook có 17 cell, gồm 16 cell có code và một cell rỗng. Cell 1–8 đã được thực thi; Cell 9 lỗi `AssertionError: Không khớp baseline_decoder.high_threshold: 0.5 != 0.35`. Các cell sau chưa có execution_count.

Run all đã chạy lại training baseline, sinh run:

`/content/drive/MyDrive/ABC2027/training_reports/20261022T082730_695753Z/baseline_20261022T083001_469621Z`

Run này chọn best epoch 8, mean event F1 khoảng 0.7364 theo log, decoder high 0.50 / low 0.30; hoàn tất 16 epoch, 4096 steps, early stopping. Trong khi cell decoder audit hardcode baseline high 0.35 / low 0.20 của run trước. Đây là lệch tham chiếu giữa các bước, không phải khẳng định checkpoint mới bị hỏng. Không sửa 0.50 thành 0.35 để làm assertion qua hoặc gán nhầm điểm cũ cho model mới.

Output setup của file gửi ghi NVIDIA L4; baseline đầu tiên chạy T4. CUDA có toán tử chưa deterministic hoàn toàn. Khác GPU có thể góp phần làm training khác dù cùng seed; chưa chứng minh đây là nguyên nhân duy nhất của chênh lệch điểm.

## Sản phẩm

`notebooks/03_RunAll_Colab.ipynb`: notebook standalone 5 code cell (11 cell tổng cộng tính cả hướng dẫn/heading), outputs sạch. Không cần chạy notebook 02 hoặc upload file .py đi kèm. Bản tiện dùng cũng được đặt trên Desktop tên ABC2027_RunAll_Colab.ipynb.

1. Mount Drive, GPU, kiểm tra dữ liệu và baseline epoch 12 cụ thể.
2. Dựng cache mới trong /content, fit RMS trên train bằng đúng code cũ.
3. Định nghĩa model/Dataset và val loader; bỏ smoke backward và train sampler không dùng ở giai đoạn này.
4. Khôi phục baseline epoch 12, kiểm tra signature/RMS/state hash/probabilities/điểm. Không train lại baseline.
5. Radar permutation: tự tìm checkpoint tương thích rồi resume, hoặc train mới nếu chưa có; xuất so sánh D08 và báo cáo.

Các cell không nằm trong bản Run all: sample/model chưa học pipeline check, tiny-overfit, baseline retraining, error/signal audit, decoder search cũ, dilation training, ensemble, full-train diagnostic đã làm, backup toàn cache, cell liệt kê checkpoint tạm và cell rỗng. Chúng không bị xóa khỏi notebook gốc hoặc notebook 02; bằng chứng/kết quả vẫn giữ nguyên.

Không sao chép lại 12 GiB cache vào Drive mỗi lần. Checkpoint, histories, predictions, probabilities, figures và manifest của experiment vẫn được lưu vào Drive bằng vòng training đã kiểm thử. Baseline và các run không được chọn giữ nguyên. Nếu resume, best.pt/last.pt của run permutation được chọn sẽ được cập nhật theo tiến độ; đây là hành vi có chủ đích, không phải mọi artifact đều bất biến.

## Chính sách resume

`PERMUTATION_RESUME = "auto"` tìm last.pt trong các thư mục radar_permutation15_* dưới training_reports. Chỉ các manifest có signature/fit_config/decoders/initial hash khớp mới là ứng viên. Nếu nhiều run hợp lệ, chọn theo thời điểm tạo trong tên thư mục, không theo điểm. Payload last.pt được kiểm tra bằng weights_only=True trước khi cập nhật plan. Nếu payload của run đã chọn hỏng, dừng thay vì tự âm thầm train lại.

Có thể đặt biến thành đường dẫn last.pt cụ thể để chọn run; đặt None chỉ khi chủ động muốn thí nghiệm mới. Run đã early-stop/đủ max epoch được nạp và xuất lại kết quả, không optimizer step bổ sung. Run bị ngắt giữa epoch tiếp tục từ epoch hoàn tất đã lưu. Auto hiện tìm trong training_reports, không tự tìm bản sao trong session_backups; nếu thư mục gốc mất, cần khôi phục bản backup trước.

Baseline tham chiếu cố định tại `20261021T102934_656346Z/baseline_20261021T121809_411669Z`; không tự chọn baseline mới nhất. Nếu dữ liệu/baseline thiếu hoặc xác minh không khớp, dừng an toàn. Notebook này chạy từ runtime mới nhưng dùng dữ liệu/checkpoint đã có trên Drive, không phải recipe retrain toàn bộ mọi experiment từ raw data.

## Kiểm tra đã thực hiện

- So khớp source các cell nền tảng của file gửi với source dự án: setup/cache/model/restore/permutation đều khớp.
- `scripts/test_clean_run_all.py`: 5 code cells compile; không output cũ; preprocessing nguyên bản; AST toàn bộ model/restore/training functions khớp bản đã kiểm thử; không có baseline/dilation retraining; auto resume mới/cũ/nhiều run/không tương thích/đường dẫn sai đều kiểm tra.
- `notebooks/cells/test_radar_permutation.py`: augmentation không đổi nhãn/cửa sổ, validation không augmentation; train 2 epoch CPU với dữ liệu tổng hợp; ngắt/resume cho kết quả trùng chạy liên tục; run hoàn tất không tăng optimizer steps; từ chối resume khác signature.
- Chưa chạy end-to-end trên dữ liệu đầy đủ hoặc GPU Colab trong lượt sửa này. Không tuyên bố đã xác minh điểm mới hoặc độ tương thích bitwise giữa T4/L4.
