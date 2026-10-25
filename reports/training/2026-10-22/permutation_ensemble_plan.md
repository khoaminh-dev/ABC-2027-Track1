# Ensemble baseline / radar permutation — kế hoạch chốt trước

Cell: `notebooks/cells/training16_permutation_ensemble.py`. Được thêm làm cell code cuối của notebook RunAll (bước 6) và notebook lịch sử (cell 16).

- Trộn xác suất từng frame: 0,5 baseline + 0,5 permutation, tính trung bình float64 rồi chuyển float32. Không trộn logit, lấy max, dịch thời gian hoặc chọn prediction theo GT.
- D08 cố định: high 0,35; low 0,20; merge gap 0,20 giây; min duration 0,60 giây; score là xác suất trung bình trên interval cuối.
- Mặc định baseline epoch 12 đã khôi phục và run permutation hiện tại `PERM15_DIR`; nếu runtime mới, dùng đường dẫn run permutation ngày 22/10/2026 người dùng đã gửi. Có override đường dẫn rõ ràng; không tự chọn run theo điểm.
- Đối chiếu metadata, nguồn dữ liệu/evaluator, signature, trọng số, epoch, probability NPZ với checkpoint; tái tạo prediction/report theo decoder gốc trước khi đánh giá D08.
- Dùng evaluator chính thức, ignore-flagged. Báo cáo điểm gộp toàn val, từng stream, recall theo loại, các GT thêm/mất match tại tIoU 0,3 và 0,5. Union match của hai model chỉ là chẩn đoán, không phải điểm ensemble.
- Lưu vào thư mục `ensemble16_<timestamp>` mới dưới run permutation: plan/hashes, xác suất trộn, prediction CSV và report JSON của ba ứng viên, bảng chẩn đoán, hình và comparison summary. Không đổi artifacts đầu vào, trọng số trong RAM hoặc submission. Mỗi lần chạy tạo thư mục khác.
- Không train/inference lại; không quét trọng số/decoder/checkpoint; validation là development, không phải đánh giá test độc lập.

## Kiểm thử trước khi bàn giao

`python -X utf8 notebooks/cells/test_permutation_ensemble.py`: PASS. Chạy toàn cell bằng artifacts tổng hợp CPU và evaluator chính thức; xác nhận match/ignore, phép trộn, decoder giống baseline, từ chối stream/shape/NaN/range sai và NPZ khác checkpoint; chạy lại không ghi đè kết quả, artifacts đầu vào không đổi.

`python -X utf8 scripts/test_clean_run_all.py`: PASS. Sáu cell hợp lệ; các hàm preprocessing/model/restore/training giữ nguyên; auto-resume vẫn hoạt động. Notebook desktop đồng bộ với bản project, output lịch sử permutation giữ nguyên.

Chưa chạy cell ensemble trên dữ liệu Colab thật; chưa có điểm ensemble mới.
