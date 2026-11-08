# Đóng gói supplementary — 08/11/2026

## Phạm vi người dùng duyệt

Dọn project, lấy artifact trên Drive (trừ dữ liệu), tạo một ZIP gồm code, checkpoints,
configuration, README để máy mới tái lập hệ development mean F1 0.8320413436692506.
Không tự nộp form, không đẩy Git, không thay phương pháp.

## Artifact

- Đã tải `selected_event_pipeline` của run `20261026T044204_246985Z` từ Drive.
- ZIP tải đầu tiên lưu trong `artifacts/incoming/`; bundle bất biến trong `artifacts/best_083204/`.
- Đủ 6 checkpoint, RMS, context scaler, decoder/policy và báo cáo gốc.
- Kiểm tra 34 entry ở hai tầng manifest PASS. Một bytecode được manifest cũ niêm phong nên giữ nguyên,
  không chạy/ghi đè; entry point portable dùng source và tắt ghi bytecode.

## Kiểm chứng

- Môi trường Python 3.13.7 riêng; PyTorch 2.11.0+cu130; GPU RTX 3050 6 GB.
- Chạy toàn bộ 5 CIR validation H5 thật, kiểm tra xác suất từng member trong tolerance lịch sử,
  thứ tự/biên event và TP/FP/FN tại .1/.3/.5/.7.
- PASS mean F1 = 0.8320413436692506; tại .3: 55 TP, 7 FP, 12 FN. Xuất 74 dự đoán gồm cả dự đoán ignored.
- Báo cáo lưu `supplementary/results/validation_rtx3050/`; bản nhỏ được chép vào `reference/local_verification/` của ZIP.
- Smoke test dùng code portable thật: backbone parity; train/resume base và context;
  train-only scaler; ignored/core mask; inference raw H5 qua sáu mạng và CSV hợp lệ.
- Chưa chạy lại toàn bộ 6 model từ khởi tạo tới hội tụ. Không tuyên bố scratch train chắc chắn ra đúng score cũ.
- Kiểm thử context lịch sử thất bại ở notebook/builder parity; không sửa notebook đã có output để che lỗi.
  Gói nộp có test riêng kiểm tra trực tiếp code được giao.

## Dọn thư mục có thể khôi phục

Kiểm tra cuối: giải nén ZIP sang `releases/cleanroom_20261108/final/`, cài hai file requirements
trong một venv thứ hai độc lập. PASS manifest gói, 34 entry manifest bundle, toàn bộ raw validation
(mean F1 0.8320413436692506) và cả sáu nhóm smoke test. Báo cáo và manifest của payload đã chạy
được lưu trong `reference/cleanroom_verification/`. Sau kiểm chứng chỉ bổ sung bằng chứng/tài liệu,
không đổi code thực thi hoặc checkpoint.

- `tmp/training08_testdeps` → `archive/cleanup_20261108/training08_testdeps` (dependency cũ không tương thích).
- Các nội dung còn lại của `tmp/` → `archive/cleanup_20261108/project_tmp/`, gồm backup notebook,
  preview và kết quả kiểm thử/render cũ. Không xóa vĩnh viễn.
- README cũ giữ tại `archive/cleanup_20261108/README_before_supplementary.md`.
- README hiện hành chuyển sang hướng dẫn gói nộp; `PROJECT_MAP.md` chỉ rõ vai trò từng thư mục.
- Không dời cấu trúc notebook/cells/scripts lịch sử vì có liên kết và import phụ thuộc.
- Thêm ignore cho môi trường, artifact, ZIP, kết quả local; bộ đóng gói sử dụng allowlist riêng.

## Tái tạo gói

`scripts/build_supplementary.py` trích code và sao bundle; không ghi đè notebook gốc.
`scripts/seal_supplementary.py` tạo config inventory, khóa phiên bản, manifest và ZIP.
Chỉ chạy seal bằng môi trường đã kiểm chứng. Không đưa thư mục môi trường hoặc raw data vào ZIP.
Khi chỉnh code, chạy test và validation trước khi seal lại; bằng chứng clean-room cần được cập nhật.
