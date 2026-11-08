# Test submission — historical best event-fusion bundle

## Cập nhật theo form nộp: cần đủ 5 cột

Form do người dùng cung cấp liệt kê `stream_id,t_start,t_end,score,t_alarm`, dù README v1.1
và validator cho phép thiếu `t_alarm`. Đã thêm **cell 6** vào notebook đã chạy, giữ nguyên năm cell
và output lịch sử. **Chỉ chạy cell 6** để chuyển CSV hiện có; không cần GPU hay chạy lại inference.
Sau restart, cell 6 tự mount Drive và dùng đường dẫn run đã hoàn tất.

File cuối để nộp: `<test_run>/submission_5columns/test_submission.csv`.
Thêm `t_alarm=t_start`: quy ước offline trùng fallback evaluator, **không phải timestamp cảnh báo online đo thực tế**.
Bảo toàn nguyên văn bốn trường gốc, thứ tự event, file gốc và manifests cũ. Thư mục mới có
`format_verification.json`, notes và CSV năm cột đã validate. Không sửa checkpoint/decoder.
Test: `python scripts/test_submission083_alarm.py`; kiểm tra report chính thức (kể cả latency) không đổi.
Các mô tả bốn cột/không t_alarm phía dưới là quy trình tạo **bản trung gian lịch sử** trước bước chuyển đổi.

Ngày chuẩn bị: 2026-11-02. Quy tắc đối chiếu: README v1.1 do người dùng cung cấp,
bản lưu `README_test_v1.1_reference.md` cạnh tài liệu này.

Đối chiếu output đã lưu của experiments 06/07/08: anchor chính xác
`0.8320413436692506`; không có phương án mới nào trong các run đó vượt anchor.
Không suy ra thêm chữ số từ bảng đã làm tròn 0,83204.

## Chạy

Mở `notebooks/submission/01_best083204_test_submission.ipynb` bằng Colab, chọn GPU, Run all.
Không cần main/baseline/restore notebook trước. Mặc định dữ liệu ở
`/content/drive/MyDrive/ABC2027/data_abc`.

ZIP được tìm ở `stream/`, `streams/` hoặc gốc của `ABC2027` và `data_abc`.
Nếu không tìm thấy hoặc có nhiều bản, điền `ZIP_PATH` chính xác ở cell đầu.
Không tự lấy một ZIP ngẫu nhiên, bundle mới nhất hay weights vừa train lại.

Bundle duy nhất:
`ABC2027/event_fusion_experiments/20261026T044204_246985Z/selected_event_pipeline`.
Nếu đã di chuyển nguyên bundle, sửa `BUNDLE_ROOT`.

## Phương pháp được khóa

Bốn old CNN–TCN, mỗi weight .1875; hai context CNN–TCN, mỗi weight .125.
Tổng blend frame probability 75/25 dùng float64 cộng trực tiếp sáu member rồi cast float32.
Context mean .5/.5 tạo proposal D08 (.35/.20, gap .20s, min .60s).
Blend tạo anchor E35 (.80/.30, gap .40s, min .20s).
Policy `blend_rescue_dual_moderate`: proposal không overlap và mỗi context model có ít nhất
20% frames đạt p≥.35. Điểm là thứ tự ưu tiên anchor trước proposal, không phải calibrated probability.

Không sửa biểu diễn đã học: 368 thành phần là 184 complex bins dạng I-block/Q-block.
129 context descriptors cũ vẫn giữ thứ tự và cách tính; bốn nhóm 92 thành phần không được
diễn giải thành bốn dải khoảng cách vật lý. Sửa feature ở giai đoạn này sẽ không còn tái lập weights cũ.

## Kiểm tra trước test

- SHA-256 của artifacts, checkpoint, pipeline, evaluator; model fingerprint sau nạp.
- Policy/report đúng bundle lịch sử .83204; không âm thầm dùng phương án khác.
- Inference lại validation H5, đối chiếu từng member với probability trong checkpoint
  (`rtol=1e-5, atol=2e-6`), event order/bounds, score, TP/FP/FN .1/.3/.5/.7 và mean F1.
- Validation chỉ kiểm chứng bản đã chọn; không dùng chọn lại, fit hay thay ngưỡng.
- Sai khác: dừng và điều tra trước test. CUDA/phần cứng mới có thể tạo sai khác số học.

## Giải nén, xử lý và lưu

Chỉ chấp nhận đủ `stream_00.h5`…`stream_04.h5` trong ZIP, bất kể prefix thư mục.
Từ chối traversal, symlink, entry mã hóa, H5 trùng/tên lạ, external HDF5 datasets.
Không thực thi/extract script từ ZIP. CRC khi đọc, SHA khi lưu. Không ghi đè train/val.

H5 lưu tại `ABC2027/submission_data/test_v1/<zip_sha>/test/`.
Kết quả lưu tại `ABC2027/submissions/<RUN_TAG>/<contract_hash>/test_<zip_hash>/`:

- `test_submission.csv`: **file nộp**, chỉ bốn cột BTC.
- `members/*.npz` và JSON: sáu xác suất/frame, identity, checksum, exact coverage.
- `proposal_decisions.csv`, `stream_coverage.csv`: giải thích rule và đủ năm stream.
- `completion.json`, `output_manifest.json`: bằng chứng hoàn tất/toàn vẹn.
- `SUBMISSION_NOTES.txt`: khai báo dùng dữ liệu, xử lý độc lập, offline.

Thư mục cha còn chứa kết quả validation, code inference và bản README quy tắc.
Cache lớn tạm thời của một stream ở runtime, được xóa sau inference; input/kết quả chính ở Drive.
Run all sau mất runtime sẽ reuse stream hoàn tất nếu contract/checksum khớp. Đổi môi trường tạo
contract khác; không âm thầm trộn xác suất của hai GPU/code khác nhau. Không chạy hai runtime cùng tag.
Nếu extraction còn `.pending`, notebook có thể đọc lại entry; file hoàn tất có marker được giữ.

## Quy tắc và giới hạn

Từng test stream được reset state, preprocessing, context và inference riêng. Không tìm đoạn lặp,
không alignment nội dung giữa test/train/val. SHA toàn file chỉ phục vụ integrity/resume.
Không đọc test GT/segment metadata, không fit RMS/scaler trên test, không dùng LIARA nguồn/external copy.
Non-causal được phép; không thêm `t_alarm`. Không phát hiện event ở một stream thì không tạo dòng giả.
Review khai báo với toàn bộ hoạt động của nhóm trước khi nộp thủ công. Không tự submit form.

0,83204 là development, không phải điểm test. Các test local dùng H5 tổng hợp và kiến trúc thật
để kiểm thử logic; không thay cho chạy bundle/dữ liệu thật trên Colab.

Build: `python scripts/build_submission083.py`.
Test: `python scripts/test_submission083.py`.
Notebook/source cũ và output thí nghiệm đã chạy được giữ nguyên.
