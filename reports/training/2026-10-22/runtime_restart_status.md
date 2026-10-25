# Runtime sau khởi động lại

Nguồn: output người dùng gửi ngày 22/10/2026. Đây là tóm tắt trạng thái, không phải bản sao toàn bộ output hoặc xác nhận trực tiếp filesystem Colab.

- Thiết lập và cache đã chạy lại; T4, Python 3.13.15, PyTorch 2.11.0+cu130.
- Số frame/nhãn và train RMS khớp output trước ở độ chính xác được hiển thị.
- Output tiếp theo là kiểm tra pipeline Cell 4, không phải chỉ Cell 3.
- Năm kiểm tra decoder/evaluator PASS; official sample mean event F1 0.31509.
- Model hiện tại không phát event, mean F1 0, TP/FP/FN = 0/0/67; optimizer steps trong Cell 4 = 0.
- Inference 368790 frame validation: 26.8 giây theo output. Không phải kết quả checkpoint baseline đã train.
- Chưa có output xác nhận checkpoint hoặc backup trên Drive sau restart. Cell tạm resume_01_find_checkpoint.py chỉ kiểm tra đường dẫn, không load model, train, hay sửa Drive.

## Cập nhật sau cell tìm checkpoint

Người dùng xác nhận best.pt baseline, best_val_probabilities.npz và best.pt dilation ×2 còn tồn tại. Có đường dẫn backup_manifest.json; chưa đọc nội dung/trạng thái hoặc xác minh checksum backup, nên chưa kết luận backup hoàn chỉnh. Output được lưu nguyên văn trong restart_checkpoint_discovery_output.txt.

Đã thêm Cell 13 (training13_restore_baseline.py) vào notebook 02: yêu cầu Cell 1–4 đã chạy, nạp riêng baseline epoch 12 bằng weights_only=True, đối chiếu signature cấu hình/metadata/RMS, hash trọng số, rồi inference toàn validation đối chiếu probabilities và điểm checkpoint/D08. Chỉ gán model sau khi kiểm tra PASS; không optimizer, không ghi đè run cũ, không resume training. Lưu kết quả xác minh trong run mới. Đã kiểm tra cú pháp và đồng nhất source/notebook tại máy; chưa chạy trên Colab.

## Sửa phụ thuộc Cell 4 sau lỗi khôi phục

Người dùng báo lỗi `Cần chạy Cell 1–4 trước: ['predict_full_streams', 'state_fingerprint', 'decode_probabilities', 'write_and_score_events', 'metric_row', 'VAL_GT', 'VAL_DURATIONS']`. Bằng chứng chỉ xác nhận bảy tên này thiếu trong globals tại thời điểm chạy; không xác định người dùng chưa chạy cell hay output thuộc runtime cũ.

Cell 13 hiện tự định nghĩa năm helper nguyên bản Cell 4 và dựng lại VAL_GT/VAL_DURATIONS từ evaluator/metadata. Chỉ cần trạng thái Cell 1–3; kiểm tra thêm cache tồn tại và context/core. Không cần chạy lại inference model khởi tạo của Cell 4. Source và notebook được cập nhật đồng nhất.

Kiểm tra local bằng `python -X utf8 notebooks/cells/test_restore_baseline.py`: PASS tái hiện thiếu bảy tên rồi tự dựng lại; PASS năm contract test decoder/evaluator gốc; PASS inference toy, coverage, core, phục hồi mode và RNG; PASS AST helper giống Cell 4. Test host không có h5py/IPython: không kiểm tra HDF5 IO hoặc UI display; không nạp checkpoint Drive và không kiểm chứng GPU thực tế tại máy local. Vẫn chờ output Colab.

## Kết quả Colab đã nhận: khôi phục PASS

Cell 13 sửa đổi chạy thành công: epoch 12; config/data/RMS/hash trọng số PASS. Cả năm stream (368790 frame) báo max/mean absolute probability error bằng 0.0 so với lần trước. Checkpoint decoder mean F1 0.72000; D08 0.75058; đúng mốc trước restart. Inference 27.1 s, không optimizer step. Đây là kiểm tra tái lập baseline trên cùng validation, không phải mô hình mới hoặc bằng chứng tổng quát hóa mới. Không xác nhận tính toàn vẹn của toàn bộ backup từ kết quả này.

Output người dùng được chuyển bảng sang plain text, giữ các số hiển thị, lưu trong restore_baseline_colab_output.txt và gắn vào output Cell 13 với provenance. Tin nhắn có các chữ svg nhưng không có nội dung hình, nên không lưu hoặc dựng thay ảnh.

Bước tiếp theo vẫn là inference baseline trên toàn bộ train bằng grid phủ kín (không dùng event-balanced train_loader), D08 cố định, evaluator giống validation; báo recall theo loại té và xác suất trong GT. Đây là in-sample diagnostic để phân biệt vấn đề học và tổng quát hóa; chưa viết/chạy cell tiếp theo.
