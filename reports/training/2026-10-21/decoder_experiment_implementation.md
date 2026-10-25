# Cell 9 — thử decoder có giới hạn

Nguồn `notebooks/cells/training09_decoder_experiment.py`, đồng bộ vào cell thứ chín của notebook training. Chưa có kết quả Colab thật; ảnh kiểm thử trong tmp là dữ liệu tổng hợp.

## Hợp đồng

Chạy sau các cell trước, cần DATA_ROOT, decode_probabilities, audit7_assert_same và đường dẫn baseline (ưu tiên DECODER9_BASELINE_DIR nếu được đặt, rồi AUDIT7_BASELINE_DIR/BASELINE_DIR). Không cần GPU, CIR hoặc feature cache; không load checkpoint, không inference, không optimizer. Đọc exports best epoch và kiểm tra report/CSV khớp decode từ probability. Xác nhận hash metadata/evaluator với manifest.

Yêu cầu decoder gốc high/low 0,35/0,20; gap/min 0,20/0,20 s, score mean probability. Nếu baseline khác thì dừng, không âm thầm chạy thiết kế thí nghiệm khác. Dùng evaluator chính thức với ignore_flagged=True, không lọc prediction bằng nhãn/metadata.

## 13 ứng viên, không mở rộng sau khi thấy điểm

- D00 baseline.
- D01/D02/D03: chỉ high thành 0,25/0,50/0,65.
- D04/D05: chỉ low thành 0,10/0,30.
- D06/D07/D08: chỉ minimum duration thành 0,10/0,40/0,60 s.
- D09/D10: chỉ merge gap thành 0/0,40 s.
- D11: high/low 0,50/0,30.
- D12: minimum duration/gap 0,40/0,40 s.

Không smoothing, time shift, duration cap, sửa quy tắc merge hay dùng metadata để xác định biên. Score của event được tính lại theo đúng mean probability trên interval cuối. Giữ thứ tự stream/prediction, validate CSV trước chấm. Lưu plan.json trước đánh giá các ứng viên. Đây là thiết kế cố định của lượt này, không có nghĩa chưa từng nhìn validation trước đó.

Chọn theo mean event F1 0,1/0,3/0,5; tie-break median absolute start error rồi FA/h tại 0,3. Nếu cả ba bằng nhau, ưu tiên ứng viên xuất hiện trước; baseline đứng đầu. Không ghi đè decoder/model/submission baseline; ứng viên tốt nhất chỉ được lưu thành đề xuất.

## Bảng và hình

- Toàn bộ ứng viên: mean F1, F1 từng tIoU, TP/FP/FN, precision/recall, FA/h, sai lệch biên, số predictions ignored. Điểm pp là 100 lần chênh lệch F1, không phải phần trăm tăng tương đối.
- Baseline và ứng viên đầu bảng theo stream; điểm toàn tập do evaluator gộp sự kiện, không trung bình F1 stream.
- Recall theo loại GT, không phải accuracy/phân loại hoặc precision theo loại.
- Từng GT evaluable: kept TP, gained TP, lost TP, still FN ở tIoU 0,3; ghép lại chính thức cho mỗi cấu hình, không coi pred index là ID ổn định giữa decoder.
- Chẩn đoán leave-one-stream-out: chọn decoder bằng bốn stream còn lại, xem score ở stream giữ ra. Weights đã chọn bằng toàn bộ val nên KHÔNG phải cross-validation độc lập hay ước lượng test. Không gộp kết quả này thành một điểm CV quảng bá.
- Hai PNG: so sánh 13 cấu hình; thay đổi theo stream và đường F1/tIoU.

Đầu ra baseline/decoder_experiment_<UTC>: plan.json, 13 prediction CSV, 13 report JSON, 6 CSV tổng hợp, 2 PNG, best_candidate.json. Biến DECODER9_DIR giữ đường dẫn. Kiểm tra hash các file baseline trước/sau để tránh ghi đè. Toàn bộ artifacts trước và tám cell trước được giữ nguyên.

## Kiểm thử

`python scripts/verify_training09.py`: PASS. Chạy toàn cell với năm stream xác suất tổng hợp, cả trường hợp prediction rỗng. Kiểm tra baseline/report đồng nhất, tổng TP/FP/FN/ignored theo stream, mẫu số recall, gained/lost TP khớp chênh lệch tổng, loại stream giữ ra khỏi bước chọn decoder, baseline-first khi tie, chặn NaN, output lưu đầy đủ. Kiểm tra model/config và file đầu vào không đổi. Đã xem hai hình tổng hợp, kiểm tra trục và nhãn.

Không có cơ sở hứa tăng điểm thật hoặc chữa năm FN Chute04 xác suất gần zero. Chờ kết quả Colab rồi chọn hướng training tiếp theo; không mở rộng search tùy hứng vì tập val chỉ có 67 event evaluable.
