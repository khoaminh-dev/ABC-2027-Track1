# Ensemble 50/50 — triển khai, chưa có kết quả Colab

Cell 11 trong notebook 02; source riêng `notebooks/cells/training11_fixed_ensemble.py`.

## Phạm vi cố định

Đọc probability validation từ checkpoint tốt nhất đã chọn của baseline và dilation x2. Chỉ thử trung bình xác suất từng frame với trọng số 0,5/0,5 rồi decode toàn stream bằng D08 (high 0,35; low 0,20; merge 0,20 s; min duration 0,60 s). Không trung bình logits, không chọn interval bằng GT, không dịch thời gian, không smoothing, không rà weight/threshold/epoch. Không chạy model inference, không training, không cần GPU hay cache CIR.

Đối chứng là hai mô hình đơn cũng dùng cùng D08. Metric chính mean event F1 tại tIoU 0,1/0,3/0,5; tIoU 0,7 chỉ diagnostic. Decision JSON so sánh bằng thứ tự chính thức (mean F1, median absolute start error, false alarms/hour), không tự triển khai ensemble hay thay baseline.

## Kiểm tra và phân tích

- Xác nhận hai run có metadata streams, preprocessing, RMS và source hashes trùng; xác nhận dilation đúng. Kiểm tra source hashes với dữ liệu/evaluator hiện tại.
- Load NPZ: đúng stream, số frame, float hữu hạn trong [0,1]. Decode lại probability bằng decoder gốc, đối chiếu prediction và report/summary đã lưu.
- Lưu SHA-256 của inputs kể cả best.pt, đối chiếu sau chạy. Không deserialize hoặc sửa weights. Các kiểm tra này xác nhận consistency giữa artifacts; không chạy lại inference để chứng minh probability được tạo từ weights.
- Dùng matching one-to-one chính thức ở tIoU 0,3 và 0,5. Đếm GT cả hai cùng match, chỉ baseline match, chỉ dilation x2 match, cả hai không match. Tiếp đó so baseline với ensemble: kept TP, gained TP, lost TP, still FN; lưu ID và matched tIoU từng GT. NaN ở matched_tiou nghĩa không được evaluator match tại ngưỡng này, không nhất thiết không có prediction chồng GT.
- Tổng group/transition bằng số GT evaluable, số matched bằng TP evaluator. Recall theo loại té chỉ dùng GT để audit, không làm đầu vào prediction.
- Union của GT matched giữa hai mô hình chỉ là thống kê bổ sung, không phải detector hay upper bound đảm bảo cho ensemble. Phép trung bình có thể tạo match mới nhờ thay biên, hoặc làm mất match do hạ xác suất. Không giả probability đã được calibration.

## Artifacts

Thư mục mới `context10_<UTC>/ensemble11_<UTC>/`: plan, probability ensemble, ba prediction CSV/report JSON, metrics, per-stream metrics, type recall, single-model overlap, transitions, event matches, comparison summary và một hình hai panel. Chạy lại tạo thư mục mới, không ghi đè run cũ. Không có thay đổi source/output mười cell trước.

Kết quả vẫn là development validation đã dùng để chọn hai checkpoint và D08, không phải test độc lập. Một ensemble có thể tăng điểm nhưng cần trả giá gần hai lượt model inference khi triển khai; cell này chỉ tận dụng probability có sẵn nên không đo chi phí inference đó.

## Verification local

`python scripts/verify_training11.py`: PASS. Full cell với dữ liệu synthetic, evaluator thật; chỉ bỏ import IPython.display và dùng display stub trên máy local. Kiểm tra normalization của phép trung bình và alignment, reject NaN/out-of-range/shape/stream lỗi, tái tạo report gốc, các tập match và transition ở hai tIoU, ignored predictions, one-to-one matching, prediction rỗng, đầu vào/RNG không đổi, rerun cùng metric/thư mục mới, artifacts/hình. Kiểm tra source/notebook khớp và giữ bằng chứng cũ.

Hình synthetic được xem để kiểm tra bố cục; không là kết quả nghiên cứu. Chưa chạy với artifacts thật trên Colab và chưa biết ensemble có tăng điểm.
