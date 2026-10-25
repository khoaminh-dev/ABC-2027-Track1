# Audit lỗi baseline: cách chạy và kiểm chứng

Nguồn: `notebooks/cells/training07_error_audit.py`, cell thứ bảy của `notebooks/02_Training_Colab.ipynb`.

## Phạm vi

Cell đọc artifacts của checkpoint tốt nhất từ `BASELINE_DIR`, hoặc đường dẫn được đặt rõ trong `AUDIT7_BASELINE_DIR`. Không train, không inference mới, không thay đổi global model, không chỉnh decoder, không cần GPU hay cache CIR. Cần Drive đã mount, `DATA_ROOT` và hàm `decode_probabilities` của notebook. Chạy ngay sau cell training trong cùng runtime là cách dùng thông thường.

Đầu vào: manifest, summary, report, prediction CSV và probability NPZ do cell training xuất. Kiểm tra hash metadata/evaluator so với training; kiểm tra tên stream, độ dài và miền xác suất; decode lại bằng cấu hình đã chọn; so sánh toàn bộ prediction và report với artifacts đã lưu. Evaluator được nạp mới từ đúng file đã kiểm tra hash. Cell không mở checkpoint pickle; kết quả là audit các exports đã lưu, không phải xác minh độc lập bằng cách chạy lại weights.

## Đánh giá

- Dùng trực tiếp `_match_stream` của evaluator, giữ nguyên thứ tự CSV và tie-breaking theo score. Match evaluable trước, sau đó loại unmatched prediction chồng ignored ±2 giây.
- Báo cáo tổng TP/FP/FN/ignored ở các tIoU chính thức; bảng theo stream có mean F1 và số đếm tại 0,3. Mean F1 toàn tập tính từ số đếm gộp, không phải trung bình bảng per-stream.
- Phân loại FP theo quan hệ khoảng thời gian: không chồng evaluable, chồng nhưng tIoU dưới ngưỡng, hoặc cạnh tranh GT đã được ghép. FN có ba nhóm đối xứng. Đây là mô tả hình học, không tự kết luận nhầm ADL, mất tín hiệu, lỗi nhãn hoặc nguyên nhân radar.
- Một FP và một FN có thể thuộc cùng một lỗi định vị; không cộng hai loại như số tình huống độc lập.
- GT probabilities tính trên các frame có thời điểm thuộc khoảng GT nửa mở. `p_max` không phải score prediction; fraction vượt ngưỡng không tự quyết định kết quả decoder vì còn hysteresis/merge/minimum duration.
- Sai lệch signed = prediction − GT, chỉ trên TP tại tIoU 0,3. Không diễn giải thành độ trễ online; không bao gồm FN.
- Hình minh họa chọn có chủ đích theo từng loại lỗi, tối đa sáu trường hợp; không dùng tỷ lệ trong các hình để ước lượng tỷ lệ lỗi toàn tập. Cửa sổ dài hơn 24 giây được cắt quanh tâm và ghi nhận rõ.

## Lưu kết quả

Thư mục mới: `BASELINE_DIR/error_audit_<UTC timestamp>/`. Không ghi đè artifacts baseline.

10 CSV: metrics_by_tiou, per_stream, ground_truth_audit, prediction_audit, matched_pairs, error_categories, boundary_summary, selected_cases, ground_truth_with_ignored, plot_windows. Hai hình tổng quan và tối đa sáu hình riêng; settings.json ghi cấu hình, hash đầu vào, provenance và giới hạn diễn giải. `AUDIT7_DIR` giữ đường dẫn đầu ra trong runtime.

## Kiểm thử đã chạy local

`python scripts/verify_training07.py`: PASS.

- Match evaluable trước ignored; biên ignored ±2 giây dùng overlap dương nghiêm ngặt; score bằng nhau; cạnh tranh một GT/một prediction; dấu sai lệch biên/thời lượng.
- GT/prediction rỗng; 100 tình huống ngẫu nhiên đối chiếu số đếm với evaluator.
- Metadata và sample submission thật: khớp 34 TP, 100 FP, 33 FN, 6 ignored ở tIoU 0,3. Xác suất giả dùng chỉ để kiểm thử đường đi thống kê, không phải xác suất của sample energy.
- Chạy toàn cell với artifacts tổng hợp, tạo đủ CSV/PNG/settings, kiểm tra artifacts baseline không bị thay đổi. Chạy toàn cell lần nữa với zero predictions để kiểm tra không có TP. Report không khớp và probability NaN bị chặn.
- Đã xem trực tiếp ba PNG tổng hợp để kiểm tra trục, chú giải và bố cục. Ảnh kiểm thử nằm trong `tmp/training07_verification/`, không phải kết quả mô hình thật.
- Đồng bộ cell mới, giữ nguyên sáu cell trước và output; kiểm tra lại archive kết quả training trước đó đạt. Cell mới không có code comment hoặc câu in yêu cầu dừng/gửi kết quả.

Chưa nhận checkpoint/probability/prediction gốc từ Colab vào máy local. Chưa có kết quả audit mô hình thật; không suy diễn số lượng từng loại lỗi trước khi người dùng chạy cell.
