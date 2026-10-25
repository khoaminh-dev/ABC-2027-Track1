# Cell 8: audit tín hiệu Chute04

Nguồn: `notebooks/cells/training08_chute04_signal_audit.py`, cell cuối của notebook training. Chưa có kết quả Colab thật; các ảnh trong tmp là dữ liệu tổng hợp để kiểm thử.

## Phạm vi

Chạy sau cell 7 trong cùng runtime. Cần DATA_ROOT, cache_index và AUDIT7_DIR; có thể chỉ định AUDIT8_AUDIT_DIR tới kết quả audit đã lưu. Cần feature/target cache còn trên runtime. Không GPU, không inference mới, không load model, không cập nhật trọng số hoặc decoder. Không sửa nguồn dữ liệu, nhãn, cache hay artifacts baseline.

Đọc lại manifest, probability và prediction đã lưu, kiểm tra hashes từ settings cell 7. Nạp evaluator từ file đúng hash, ghép lại TP/FN ở tIoU 0,3 và đối chiếu bảng audit với metadata. Dùng matched tIoU thực sự để chọn TP, không nhầm best overlap với cặp ghép chính thức.

## Chọn ví dụ

Tối đa sáu ví dụ, có chủ đích:

- Chute04 val FN không có prediction chồng GT, p_max nhỏ nhất; thêm trường hợp vị trí khác nếu có.
- Chute04 val FN có overlap, best tIoU nhỏ nhất.
- Chute04 val TP gần trung vị matched tIoU, ưu tiên cùng vị trí với FN đầu.
- Một Chute04 train evaluable gần trung vị thời lượng ở mỗi vị trí của pool validation, tối đa hai vị trí. Không chọn theo biên độ hoặc kết quả mô hình.

Với kết quả hiện tại dự kiến 4 val + 2 train. Nếu nhóm thiếu thì bỏ qua, không bịa ví dụ. Train không có probability, không được gán TP/FN; array probability trong NPZ rỗng.

## Căn thời gian và tín hiệu

Mỗi cửa sổ là GT −4 giây tới GT end +5 giây, cắt theo biên stream. Chỉ đọc raw CIR tương ứng và một frame trước để tính đúng first difference tại đầu cửa sổ. Kiểm tra 50 Hz, thứ tự radar, shape, finite. Đối chiếu sai phân raw với channel delta trong cache và toàn bộ target cửa sổ với evaluator GT/ignored ±2s, positive có ưu tiên.

EMA residual lấy nguyên từ cache tính liên tục từ đầu stream, không reset ở đầu cửa sổ/biên segment. Cell không tính lại toàn bộ EMA nên kiểm tra delta và target không chứng minh mọi giá trị EMA đều đúng. Cache khác shape, target khác hoặc delta lệch bị từ chối.

RMS statistics: pooled RMS trên frame và range bin, chia train RMS theo radar/channel; không phải SNR. Đường theo thời gian dùng RMS của từng frame. Pre/post không được gọi là nền sạch vì có thể chứa hoạt động, sự kiện khác hoặc ignored. Peak delta offset không phải fall onset hoặc online latency. Repeat pair tính khi toàn bộ 368 bin của radar bằng frame trước; loại frame 0 không có tiền nhiệm.

## Trình bày và lưu

Một hình riêng mỗi ví dụ: probability + prediction (val), 3 radar raw CIR, 3 radar asinh(normalized EMA residual), delta RMS theo thời gian. Hai cột heatmap có thang riêng, nhưng mỗi cột dùng chung thang cho mọi radar/ví dụ; P99.5 chỉ là saturation để hiển thị. Trục delta dùng symlog với linthresh 0,1 và ticks rõ. GT hiện tại màu đỏ nhạt; GT khác/ignored hiển thị riêng trên probability panel. Biên composition chỉ để audit, không làm feature hay điểm reset.

Đầu ra: thư mục baseline/chute04_signal_audit_<UTC>, 6 CSV, tối đa 6 PNG + 6 NPZ cửa sổ, settings.json gồm hashes, preprocessing, selection, scale và giới hạn diễn giải. Biến AUDIT8_DIR giữ đường dẫn. Không in các câu yêu cầu dừng/gửi output hoặc có code comments.

## Kiểm thử

`python scripts/verify_training08.py`: PASS. Dùng HDF5 tổng hợp thật qua h5py, EMA liên tục và target cache chuẩn; chạy toàn bộ cell, chọn 4 val + 2 train, kiểm tra matching/metadata, timestamp/raw delta/target, các file đầu ra và input không bị sửa. Kiểm tra chủ động từ chối cache delta/target/timestamp sai; kiểm tra cửa sổ bị cắt tại hai biên stream. Đã xem hình val và train để kiểm tra bố cục.

Môi trường local có h5py cài riêng trong tmp/training08_testdeps cho test; không cài thêm gì trong cell Colab. Bảy cell trước và toàn bộ output người dùng được giữ nguyên; source cell 8 khớp file riêng. Không lấy kết quả tổng hợp làm bằng chứng về Chute04 thật.
