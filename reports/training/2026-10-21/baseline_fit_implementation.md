# Baseline training: cấu hình và kiểm tra trước khi chạy Colab

Ngày: 21/10/2026. Nguồn cell: `notebooks/cells/training06_baseline_fit.py`, cell thứ sáu trong `notebooks/02_Training_Colab.ipynb`. Chưa có kết quả training thật từ cell này; hình kiểm tra trong tmp dùng dữ liệu giả lập.

## Cấu hình lượt đầu

- Khởi tạo FallTemporalNet với seed 2027, cùng kiến trúc 327,213 tham số, EMA residual + frame difference và normalization đã fit train. Không load checkpoint tiny-overfit.
- Tối đa 30 epoch; 2,048 cửa sổ được lấy mẫu mỗi epoch, batch 8, 256 optimizer steps/epoch. 50% cửa sổ quanh event evaluable, 50% uniform; seed kết hợp số epoch để đổi cửa sổ. Mọi stream train là ứng viên, không có nghĩa quét tất cả frame mỗi epoch.
- Train mode bật dropout; float32, masked BCE, AdamW lr 3e-4, weight decay 1e-4, gradient clip norm 5. Warmup hai epoch, sau đó cosine xuống 3e-5 ở epoch 30. Không nhân thêm class weight theo tỷ lệ nền toàn tập.
- Validation quét toàn bộ năm stream sau mỗi epoch, ghép core trước khi decode. Vùng ignore không được dùng để xóa prediction; evaluator chính thức xử lý sau. Không cung cấp t_alarm giả.
- Ba cặp ngưỡng được chốt trong code trước khi xem kết quả: high/low = 0.35/0.20, 0.50/0.30, 0.65/0.40. Giữ gap và duration từ decoder đã kiểm tra (0.2 s, 0.2 s). Có lưu riêng đường điểm của cặp cố định 0.50/0.30.
- Chọn epoch/decoder bằng mean event F1 tại tIoU 0.1/0.3/0.5, rồi median absolute start error và FA/h tại 0.3 theo thứ tự tie-break chính thức. Đây là điểm phát triển trên validation đã dùng chọn mô hình và ngưỡng, không phải ước lượng test độc lập.
- Early stopping khi đã chạy ít nhất 10 epoch và có 8 epoch liên tiếp không cải thiện primary mean F1 quá 1e-4 so với mốc patience. Cải thiện tie-break vẫn có thể cập nhật best.pt nhưng không reset patience. Giới hạn 30 epoch tương đương tối đa 7,680 optimizer steps.

## File và tiếp tục chạy

Mỗi lượt mới nằm trong RUN_DIR/baseline_<timestamp UTC>. Manifest ghi seed, config, model/preprocess, thống kê stream và hash metadata/evaluator; không hash toàn bộ HDF5 hoặc cache hàng GiB. Cache_dir bị loại khỏi chữ ký để có thể tạo lại cache ở runtime mới.

- last.pt lưu epoch hoàn tất, model cuối epoch, optimizer, Python/NumPy/Torch RNG, lịch sử, trạng thái early stopping và bản best đi kèm. Ghi qua file pending rồi replace; thao tác này giảm nguy cơ file đích dở dang, không phải bảo đảm chống mọi lỗi đồng bộ Google Drive.
- best.pt lưu model, decoder, report và probability của epoch tốt nhất. Khôi phục model tốt nhất vào biến model khi cell kết thúc. last.pt vẫn giữ trạng thái cuối epoch để resume training đúng vị trí.
- Lưu CSV prediction từng epoch/decoder, history.csv, decoder_history.csv, best_val_predictions.csv, best_val_probabilities.npz, best_val_report.json, summary.json và training_curves.png.
- BASELINE_RESUME_FROM được gán đường last.pt của lượt hiện tại. Chạy lại cell trong cùng runtime sẽ resume từ epoch hoàn tất gần nhất. Sau reset runtime, dựng lại các đối tượng/cache cần thiết rồi đặt BASELINE_RESUME_FROM đến last.pt trên Drive trước khi chạy cell 6.
- Mid-epoch không được checkpoint: nếu ngắt, phần epoch chưa hoàn tất sẽ chạy lại. Checkpoint epoch 0 được tạo trước lượt train đầu. Nếu ngắt trước cả checkpoint epoch 0, chưa có last.pt để resume; đặt BASELINE_RESUME_FROM = None để tạo run mới.
- Checkpoint sai loại (ví dụ tiny diagnostic), khác config hoặc signature dữ liệu/preprocess bị từ chối. Muốn thay ngân sách/hyperparameter thì tạo run mới. Run đã early-stop hoặc đã hoàn tất không tự train thêm khi resume.
- AdaptiveAvgPool2d backward trên CUDA vẫn có giới hạn deterministic đã ghi ở cell 3/5; cố định seed và checkpoint RNG không bảo đảm bitwise reproduction trên T4. Checkpoint không chứa raw CIR gốc.

## Kiểm tra cục bộ

Chạy `python scripts/verify_training06.py`: đạt. PyTorch local 2.13 CPU; người dùng hiện dùng 2.11 CUDA. Test dùng model nhỏ có dropout để kiểm tra vòng training/resume và tín hiệu tổng hợp đúng shape cache, cùng evaluator chính thức. Gradient/optimizer trên kiến trúc thật đã được kiểm tra ở cell 5; lượt này tập trung các rủi ro mới của loop/checkpoint.

- Notebook/source khớp, sáu cell, output năm cell trước giữ nguyên và cell mới không có comment code.
- Chạy toàn cell, sampling train, masked frame accounting, learning rate đầu/cuối, validation toàn stream, ba decoder và official ranking.
- Checkpoint weights_only=True đọc được; best/last, report, prediction, probability, history và plot được tạo. Đã xem hình để kiểm tra nhãn/trục/bố cục; không diễn giải số liệu giả lập thành kết quả trên CIR.
- Chủ động gây KeyboardInterrupt sau khi lưu epoch 1 rồi resume: model cuối epoch, best model, train loss, điểm validation và số optimizer steps khớp chính xác lượt CPU chạy liền. Test có dropout để phát hiện lỗi RNG.
- Resume config khác bị từ chối; early-stopped run resume không thực hiện cập nhật thêm.

Chưa đo hội tụ trên CIR thật, tốc độ T4, độ bền lưu file khi Drive gặp lỗi, hay điểm challenge. Bước tiếp theo của quy trình là người dùng chạy đúng một cell và gửi lịch sử/điểm/biểu đồ để phân tích.
