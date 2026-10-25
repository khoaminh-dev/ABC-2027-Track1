# Cell 15 — radar permutation từ cùng khởi tạo baseline

Trạng thái: đã viết vào notebook 02 và source riêng; kiểm tra trên CPU với dữ liệu tổng hợp. Chưa chạy training GPU/Colab, chưa có điểm mới.

## Giả thuyết và phạm vi thay đổi

Full-train diagnostic cho thấy Chute04 train 41/41 TP nhưng val 6/14 tại tIoU 0.3. Đợt này thử giảm phụ thuộc vào thứ tự radar bằng augmentation; chưa coi radar identity là nguyên nhân đã xác định. Mỗi cửa sổ train được chọn đều một trong sáu hoán vị, gồm thứ tự gốc với xác suất 1/6. Hoán vị sau chuẩn hóa/asinh đúng radar vật lý; toàn bộ trục thời gian và cặp kênh EMA/delta cùng di chuyển. Không thay nhãn, range bin, cửa sổ, số mẫu, hay bật RadarDropout.

RNG augmentation riêng theo seed/epoch/index/namespace 1501; không dùng RNG lấy mẫu cửa sổ và không tiêu thụ RNG dropout toàn cục. Những mẫu được lấy, lịch epoch, nhãn và core loss giữ nguyên so với sampler baseline. Tính bất biến thứ tự có thể làm mất thông tin vị trí hữu ích; đây là thí nghiệm có thể tăng hoặc giảm điểm.

## Đối chứng

- Đọc fit_config và ba selection decoders trực tiếp từ manifest baseline đã lưu, không dựa vào FIT_CONFIG còn trong RAM của Cell 6.
- Khởi tạo từ đầu theo cùng seed, kiểm tra hash toàn bộ state ban đầu bằng initial_model_sha256 trong summary baseline. Không fine-tune epoch 12.
- Giữ kiến trúc, preprocessing, RMS, sampler 50/50, masked BCE, AdamW, LR schedule, số mẫu/epoch và budget tối đa/early stopping như baseline.
- Chọn checkpoint bằng đúng ba cấu hình decoder gốc, cùng tie-break và early stopping. D08 chỉ so sánh checkpoint cuối, không dùng chọn epoch mới. Không mở rộng search decoder.
- Một seed là screening; validation đã dùng cho development nhiều lần. Không tuyên bố kiểm định độc lập hoặc ý nghĩa thống kê từ một mức tăng nhỏ.

## Tính độc lập và an toàn runtime

Cell định nghĩa riêng các helper perm15_* và vòng training kế thừa từ baseline; không chạy lại Cell 6 và không yêu cầu Cell 6/7/9/10 còn trong bộ nhớ. Cần Cell 1–3 và khôi phục PASS ở Cell 13. Không đổi model baseline toàn cục; model mới giữ ở PERM15_MODEL.

Vòng training có loại checkpoint riêng abc2027_radar_permutation_* và signature chứa augmentation. Lưu best.pt, last.pt, lịch sử, manifest và probabilities vào thư mục mới radar_permutation15_* dưới RUN_DIR. Không ghi vào thư mục baseline. Hash artifact baseline và model được kiểm tra trước/sau. Khôi phục RNG ngoài thí nghiệm sau khi training, kể cả khi lỗi.

last.pt có optimizer/RNG/history và best của các epoch đã hoàn tất. Trong cùng runtime, chạy lại cell dùng PERM15_RESUME_FROM để tiếp tục, không tự tạo run mới. Nếu bị ngắt giữa epoch, làm lại từ epoch hoàn tất gần nhất. Sau restart phải dựng lại runtime/cache và nạp baseline; đặt PERM15_RESUME_FROM về đúng last.pt của run permutation. Không resume từ best.pt, checkpoint baseline hoặc checkpoint dilation. Kiểm tra loại/signature/config trước khi ghi lại plan của run resume.

## Đầu ra người dùng cần gửi

Log training; checkpoint đã chọn; bảng baseline vs radar_permutation cùng D08; recall từng loại tại tIoU 0.3/0.5; event gained/lost và xác suất trên GT; tổng số cửa sổ theo sáu permutation; hình training loss, selection metric và F1 theo tIoU. Kết quả là validation development, không tự áp dụng vào submission hoặc ensemble cũ.

## Kiểm thử

`python -X utf8 notebooks/cells/test_radar_permutation.py`:

- PASS đầy đủ sáu hoán vị, nhãn/cửa sổ không đổi, trục radar giữ nguyên time/channel/range, validation không augmentation.
- PASS cùng epoch/index cho cùng permutation, đổi epoch thay đổi chuỗi, không tiêu thụ RNG toàn cục.
- PASS training hai epoch trên mô hình CPU nhỏ, thống kê permutation, best/last artifacts và torch.load(weights_only=True).
- PASS mô phỏng ngắt sau khi lưu epoch 1 rồi resume: state cuối, loss, permutation counts, best epoch và report trùng chạy liền mạch trên CPU.
- PASS từ chối resume nếu cấu hình augmentation khác.
- Source khớp cell notebook; không sửa source các cell trước. Test không kiểm chứng thời gian chạy/chất lượng GPU thực tế hay bitwise determinism CUDA. Các toán tử CUDA không deterministic hoàn toàn vẫn là hạn chế của pipeline cũ, không được che giấu bởi test CPU.
