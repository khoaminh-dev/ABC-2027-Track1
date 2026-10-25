# Thí nghiệm ngữ cảnh thời gian — triển khai, chưa có kết quả Colab

Cell 10: `notebooks/cells/training10_temporal_context.py`, đồng bộ vào cell cuối notebook 02. Giữ nguyên toàn bộ source/output của chín cell trước.

## Thiết kế

- TCN vẫn có năm residual block, dilation đổi [1,2,4,8,16] thành [2,4,8,16,32]. Số tham số không đổi: 327.213.
- Receptive field đường tích chập tính cả encoder là `5 + 4*sum(dilations)`: 129 → 253 frame (2,58 → 5,06 giây ở 50 Hz). Bán kính mới 126 frame; context tăng 100 → 150 frame mỗi bên. Input 400 → 500 frame; core giữ nguyên 200 frame. EMA còn mang thông tin quá khứ ngoài phạm vi này; không gọi đây là tổng lịch sử hoặc độ trễ online.
- Khởi tạo từ đầu, cùng seed và giá trị trọng số khởi tạo; kiểm tra fingerprint với baseline. Không fine-tune checkpoint epoch 12. Thay dilation và context, không thay số block, normalization, preprocessing, radar fusion, loss, masking, sampling, optimizer, learning-rate schedule hay ngân sách tối đa.
- Train core/nhãn được chọn giống baseline theo seed/epoch/index. Kích thước input khác có thể làm mẫu dropout/RNG tiêu thụ khác; không hứa hai quỹ đạo SGD chỉ khác dữ liệu đầu vào hoặc tái lập bitwise trên CUDA.
- Giữ nguyên ba decoder chọn epoch và early stopping của baseline, tối đa 30 epoch, 2.048 window/epoch, batch 8. D08 không chọn epoch, không quyết định dừng sớm. Cuối run so sánh hai checkpoint bằng cả D00 và D08 cố định, cùng evaluator chính thức.
- Chỉ một seed, checkpoint chọn trên validation đã dùng phát triển. Đây là thí nghiệm development; chưa phải bằng chứng tổng quát hoặc kết quả test.

## Tính toàn vẹn và artifacts

Run riêng `training_reports/<run>/context10_<UTC>`, có plan, manifest, best/last checkpoint, optimizer/RNG cho resume, history, probability, prediction/report chính thức, bảng so sánh tổng, theo stream, recall theo loại té, một hình so sánh.

Kiểm tra metadata/preprocessing/budget/decoder với manifest baseline trước train. Fingerprint và checksum xác nhận không thay baseline model hoặc artifacts. Các global context tạm thời được phục hồi trong finally, kể cả khi ngắt; RNG bên ngoài được phục hồi. `model` vẫn là baseline; mô hình mới nằm trong `context10_model`, có `abc2027_config` riêng. Khi inference lại mô hình mới bằng helper cũ phải dùng `context10_runtime(CONTEXT10_MODEL_CONFIG)` và loader được tạo đúng context mới.

Chạy lại cell trong cùng runtime dùng `CONTEXT10_RESUME_FROM` để resume completed epoch. Sau khi runtime bị xóa, cần dựng lại cache/definitions và trỏ biến này tới đường dẫn last.pt đã lưu. Không resume vào baseline, không kéo dài run đã dừng sớm. Muốn một run mới phải chủ động đặt `CONTEXT10_RESUME_FROM = None`.

## Kiểm tra trên máy local

`python scripts/verify_training10.py` PASS:

- Source/notebook khớp; các output cũ còn nguyên; không có comment trong cell.
- Kiến trúc thật: số tham số, dilation, fingerprint khởi tạo, forward/backward 500 frame, gradient hữu hạn; crop context 150 xuống 126 vẫn cho kết quả core tương đương ở eval mode.
- Cửa sổ synthetic: cùng train core, sampling, targets và vùng feature chung.
- Full cell trên dữ liệu synthetic với mô hình nhỏ và CPU: train, stitching, evaluator, chọn checkpoint và bốn so sánh model×decoder, bảng/hình/artifacts. Chỉ bypass GPU guard và import display trong test vì local không có GPU/IPython; không thay source chạy Colab.
- Chạy lại completed run không thêm optimizer step; từ chối resume baseline.
- Ngắt sau epoch hoàn chỉnh rồi resume cho trạng thái CPU giống run liên tục; baseline và globals/RNG được giữ nguyên.

Chưa chạy training trên CIR thật, chưa kiểm tra tốc độ/T4 hoặc cải thiện điểm. Các số/hình synthetic chỉ phục vụ kiểm thử, không là kết quả nghiên cứu.
