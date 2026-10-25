# Kiểm tra bộ lấy mẫu và mô hình — local, không phải Colab

Chạy `python scripts/verify_training03.py` với PyTorch CPU và cache NumPy tổng hợp: tất cả kiểm tra đạt.

- Cú pháp Python, nguồn trong notebook khớp file cell riêng, không comment code; output chuẩn bị dữ liệu của người dùng đã được nhập vào notebook, có metadata ghi rõ nguồn và việc không biết execution count.
- Forward/backward đầy đủ với batch (8, 3, 2, 400, 368); logits (8, 400), target (8, 200), 327,213 tham số. Loss/gradient hữu hạn, gradient khác 0, được xóa sau test. Không optimizer step.
- Train chỉ lấy stream train và event evaluable thuộc train; cùng epoch/index cho cùng cửa sổ, đổi epoch làm thay đổi cửa sổ. Batch 8 chứa bốn event-centered và bốn uniform. Các event gần đầu/cuối vẫn được lấy nhờ padding context, không loại hai giây đầu/cuối stream.
- Validation grid không phụ thuộc ground truth; phủ mỗi frame đúng một lần, kể cả phần core cuối không đủ 200 frame. Shape, thứ tự trục, normalization, padding và nhãn phần ngoài stream được đối chiếu.
- BCE chỉ dùng core 200 frame; gradient ngoài core và tại target -1 bằng 0. Thay logits vùng ignored không đổi loss; trường hợp toàn masked trả zero loss an toàn.
- Chế độ eval: thay tín hiệu tại phần đủ xa ngoài receptive field không làm đổi logits core, hỗ trợ kiểm tra không có normalization toàn cửa sổ làm rò context xa.

Không báo loss, thời gian CPU hoặc tỷ lệ positive của dữ liệu tổng hợp thành kết quả mô hình trên challenge. Chưa kiểm tra forward/backward CUDA/T4 bằng cache thật, chưa train/hội tụ, chưa chạy official evaluator hoặc có F1.
