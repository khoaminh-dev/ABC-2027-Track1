# Kiểm tra mô hình trên Colab T4

Nguồn: output người dùng cung cấp ngày 21/10/2026, không truy cập trực tiếp runtime hoặc file Drive. Lưu bản chép ở model_smoke_colab_output.txt, số liệu máy đọc ở model_smoke_colab_metrics.json; output cũng được nhập vào cell thứ ba trong notebook. Không nhận ảnh/SVG thực tế.

## Kết quả

- Forward/backward trên CUDA hoàn thành; loss 0.570171, norm gradient 3.296784 hữu hạn và khác 0. Điều này xác nhận đường tính toán hoạt động cho batch này, chưa chứng minh mô hình học tốt hay mọi mẫu đều hợp lệ.
- 327,213 tham số. X có shape (8,3,2,400,368), logits (8,400), target (8,200); chỉ core 4 giây tính loss trong input 8 giây.
- Batch gồm 4 event-centered và 4 uniform: 1,290 negative + 310 positive = 1,600 frame core. Positive 19.375%, cao hơn tỷ lệ toàn train do sampling. Không phải phân bố của mọi batch hoặc toàn epoch; uniform cũng có thể chứa positive.
- Masked bằng 0 chỉ nói batch này không có frame masked. Không có bằng chứng mask bị mất; cần kiểm tra các batch khác nếu muốn kiểm chứng trên dữ liệu thật.
- 1,024 cửa sổ/128 batch train mỗi epoch là ngân sách lấy mẫu, không phải quét hết 6.18 giờ train. 1,846 cửa sổ/231 batch val là grid đã dựng; output này chưa chứng minh đã chạy forward trên toàn bộ val.
- 233.77 MiB là peak allocated của PyTorch trong smoke test, không phải toàn bộ VRAM chiếm dụng hay peak training có optimizer. 4.78 giây là một lần forward/backward đầu tiên, không bao gồm lấy batch; không ngoại suy trực tiếp thời gian epoch.
- Optimizer steps = 0. Trọng số chưa cập nhật; loss khởi tạo không phải điểm validation. Theo mã nguồn, gradient được xóa sau kiểm tra.

## Cảnh báo deterministic

PyTorch 2.11 liệt kê AdaptiveAvgPool2d backward trên CUDA trong nhóm không có triển khai deterministic theo chế độ này. Với warn_only=True, phép tính tiếp tục thay vì ném lỗi. Đây không phải lỗi shape/nhãn hay bằng chứng gradient sai; tuy nhiên không bảo đảm kết quả lặp lại giống từng bit dù cố định seed. Chưa đo độ lệch giữa các lần chạy nên không khẳng định độ lệch nhỏ hoặc không ảnh hưởng điểm.

Nguồn: https://docs.pytorch.org/docs/2.11/generated/torch.use_deterministic_algorithms.html

Giữ nguyên cảnh báo và ghi vào hồ sơ, không tắt chế độ kiểm tra chỉ để làm sạch log. Chưa thay code trong lượt này. Nếu cần tái lập chặt trước các ablation, có thể kiểm tra thay pooling bằng phép tương đương cho kích thước range cố định, đối chiếu forward/gradient và chạy lại smoke test trên CUDA; chưa thực hiện hoặc xác nhận phương án đó ở đây.

## Bước tiếp theo đề xuất

Kiểm tra evaluator chính thức và bước đổi xác suất frame thành event, sau đó tiny-overfit train trước khi train dài. Không tăng class weight theo tỷ lệ toàn tập khi sampler đã tăng positive; không tăng batch size chỉ dựa vào peak của một batch smoke. Không thêm cell mới hoặc chạy huấn luyện trong lượt lưu kết quả này.

