# Kiểm tra cục bộ cell học thuộc tập train nhỏ

Ngày: 21/10/2026. Chạy `python scripts/verify_training05.py` và chạy lại `python scripts/verify_training04.py`: đạt. Môi trường kiểm tra local là PyTorch 2.13 CPU, khác PyTorch 2.11 CUDA của người dùng. Chưa chạy trên cache CIR thật hoặc T4.

## Nội dung cell 5

- Chọn có seed bốn cửa sổ có fall evaluable từ bốn stream train khác nhau, event được chứa trọn trong core và core có cả positive/negative. Chọn thêm bốn cửa sổ nền với toàn bộ input nằm ngoài positive/masked theo nhãn cache.
- Không dùng val/test; các input đã chọn không chồng nhau trong cùng stream. Đây là lựa chọn phục vụ chẩn đoán, không đại diện toàn bộ tập dữ liệu. Các cú ngã quá dài để vừa core không được chọn trong bài kiểm tra này; không loại chúng khỏi training chính.
- Input vẫn 8 giây, loss trên core 4 giây, mask giữ nguyên. Khởi tạo bản sao bằng deepcopy từ model hiện tại; không đổi kiến trúc, preprocessing, class weight hoặc normalization.
- Adam, learning rate 0.001, weight decay 0, clip gradient norm 5; tối đa 200 cập nhật trên cùng batch tám cửa sổ. Đo mỗi 20 step. Dừng sớm sau hai lần đo liên tiếp đủ loss <=0.04, frame F1 >=0.98 và negative-frame FPR <=0.01; mỗi lần đủ điều kiện phải ở step >=40, nên dừng sớm nhất step 60.
- Cố ý dùng eval mode để tắt dropout nhưng vẫn bật autograd/optimizer. Mục tiêu là xem mô hình có học thuộc dữ liệu nhỏ hay không; không phải cấu hình regularization cho training chính.
- Dự đoán trước/sau được đo trên chính dữ liệu đã học. Không gọi frame F1 này là event F1 hay điểm validation. Khi hết 200 step mà chưa đạt mục tiêu, trả status để xem đường học; không tự suy ra code sai hoặc kiến trúc kém.
- Không load bản sao trở lại model gốc. Kiểm tra hash model gốc không đổi; khôi phục RNG Python/NumPy/Torch CPU/CUDA trong finally. Lưu checkpoint tên diagnostic_only_model.pt, không dùng nó làm khởi điểm training chính.
- Lưu bảng lựa chọn, lịch sử tối ưu/đánh giá, xác suất và nhãn trước/sau, summary, checkpoint chẩn đoán, hai PNG vào thư mục riêng trên Drive. Không thêm lời nhắc dừng/gửi output trong code.
- Cảnh báo nondeterministic backward của adaptive pooling vẫn có thể xuất hiện; không tắt kiểm tra hoặc cam kết tái lập bitwise.

## Bằng chứng local

1. Notebook có năm code cell; nguồn cell mới khớp file riêng, không comment code, output bốn cell trước còn nguyên.
2. Selection lặp cùng seed cho cùng mẫu, chỉ train; đường dẫn val giả không tồn tại không bị đọc. Kiểm tra số lớp, mask và không chồng input.
3. Chạy toàn bộ logic/biểu đồ bằng toy model với tín hiệu tổng hợp: loss giảm, frame F1 vượt ngưỡng, early stopping hoạt động. Tham số chẩn đoán trong test được điều chỉnh để kiểm thử nhanh; không dùng số này làm dự báo kết quả trên radar.
4. Đúng kiến trúc FallTemporalNet 327,213 tham số thực hiện ba cập nhật Adam trên CPU với batch tổng hợp đúng shape; loss cuối hữu hạn. Kiểm tra này không chứng minh hội tụ trong 200 step trên CIR thật.
5. Trọng số, mode, gradient của model gốc và RNG được giữ nguyên; nhánh lỗi NaN cũng khôi phục trạng thái.
6. Đọc lại checkpoint bằng weights_only=True và mảng probability/labels; kiểm tra PNG sinh thành công. Hai biểu đồ kiểm tra bố cục được xem trực quan trong tmp/training05_verification, không phải output thực nghiệm người dùng.

## Cần nhận từ Colab

Bảng cửa sổ, log learning, bảng trước/sau và hai hình. Dùng chúng để quyết định chuyển sang baseline training toàn tập hay kiểm tra thêm loss/signal. Không dùng tiny diagnostic để tối ưu threshold validation hoặc kết luận hiệu năng challenge.
