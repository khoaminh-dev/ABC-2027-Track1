# Kiểm tra cục bộ bộ chuẩn bị dữ liệu

Chạy `python scripts/verify_training02.py`: đạt các kiểm tra sau.

- Notebook hợp lệ về JSON/cú pháp Python, nguồn khớp file cell riêng, kết quả setup đã được nhập vào notebook với nguồn gốc user-pasted, không thêm comment code.
- EMA và sai phân cho kết quả nhất quán khi xử lý toàn chuỗi hoặc nhiều chunk, kể cả chunk một frame và đoạn frame lặp.
- Nhãn nửa mở [start, end), clipping tại hai đầu stream, ignored ±2 giây, ưu tiên positive khi chồng vùng, trường hợp không có event.
- Toàn bộ cell chuẩn bị chạy được trên ba stream tổng hợp, mô phỏng HDF5 bằng mảng NumPy, ghi/đọc cache và các file cấu hình trong thư mục tạm.
- RMS chỉ dùng train, được đối chiếu với tính trực tiếp trên toàn chuỗi; val cố ý có biên độ lớn vẫn không làm thay đổi hệ số này.

Kiểm tra ranh giới thời gian dùng mốc thập phân được làm tròn để tránh nhầm số thực 9.8 - 2 thành mốc lớn hơn 7.8 một epsilon. Code ánh xạ nhãn sang frame dùng ceil(time * 50 - 1e-7), dung sai chỉ 2 nano giây.

Chưa chạy I/O HDF5 thật của cell chuẩn bị trên Colab, chưa kiểm tra forward/backward GPU, chưa huấn luyện, chưa đo F1. Những kiểm tra local này không thay thế output Colab tiếp theo.
