# Cell 4 — Audit toàn bộ stream, kết quả người dùng chạy Colab

Nguồn: attachment văn bản và một PNG người dùng cung cấp, ghi nhận ngày 2026-10-21 Asia/Saigon. Văn bản và ảnh được sao chép nguyên byte, không tái tạo từ lượt kiểm thử local. Bản dán chứa bảng 18 stream, 54 stream-radar và dòng hoàn tất. Chưa có CSV/settings/ipynb gốc từ Colab: giá trị trong bảng là số hiển thị đã làm tròn, execution_count không biết. Output báo lưu tại `/content/drive/MyDrive/ABC2027/eda_reports/cell04_20261021_140005_132726`; đây là đường dẫn do người dùng gửi, không phải vị trí trợ lý truy cập trực tiếp.

## 1. Kiểm tra kỹ thuật đã qua

- 18/18 stream, 1,481,525 thời điểm, đều scanned_frames=frames, schema_ok=True, status=OK. Có đủ 54 hàng stream-radar.
- Không có CIR NaN/Inf, không có timestamp NaN/Inf, không có bước thời gian sai/nonincreasing hay timestamp lệch lưới vượt ngưỡng 1e-6s.
- Sai lệch lưới lớn nhất hiển thị 2.273737e-13s phù hợp với sai số biểu diễn số thực, không phải một độ lệch thời gian đáng kể trong dữ liệu đã căn chỉnh.
- Không có frame mà cả 368 giá trị bằng 0 ở bất kỳ radar nào.
- Đây là kiểm tra dữ liệu đã phát hành. Lưới timestamp đều KHÔNG chứng minh quá trình thu gốc không mất/gắn lặp frame. Không kết luận cảm biến hoàn hảo, nhãn đúng hay dữ liệu không có artifact.

## 2. Frame lặp: phát hiện cần ưu tiên

`repeat_pair_pct` là phần trăm cặp frame kế tiếp giống hệt trên cả 368 giá trị, tính RIÊNG từng radar, trong các cặp hữu hạn. Không phải tỷ lệ lặp của toàn bộ ba radar đồng thời hay tỷ lệ bản ghi bị trùng giữa train/val.

- Min–max trong 54 hàng: 24.245–27.987%. Viết khoa học `2.5875e+01` nghĩa là 25.875%, không phải 2.59%.
- Trong `data/src/abc2027/align.py`, `align_tracks()` lấy frame nguồn gần nhất cho từng điểm trên lưới 50 Hz. Một frame nguồn có thể được dùng nhiều lần; cơ chế này phù hợp với việc thấy nhiều cặp giống hệt nhau.
- Chưa truy ngược nguồn để chứng minh toàn bộ frame lặp đều do resampling, cũng chưa biết các chuỗi lặp dài bao lâu. Đuôi bản ghi bị giữ giá trị, trạng thái tĩnh/độ phân giải số hoặc vấn đề thu vẫn cần loại trừ.
- Không suy ra tần số lấy mẫu gốc từ 26% lặp; không xóa frame hay thay đổi nhãn/thời gian để loại lặp. Cần phân bố độ dài chuỗi lặp, tỷ lệ lặp đồng thời ba radar và vị trí chuỗi dài so với ranh giới segment.

## 3. Hình trái — mức RMS gốc

Các đường chủ yếu biểu diễn nền CIR và thang biên độ, không phải SNR hay độ nhạy phát hiện té. Trong train, radar 29444 thường cao nhất, radar 29171 thấp hơn; điều đó không phủ nhận ví dụ Cell 3 mà radar 29171 quan sát fall rõ nhất.

Tóm tắt dưới đây là MEDIAN CỦA CÁC MEDIAN THEO STREAM, mỗi stream một trọng số; không phải percentile tính trên toàn bộ frame gộp:

| Radar | train: median(raw_rms_p50 theo stream) | val: tương tự | Chênh tương đối val/train |
|---|---:|---:|---:|
| 29171 | 6.9983e-4 | 7.3315e-4 | khoảng +4.8% |
| 29444 | 9.6197e-4 | 9.6780e-4 | khoảng +0.6% |
| 30722 | 9.0513e-4 | 9.7966e-4 | khoảng +8.2% |

Có khác biệt mô tả giữa các stream/split, rõ hơn ở radar 30722. Chưa chứng minh domain shift có ý nghĩa thống kê hay nguyên nhân; các stream ghép có thể dùng lại đoạn nguồn nên không mặc định là mẫu độc lập. Không chuẩn hóa bằng thống kê gộp train+val hay chọn preprocessing chỉ để làm đồ thị hai split giống nhau.

## 4. Hình phải — P99 RMS sai phân frame

- Sai phân đo mức thay đổi giữa hai frame liên tiếp. Nó không phải residual EMA của Cell 3 và bao gồm cả chuyển động, chỗ nối segment, nhiễu hoặc thay đổi nền.
- Radar 30722 thường có chỉ số này cao nhất, 29171 thường thấp nhất. `val_04` là ngoại lệ đáng xem: radar 29171 có delta_rms_p99=4.0770e-4, khoảng 3.53 lần median chỉ số này của 13 stream train (1.1543e-4).
- `val_04` chỉ dài 15,570/50=311.4s (5.19 phút), ngắn hơn các stream khác; thành phần hoạt động và độ dài khác có thể ảnh hưởng thống kê. Chưa xác định lỗi hay nguyên nhân, không loại stream.
- Radar 30722 ở train_11 có raw_abs_max lớn nhất bảng: 4.8161e-2. Đây là đỉnh đơn trị toàn file, không phải bằng chứng clipping/nhiễu hay mức năng lượng kéo dài. Không đặt ngưỡng cắt bỏ tùy ý; percentile |CIR| theo mẫu 1 Hz có thể bỏ sót xung ngắn.
- Trục y của hai panel đều log và tự chọn miền khác nhau. Không so sánh khoảng cách/độ dốc bằng pixel giữa hai panel hay diễn giải đường nối các stream như diễn biến theo thời gian.

## 5. Kết luận EDA và bước tiếp theo

Chưa thấy lỗi cấu trúc, timestamp hoặc giá trị không hữu hạn trong package đã căn chỉnh. Chưa cần sửa/xóa dữ liệu. Chưa huấn luyện hoặc đo event F1.

Cell tiếp theo hợp lý: audit sự lặp frame và vị trí nối segment, trước tiên trên train: độ dài chuỗi lặp, lặp đồng thời ba radar, mức thay đổi tại junction so với nội bộ segment và quan hệ với nhãn fall. Nếu dùng EMA, phải truyền trạng thái liên tục qua chunk, không reset mỗi chunk. Composition chỉ dùng để phân tích, không làm đầu vào dự đoán test. Sau đó mới thống kê tín hiệu fall/ADL trên nhiều mẫu, không chỉ năm ví dụ Cell 3. Chưa tự thêm Cell 5 trong lượt nhận output này.
