# Cell 3 — Nhận xét từ bảng người dùng gửi

Nguồn: bản dán output Colab, ghi nhận 2026-10-21 Asia/Saigon. Không biết giờ chạy chính xác. Chỉ nhận 5 hàng chọn mẫu và 15 hàng thống kê, số đã làm tròn; hai chữ `svg` không chứa hình để phân tích. Chưa nhận thông báo lưu file cuối cell, vì vậy chưa xác nhận phần vẽ/lưu hoàn tất trên Colab. Không đưa kết quả test local vào thay thế hình của người dùng.

## Quan sát có căn cứ

- Ba ví dụ fall evaluable có radar mạnh nhất theo fall_rms_mean lần lượt là 29444, 30722, 29171. Tỷ lệ lớn nhất/nhỏ nhất trong mỗi ví dụ xấp xỉ 37.8, 22.3, 11.8. Không có radar mạnh nhất cố định trong ba mẫu. Đây là khác biệt biên độ residual, không phải SNR hay phép đo độ tin cậy trực tiếp.
- ADL Marcher có window_rms_peak ở radar 29444 bằng 1.335e-3, lớn hơn fall_rms_peak lớn nhất của ví dụ Dataset 3 evaluable (2.818e-4) khoảng 4.74 lần. window_rms_mean của ADL tại radar này là 3.959e-4, cũng cao hơn fall_rms_mean lớn nhất của ví dụ Dataset 3 (1.595e-4), nhưng các cửa sổ có thời lượng khác nhau. Số liệu cảnh báo không thể giả định chuyển động mạnh là fall; chưa chứng minh bất kỳ phương pháp ngưỡng nào thất bại trên toàn tập, hay CNN chắc chắn tốt hơn.
- Trong ví dụ low-quality ở radar 30722, raw_abs_p99=1.749e-2, window_rms_peak=2.282e-3, nhưng fall_rms_peak=1.115e-4. Đỉnh lớn nhất trong cửa sổ nằm ngoài khoảng fall được gán nhãn, chênh khoảng 20.5 lần. Chưa biết vị trí trước/sau hay nguyên nhân khi chưa có hình. Có thể liên quan hoạt động khác, thay đổi nền, nối segment hoặc EMA; chưa thể kết luận lỗi nhãn hay nhiễu cảm biến.
- raw_abs_p99 tính trên CIR gốc, còn các cột RMS tính trên residual sau EMA: chúng khác đại lượng, không dùng tỷ số giữa chúng làm SNR. `low quality` là metadata chính thức, không tự định nghĩa lại bằng RMS thấp.
- NaN ở fall_rms của ADL là chủ đích vì không có khoảng fall, không phải dữ liệu CIR bị thiếu.
- Nếu các bảng này đúng từ source Cell 3 hiện tại thì các kiểm tra finite CIR và timestamp đã đi qua ở những đoạn mẫu được đọc. Điều này không xác nhận chất lượng toàn bộ 18 stream. Output được gửi chưa có dòng hoàn tất nên không khẳng định phần lưu/vẽ đã chạy hết.

## Hệ quả cho hướng làm — giả thuyết cần kiểm chứng

1. Giữ cả ba radar, thử fusion thích nghi/chú ý hoặc pooling thay vì chọn cứng một radar hay trung bình raw trước khi trích đặc trưng. Chưa chốt kiến trúc từ 5 ví dụ.
2. Nên giữ cấu trúc range-time và diễn biến trước/trong/sau sự kiện; RMS chỉ là baseline/đặc trưng phụ. Hiệu quả phải kiểm chứng bằng ablation và metric event chính thức.
3. Không xem ignored fall là background sạch. Chính sách dùng/loại mẫu trong loss cần thiết kế riêng theo evaluator.
4. Ưu tiên kiểm tra nối segment và đuôi EMA để tránh học artifact thay cho fall. EMA ở cell này khởi tạo theo từng đoạn với warm-up tối đa 3 giây; không phải lọc liên tục toàn stream.

## Việc cần trước cell kế tiếp

Nhận 5 PNG Cell 3 đã lưu trên Drive (hoặc screenshot đủ rõ), cùng thông báo cuối cell nếu có. Sau khi đọc hình, bước EDA hợp lý là kiểm tra tín hiệu/timestamp toàn bộ stream theo chunk, rồi thống kê fall/ADL/junction trên nhiều mẫu train. Không đánh giá khả năng khái quát hay lựa chọn ngưỡng từ chỉ 5 ví dụ này. Chưa viết Cell 4 trong lượt này.

## Bổ sung sau khi nhận đủ 5 hình

Người dùng đã gửi 5 attachment PNG tương ứng đúng tiêu đề/sample_id của các ví dụ. Giữ nguyên phần phân tích bảng ở trên như lịch sử trước khi nhận ảnh. Ảnh được lưu nguyên byte và nhúng vào output Cell 3, không tái tạo từ dữ liệu local; chưa biết các attachment có phải file savefig gốc hay ảnh clipboard. Đã thấy đủ 5 hình nhưng chưa nhận dòng báo hoàn tất hay settings/CSV nguyên bản từ Colab.

### Đọc từng hình

1. Dataset 1 / train_01_0055: radar 29444 có biến động nổi bật trong vùng nhãn 0–1.56s, bắt đầu tăng gần 0s và đạt đỉnh đầu sự kiện. Sau nhãn vẫn có đuôi residual suy giảm. Hai radar còn lại yếu hơn rõ trên thang màu chung. Sự trùng thời gian này chỉ là một ví dụ dương rõ, không phải bằng chứng chất lượng toàn Dataset 1.
2. Dataset 2 / train_00_0021: radar 30722 mạnh nhất, biến động trong vùng 0–2s nhưng còn kéo dài sau mốc kết thúc. Tại khoảng -2.8s có đường chấm xám (ranh giới segment theo composition), đồng thời cả ba RMS cùng tăng rồi giảm gần dạng hàm mũ. Hình cho thấy sự đồng thời giữa ranh giới và xung đa radar; chưa đủ để quy toàn bộ xung cho crossfade hay loại trừ chuyển động thực. Không kéo dài nhãn fall chỉ vì residual vẫn còn sau 2s.
3. Dataset 3 / train_01_0124: biến động trong vùng 0–1.66s hiện chủ yếu ở radar 29171, rất yếu so với hai ví dụ đầu nhưng vẫn thấy cấu trúc theo thời gian/bin ở residual. Dùng thang màu chung làm ví dụ yếu này kém nổi bật, không có nghĩa tín hiệu bằng 0. Chỉ một ví dụ, không suy ra toàn Dataset 3 yếu hay không dùng được.
4. Dataset 3 low-quality / train_05_0105: đỉnh rất lớn ở radar 30722 nằm ở đầu phần trước fall, khoảng -3s, rồi giảm trơn gần dạng hàm mũ về sát mức nền trước 0s. Trong vùng 0–1.32s có thay đổi nhỏ, chủ yếu radar 29171. Sửa điểm chưa rõ ở phân tích bảng: đỉnh lớn nằm TRƯỚC fall, không phải sau. Dáng suy giảm phù hợp với transient nền/đuôi EMA, nhưng không thấy nguồn gây transient trong cửa sổ; cần xem lịch sử trước đó và EMA liên tục mới xác nhận. Không gọi đỉnh trước fall là chuyển động té hay lỗi nhãn.
5. ADL Marcher / train_03_0091: radar 29444 có biến động kéo dài nhiều giây và cấu trúc cong/dịch theo bin, RMS tăng mạnh quanh -1 đến 0s rồi giảm. Cửa sổ này không chứa nhãn fall theo lựa chọn của cell. Một detector dựa trên một đỉnh năng lượng đơn lẻ có thể nhầm mẫu này với fall; chưa chạy detector hay đo false positive nên đây là nguy cơ, không phải FP đã được xác nhận. Không suy ra chu kỳ bước chân, tốc độ, khoảng cách vật lý hay Doppler từ hình này.

### Kết luận và thí nghiệm nên làm

- Raw CIR có nhiều dải gần như không đổi theo thời gian. Trừ nền giúp lộ thay đổi nhỏ; không nên chỉ đưa raw vào rồi kỳ vọng mô hình tự bỏ mọi khác biệt nền. Tuy nhiên raw có thể chứa thông tin hữu ích, nên raw/residual và chuẩn hóa là các nhánh ablation, chưa loại raw.
- Bằng chứng định tính ủng hộ giữ cả ba radar và cấu trúc bin-time. Chưa có căn cứ chọn cứng radar, chọn CNN/attention là thắng chắc hoặc chuẩn hóa từng cửa sổ độc lập. Chuẩn hóa cục bộ quá mạnh có thể khuếch đại nền yếu; tham số chuẩn hóa học từ train, không từ nhãn/test.
- Đuôi EMA là đáp ứng của bộ lọc, không đồng nhất với thời lượng chuyển động hay thời điểm kết thúc fall. Dự đoán biên cần kiểm tra riêng; không đặt biên bằng một ngưỡng RMS cố định từ năm hình.
- Cặp dải tín hiệu quanh bin thấp và khoảng 200 lặp lại trong nhiều radar/hình. Chưa xác định ý nghĩa biểu diễn: không coi là hai người, hai mục tiêu độc lập hay khẳng định đó là I/Q. Muốn diễn giải vật lý phải xem định nghĩa dữ liệu.
- Bước kế tiếp: kiểm tra toàn bộ 18 stream theo chunk (timestamp, finite, biên độ/outlier theo radar) trước khi rút kết luận thống kê; sau đó lọc EMA liên tục qua chunk và so sánh vùng nối segment với vùng nội bộ trên nhiều mẫu train. Không reset EMA từng chunk. Metadata composition chỉ phục vụ audit, không làm feature suy luận hay tín hiệu che vùng nối dựa trên metadata test.
- Chưa huấn luyện, chưa có kết quả phân loại/event F1 và chưa chứng minh mô hình hay preprocessing tối ưu. Chưa viết Cell 4 trong lượt nhận ảnh này.
