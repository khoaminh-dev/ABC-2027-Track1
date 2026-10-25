# Cell 6 — kiểm chứng trực quan các hiện tượng đã thống kê

Nguồn: ba bảng dán trực tiếp và ba PNG người dùng gửi từ Colab, ghi nhận ngày 2026-10-21. Không phải output chạy local. Đây là các ví dụ được chọn có chủ đích: run ALL_3 dài nhất và hai junction gần phân vị 90% của tỷ số trên từng radar; không đại diện phân bố toàn tập. Chưa nhận CSV, settings hay notebook gốc từ Drive. Bản text chuẩn hóa khoảng trắng/bảng thành tab, giữ số đã làm tròn và chuỗi selection bị cắt; không khôi phục phần không được gửi.

## 1. Run giữ nguyên: train_02, 1355.40–1356.64 s

Cả ba radar có `focus_constant=True`: mọi giá trị CIR trong từng radar không thay đổi giữa các frame của run. Điều này không có nghĩa CIR của ba radar bằng nhau. Ở 50 Hz, khoảng nửa mở dài 1.24 s chứa 62 frame, từ 1355.40 đến 1356.62 s; độ dài từ mẫu đầu đến mẫu cuối là 1.22 s. Hai cách ghi thời lượng này không mâu thuẫn.

Trên hình, raw CIR vẫn có các dải ngang nền; sai phân trong vùng tím bằng zero, đường RMS sát zero. Các vùng phẳng lân cận có thể thuộc những run khác, có cập nhật nhỏ ngăn cách; không gộp tất cả thành một run. Thanh lặp biểu diễn các cặp kết thúc tại thời điểm t: frame đầu run có thể khác frame trước.

Run nằm hoàn toàn bên trong ADL `Faire_the` (pha trà), không nằm ở điểm nối segment và không có nhãn fall trong cửa sổ. Tỷ lệ cặp lặp 50.693% áp dụng cho cửa sổ 362 frame được chọn, không phải tỷ lệ toàn bộ dataset.

Kết luận chắc chắn: biểu diễn CIR được phát hành có các frame giữ nguyên liên tiếp, đồng thời ở cả ba radar. Chưa đủ bằng chứng xác định nguyên nhân là mất gói, lỗi thiết bị, resampling hay cách đồng bộ; cũng không thể kết luận người đứng yên chỉ từ điều này. Không xóa frame hay đổi trục thời gian.

## 2. Junction: train_06, 1162.62–1162.82 s

Metadata ghi overlap 0.20 s giữa `Lire_livre` (đọc sách) và `Laver_dents` (đánh răng). Hình sai phân có vệt dọc rõ tại overlap, RMS xuất hiện đoạn nâng gần phẳng, nổi bật ở radar 29171 và 30722. Hình thái này phù hợp với chuyển tiếp trộn giữa hai đoạn tín hiệu có nền khác nhau; đây là diễn giải phù hợp với bằng chứng, không phải chứng minh mọi năng lượng trong vùng đều do thao tác ghép.

Đối chiếu read-only với `data/scripts/build_streams.py`, dòng 114–116: generator tạo trọng số tuyến tính từ 0 đến 1 rồi ghi `head * (1 - weight) + block * weight` vào overlap. Vì vậy cơ chế crossfade tuyến tính được xác nhận trong code đi kèm; nếu hai đoạn có profile tương đối ổn định nhưng khác nhau, phép trộn này có thể tạo sai phân gần hằng trong vùng nối. Điều này giải thích hợp lý plateau quan sát được, không định lượng riêng đóng góp của crossfade và chuyển động ADL trong từng frame.

Tỷ số P95 của RMS sai phân vùng gần nối / vùng đối chứng:

| Radar | Tỷ số |
|---|---:|
| 29171 | 6.6461 |
| 29444 | 1.6416 |
| 30722 | 3.4969 |

Có 30 frame vùng gần nối và 100 frame đối chứng (hai phía cộng lại, khoảng 2 s). Không có nhãn fall trong cửa sổ. Vì vậy năng lượng chuyển động cao không tự động đồng nghĩa với té ngã. Chưa có detector được đánh giá, nên chưa thể gọi đây là false positive thực đo.

## 3. Junction: train_11, 462.98–463.18 s

Ba ADL trong cửa sổ: `Laver_mains` (rửa tay) → `Faire_menage` (dọn dẹp) → `Faire_pates` (làm mì). Đoạn giữa chỉ dài khoảng 1.36 s theo timeline stream. Điểm nối trước 461.82–462.02 s cũng hiện trên hình, ở khoảng −1.16 s so với anchor.

Sai phân radar 29444/30722 mạnh trên một vùng rộng trước điểm nối đang xét, không chỉ một vệt hẹp 0.20 s. Do đó không quy toàn bộ biến thiên này cho overlap. Hoạt động ADL, nền thay đổi và điểm nối trước đều có thể ảnh hưởng phép so sánh.

Tỷ số lần lượt là 1.1440 (29171), 7.8448 (29444), 4.9931 (30722). Radar 30722 là tiêu chí dùng để chọn ví dụ, không phải radar có tỷ số lớn nhất trong ví dụ.

Chỉ còn 50 frame đối chứng ở phía sau; phía trước bị loại theo vùng bảo vệ quanh điểm nối trước. Mẫu đối chứng này không tương đương trường hợp train_06 có hai phía, nên không dùng tỷ số để xếp hạng độ mạnh vật lý của hai junction. Số frame gần nối 29 thay vì 30 phù hợp với cách cắt khoảng theo lưới thời gian và số thực trong code; bản thân nó không chứng minh thiếu mẫu. Cell 4 đã kiểm tra timestamp đều.

## 4. Ý nghĩa đối với hướng làm

- Giữ nguyên timeline 50 Hz, không tự sửa frame lặp hoặc bỏ radar sau ba ví dụ này.
- Không dùng composition/path/dataset để nhận diện rồi che điểm nối khi suy luận test; metadata hiện chỉ phục vụ audit.
- Chưa có căn cứ dùng một ngưỡng RMS duy nhất làm detector. Cần phân biệt cấu trúc chuyển động theo thời gian và phối hợp nhiều radar.
- Không kết luận mô hình nào tốt hơn, không báo cáo hiệu quả detection hoặc tỷ lệ lỗi toàn tập từ ví dụ chủ đích.

Bước EDA nên làm tiếp (chưa viết/chạy Cell 7): thống kê tín hiệu fall so với ADL trên train ở quy mô toàn tập, tách fall evaluable/ignored, phân tầng theo radar và nhóm nhãn, và phân tích mức ảnh hưởng của khoảng cách tới junction. Cần nêu rõ đơn vị quan sát, độ dài cửa sổ, tránh coi nhiều cửa sổ của cùng đoạn nguồn là các quan sát độc lập. Không tự gán fall ignored thành negative. Nếu thử EMA, phải xử lý liên tục theo stream/đúng trạng thái trước khi cắt cửa sổ, không reset tại từng sự kiện. Chưa huấn luyện.

## 5. Lưu trữ

Ba PNG được giữ nguyên byte và nhúng theo thứ tự case 01, 02, 03 trong output Cell 6. Thứ tự attachment nhận được là 03, 01, 02; tên case trên ảnh dùng để xác định thứ tự. Notebook chỉ nhận code và output; phân tích dài ở tệp này. `execution_count` không biết nên giữ null, provenance đánh dấu người dùng cung cấp output từ Colab. Đường dẫn Drive trong output là đường dẫn được báo cáo, chưa truy cập/đồng bộ trực tiếp.
