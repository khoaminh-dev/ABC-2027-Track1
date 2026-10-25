# Cell 5 — Frame lặp và junction, CHỈ TRAIN

Nguồn: người dùng gửi attachment văn bản đầy đủ và một PNG, ghi nhận 2026-10-21 Asia/Saigon. Lưu nguyên byte, không thay thế bằng output kiểm thử local. Đã có bảng/tổng kết và đường dẫn do Colab báo: `/content/drive/MyDrive/ABC2027/eda_reports/cell05_20261021_141952_689158`. Chưa nhận 7 CSV/settings/ipynb gốc; chỉ biết số hiển thị đã làm tròn và không biết execution_count. Không thực hiện huấn luyện.

## Phạm vi

13 stream train, 1,112,735 thời điểm, 1,745 junctions (cùng các junction được đo riêng theo 3 radar, không phải 5,235 vị trí khác nhau). Không quét CIR val/test. Tất cả phép so sánh junction ở cell này loại vùng quanh mọi nhãn fall +/-2s, kể cả fall ignored. Run lặp vẫn được đếm trên toàn stream, không loại fall.

## 1. Phân biệt hai mẫu số

| Radar | Cặp frame liền nhau giống hệt (%) | Run lặp chỉ có 2 frame (%) | Max giữ nguyên quan sát (s) | Run giữ nguyên >=0.5s |
|---|---:|---:|---:|---:|
| 29171 | 26.325264 | 99.012930 | 1.36 | 114 |
| 29444 | 26.343957 | 99.018659 | 1.48 | 111 |
| 30722 | 26.223621 | 99.012214 | 1.48 | 113 |
| ALL_3 | 23.624859 | 99.152466 | 1.22 | 109 |

26% là tỷ lệ trên CẶP FRAME liền nhau. 99% là tỷ lệ trên RUN lặp (chuỗi ít nhất 2 frame), loại các frame đơn lẻ không lặp. Không có nghĩa 99% thời gian hay toàn dữ liệu bị lặp. Hai frame giống nhau ở lưới 50Hz cách nhau 0.02s; nominal duration của hai frame là đại lượng khác.

ALL_3 nghĩa là cùng một cặp thời điểm cả ba radar đều không thay đổi; không yêu cầu vector của radar A bằng vector radar B. Do ALL_3 đã đạt 23.62% so với khoảng 26.3% từng radar, phần lớn cặp lặp có tính đồng thời giữa radar. Điều này phù hợp với cơ chế thời gian/căn chỉnh dùng chung, nhưng chưa chứng minh nguyên nhân của từng run. Hàm align_tracks() của package dùng nearest-frame mapping lên lưới 50Hz; không suy ra tần số thu gốc hay tỷ lệ mất frame từ số này.

Biểu đồ trái dùng thang log theo PHẦN TRĂM, nên cột nhóm 3-frame ở khoảng 0.5 nghĩa là khoảng 0.5%, không phải 50%. Các nhóm chuỗi dài hiếm vẫn hiện rõ nhờ trục log; chiều cao cột không cộng trực tiếp theo pixel.

## 2. Chuỗi dài hiếm nhưng cần xem trực tiếp

ALL_3 có 109 run với unchanged span >=0.5s, dài nhất 1.22s; từng radar tối đa 1.48s. Không cộng 114+111+113+109 thành số lần lỗi, vì các khoảng có thể trùng nhau giữa các radar. Đây là số lần xuất hiện trong stream ghép, không nhất thiết là số sự cố nguồn độc lập; các đoạn ADL có thể được dùng lại.

Trong các hàng run dài được HIỂN THỊ, cờ overlap fall và overlap join đều False. Đặc biệt train_02:

- Radar 29444 và 30722: run 75 frame, từ 1355.14 đến 1356.64s (end exclusive), unchanged span 1.48s.
- ALL_3: 62 frame, từ 1355.40 đến 1356.64s, unchanged span 1.22s.
- Sau đó xuất hiện thêm run dài khác, không nên gộp chúng thành một run liên tục nếu có frame thay đổi giữa các run.

Điều này không phù hợp với giải thích rằng mọi chuỗi giữ nguyên dài chỉ xuất hiện ở junction; cần xem đoạn nội bộ và lịch sử timestamp/căn chỉnh. Tuy nhiên, bảng chỉ hiển thị top 15 từ danh sách top-3 / stream / radar; không có căn cứ nói toàn bộ 109 run ALL_3 đều nằm ngoài fall hoặc ngoài junction.

Chưa biết run là nearest-frame holding, khoảng nguồn ít cập nhật, đuôi bản ghi giữ nguyên, lượng tử hóa hoặc nguyên nhân khác. Không gọi là mất gói, hỏng radar hay lỗi nhãn. Chưa đo tác động lên event F1; không xóa frame hoặc thay đổi time axis.

## 3. Hình phải: so sánh gộp theo stream

Đây là tỷ số P95(delta RMS gần junction) / P95(delta RMS trong nội bộ), không phải tỷ số ở mọi frame hay trung bình trên từng junction. Radar 29171 có tỷ số >1 trên cả 13 stream, khoảng 2.63–5.26. Hai radar còn lại có tỷ số gộp quanh 1 hoặc thấp hơn ở nhiều stream.

P95 là phần đuôi phân bố, không có nghĩa toàn bộ RMS gần junction lớn gấp 5. Nền thay đổi nội bộ của radar 29171 thường thấp hơn nên tỷ số tương đối cao cũng không đồng nghĩa xung tuyệt đối lớn nhất trong ba radar.

## 4. Đối chứng cục bộ theo từng junction

| Radar | Median tỷ số P95 gần junction / P95 vùng đối chứng lân cận | Junction hợp lệ có tỷ số >1 (%) |
|---|---:|---:|
| 29171 | 4.317396 | 90.030395 |
| 29444 | 1.376304 | 67.537994 |
| 30722 | 1.828400 | 73.556231 |

Có 1,645 tỷ số hợp lệ trong 1,745 junction mỗi radar. 100 tỷ số còn lại không được gán bằng 0 hay 1: cell cho NaN khi số frame vùng quá ít hoặc P95 đối chứng=0. Chưa có CSV gốc để phân rã nguyên nhân của từng tỷ số thiếu.

Không mâu thuẫn với hình phải: P95 của dữ liệu gộp hai vùng khác với median các tỷ số P95 theo từng junction. Chúng có phạm vi đối chứng và trọng số khác nhau. P95 trên cửa sổ junction hẹp cũng có tính biến động khác P95 trên đối chứng dài hơn. Không diễn giải kết quả này là 90% junction bị hỏng hoặc 90% sẽ gây false alarm.

Kết quả cung cấp bằng chứng mô tả nhất quán rằng vùng nối có phân bố biến động khác vùng đối chứng, rõ nhất về tỷ số tương đối ở radar 29171. Chưa chứng minh nhân quả thuần do crossfade vì hoạt động/bối cảnh có thể khác nhau, cửa sổ và bản ghi nguồn có tương quan hoặc tái sử dụng. Không chạy kiểm định độc lập giả tạo trên từng frame.

## 5. Quyết định hiện tại và EDA tiếp theo

- Giữ raw data, cả ba radar và time axis. Không loại radar 29171: Cell 3 đã có fall rõ nhất ở radar này. Không tự gán nhãn lại mọi frame/junction, không xem junction là fall marker.
- Không dùng composition hoặc cờ junction làm đầu vào hay cơ chế che vùng khi suy luận test. Đây là metadata phục vụ audit.
- Bước EDA tiếp theo hợp lý: xem trực tiếp một số đoạn dài giữ nguyên (ví dụ train_02 1355–1358s), một số junction có tỷ số cao và các vùng đối chứng, kèm timeline composition/nhãn để xác minh hình thái trước khi quyết định preprocessing. Sau đó chuyển sang phân bố tín hiệu fall/ADL trên nhiều mẫu train.
- EMA nếu được khảo sát phải truyền trạng thái qua chunk; không chốt tau, normalization, khử junction hay downsample từ các tỷ số này. Các hướng đó cần ablation sau khi hiểu rõ hơn dữ liệu.
- Chưa huấn luyện, chưa đánh giá detector, chưa đo false alarm hay event F1. Chưa tự thêm Cell 6 trong lượt nhận output này.
