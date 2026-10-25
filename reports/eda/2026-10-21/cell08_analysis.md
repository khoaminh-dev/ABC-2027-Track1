# Cell 8 — trực quan mất cân bằng

Nguồn: ba bảng dán trực tiếp trong tin nhắn và hai PNG `codex-clipboard-70d4bd46-901e-4838-878e-f7689b85ff06.png`, `codex-clipboard-528c17c1-9076-4b53-8095-300856140154.png`. PNG được giữ nguyên byte; text chuẩn hóa thành bảng tab và lặp chỉ mục split cho từng hàng, giữ số đã hiển thị. Không lấy hình preview local ở lượt trước thay thế. Chưa nhận CSV/settings/ipynb gốc của lượt chạy Cell 8; execution count và giờ thực thi chưa biết. Không xác nhận trực tiếp vị trí lưu trên Drive vì người dùng đã yêu cầu bỏ thông báo này trong code. Output chỉ được thêm vào Cell 8; các cell trước có output/metadata Colab hiện hữu được giữ nguyên.

## 1. Mất cân bằng thời gian là chính

Train có 6.1819 giờ nhưng chỉ 656.04 s thuộc mọi nhãn fall (~10.93 phút), gồm 360.16 s evaluable (~6.00 phút) và 295.88 s ignored-only. Val có 2.0488 giờ, 247.44 s thuộc mọi nhãn fall (~4.12 phút), gồm 134.64 s evaluable (~2.24 phút) và 112.80 s ignored-only.

Tỷ lệ thời gian:

| Split | Ngoài mọi nhãn fall | Fall evaluable | Fall ignored-only |
|---|---:|---:|---:|
| Train | 97.0521% | 1.6184% | 1.3295% |
| Val | 96.6452% | 1.8254% | 1.5293% |

Tỷ số ngoài nhãn / mọi nhãn fall là 32.9228:1 ở train và 28.8084:1 ở val. Nếu chỉ so ngoài nhãn với evaluable fall, tỷ số từ số đã làm tròn là khoảng 59.97:1 và 52.94:1. Đây là tỷ số thời lượng của các nhóm nhãn, không phải tỷ lệ negative/positive trong batch hay tỷ lệ exposure chính thức của evaluator. Không lấy trực tiếp làm class weight: số mẫu huấn luyện còn phụ thuộc cửa sổ, stride, cách gán nhãn và mask.

Phần ngoài nhãn fall không được xác minh là ADL sạch hoàn toàn. Ignored-only là hợp mọi nhãn fall trừ hợp evaluable; nếu overlap, evaluable được ưu tiên. Các khoảng này chưa bao gồm vùng đệm ±2 s của evaluator. Không cộng ignored vào negative.

## 2. Mất cân bằng theo vị trí nằm ở nhãn evaluable

Tổng fall mỗi vị trí gần cân bằng: train 120/119/120 và val 40/40/39. Sau tách ignored, evaluable train là 89/81/16, val là 33/34/0. Do đó đây không phải thiếu toàn bộ lần ghi ở Dataset 3; phần lớn hoặc toàn bộ nhãn của nhóm này bị loại theo cờ đánh giá. Dataset 3 chỉ chiếm 16/186 (~8.6%) evaluable train; không có evaluable val để đo khả năng phát hiện trên vị trí này theo nhãn được chấm.

Không kết luận vị trí 3 không cần thiết ở test, không gán các fall vị trí 3 thành background, và không chọn một radar cố định chỉ dựa trên tỷ lệ val. Kết quả Cell 7 vẫn cho thấy radar 29171 có phản ứng mạnh nhất theo median ở Dataset 3 evaluable.

## 3. Loại té không mất cân bằng nặng

Tổng bốn loại té train là 90/90/89/90, val là 30/30/30/29. Evaluable train là 42/52/51/41; max/min khoảng 1.27. Evaluable val là 14/19/20/14. Đây là lệch nhẹ hơn nhiều so với thời gian fall/background và vị trí evaluable. Chute01–04 là subtype của event fall; không coi bốn subtype là bốn nhóm negative/positive độc lập khi bài toán đầu ra chỉ phát hiện khoảng fall.

## 4. Timeline

Mỗi hàng là một stream riêng, bắt đầu từ mốc 0 của chính stream đó. Đỏ là evaluable, vàng là ignored, xám là ngoài mọi nhãn fall. Các dải fall giữ chiều rộng thời gian thật: ở thang gần 30 phút, event 1–vài giây trông như vạch nhỏ; không phải frame bị mất. Các vạch xuất hiện rải dọc stream, nhưng hình không chứng minh phân bố đều/ngẫu nhiên hay mức độc lập giữa event.

`train_12` và `val_04` ngắn hơn các stream khác. Việc thanh nền kết thúc sớm phản ánh thời lượng stream trong metadata, không tự chứng minh thiếu dữ liệu. Phần trắng sau thanh là ngoài thời lượng stream, không phải background. Khi đo false alarm theo giờ phải dùng thời lượng tương ứng, không xem mọi stream có độ dài bằng nhau.

Stream được ghép từ các đoạn nguồn như đã audit; timeline này không phải lịch ghi tự nhiên của một người và không kiểm tra độc lập train/val.

## 5. Hệ quả cho bước baseline, chưa triển khai

- Frame accuracy có thể cao nếu luôn đoán không fall, trong khi không bắt được event; không dùng accuracy làm mục tiêu chính thay event matching/F1 theo evaluator.
- Sampling ngẫu nhiên đều theo thời gian sẽ đưa vào nhiều cửa sổ nền. Cần kiểm tra phân bố nhãn thực của các cửa sổ sau khi chốt cách cắt trước khi chọn sampling/loss.
- Các phương án cần thử nghiệm gồm cân bằng batch có kiểm soát hoặc weighted loss, giữ các negative khó như chuyển động ADL và junction. Không đặt tỷ lệ 1:1 hay weight 60 chỉ từ occupancy; có nguy cơ tăng báo động giả và cần hiệu chỉnh trên full-stream val.
- Validation/inference phải giữ stream liên tục và phân bố thời gian thật; không cân bằng lại val để báo điểm. Vùng ignored phải xử lý đúng evaluator, không dùng metadata composition để che junction ở test.

EDA tổng quát đã đủ. Chưa viết Cell 9, chưa huấn luyện; bước còn ưu tiên trước baseline là audit nguồn/interval giữa split, sau đó error analysis theo các lỗi detector thực tế.
