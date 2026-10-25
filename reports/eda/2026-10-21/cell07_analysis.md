# Cell 7 — phân bố fall và ADL trên train

Nguồn: attachment văn bản `a5f3f34a-af5d-4dfc-8722-c1b593fc1233/Pasted text.txt` và PNG `codex-clipboard-76cbbbc2-6787-4d51-9bb2-9211192898cd.png`, người dùng gửi từ Colab. Sau đó nhận bổ sung PNG thứ hai `codex-clipboard-fd30f429-0bde-4d18-8e1c-57e5e1e83512.png` (fall theo Dataset 1/2/3). Bản text và cả hai ảnh được lưu nguyên byte, không lấy output chạy thử local thay thế. Chưa nhận CSV, settings hoặc ipynb gốc. Không xác nhận trực tiếp việc ghi báo cáo trên Drive; code không còn in thông báo lưu theo yêu cầu. Không biết execution count/thời gian thực thi nên giữ null. Notebook chỉ chứa code/output, không thêm phân tích dài.

## 1. Phạm vi và đơn vị quan sát

Đã đọc 13 stream train. Có 186 cửa sổ fall evaluable, 173 fall ignored, 5,224 ADL interior, 1,416 ADL junction và 947 ADL buffer. Mỗi cửa sổ có đúng 100 frame/2 giây; RMS sai phân tính từ 99 cặp hoàn toàn nằm trong cửa sổ. Đây là thống kê cửa sổ được chọn bằng nhãn và metadata, không phải chạy detector trên stream, không phải đo recall/precision/F1/FA/h.

Fall lấy một cửa sổ giữa mỗi event; ADL lấy lưới không chồng, chỉ vùng ADL được metadata bao phủ, không dính segment fall/other và ngoài mọi nhãn fall ±2 giây. Vì thế ADL interior không đại diện tất cả negative gặp khi suy luận: phần trước/sau fall trong các đoạn nguồn fall đã bị loại. `adl_buffer` là khoảng trung gian giữa tiêu chí gần junction và interior, không phải noise buffer của bộ lọc. Nhóm vị trí và đường dẫn chỉ phục vụ audit.

## 2. Cách đọc hình được gửi

Hàng trên: x là P95 RMS sai phân trong từng cửa sổ, y là tỷ lệ cửa sổ có giá trị không lớn hơn x (ECDF). Đường dịch sang phải thường biểu thị giá trị lớn hơn; không diễn giải mọi đoạn giao nhau thành một thứ hạng cố định. Hàng dưới: x là phần trăm cặp frame có CIR bằng nhau chính xác trong cửa sổ. Đây không phải đường học, ROC hay biểu đồ accuracy. Các cột là ba radar, không phải ba Dataset vị trí.

### Median P95 RMS sai phân

| Radar | Fall evaluable | ADL interior | ADL junction | Fall / interior | Junction / interior |
|---|---:|---:|---:|---:|---:|
| 29171 | 3.020e-5 | 1.601e-5 | 6.785e-5 | ~1.89 | ~4.24 |
| 29444 | 1.510e-4 | 4.695e-5 | 7.185e-5 | ~3.22 | ~1.53 |
| 30722 | 7.687e-5 | 2.478e-5 | 6.752e-5 | ~3.10 | ~2.72 |

Tỷ số tính từ median các nhóm độc lập đã làm tròn, không phải median tỷ số ghép cặp theo event và không phải mức cải thiện của mô hình. Cả ba radar có fall evaluable median lớn hơn ADL interior, nhưng phân bố còn giao nhau. Radar 29171 có junction median hơn gấp đôi fall evaluable median. Hình cho thấy đuôi ADL lớn; một ngưỡng năng lượng toàn cục có nguy cơ nhầm junction/chuyển động ADL với fall, nhưng chưa có false alarm nào được đo bằng detector.

## 3. Thông tin quan trọng nhất: ba vị trí có radar phản ứng khác nhau

Median P95 RMS sai phân của fall evaluable:

| Nhóm vị trí | Số event | 29171 | 29444 | 30722 |
|---|---:|---:|---:|---:|
| Dataset 1 | 89 | 1.787e-5 | 5.534e-4 | 4.746e-5 |
| Dataset 2 | 81 | 4.385e-5 | 9.599e-5 | 1.160e-3 |
| Dataset 3 | 16 | 1.277e-4 | 3.036e-5 | 1.949e-5 |

Radar có median lớn nhất đổi theo vị trí: 29444 ở Dataset 1, 30722 ở Dataset 2, 29171 ở Dataset 3. Đây là so sánh median theo nhóm, chưa chứng minh radar đó thắng trong mọi event hay có chất lượng detection tốt nhất. Biên độ lớn không đồng nghĩa SNR cao; không suy ra khoảng cách/hướng radar chỉ từ bảng.

Hàm ý thí nghiệm: giữ đủ ba radar, khảo sát độ nhất quán của ưu thế này theo từng event trước khi chọn cơ chế kết hợp. Kết hợp bằng trung bình đều hoặc chọn radar cố định có thể làm mất trường hợp mạnh ở một kênh, nhưng chưa có ablation chứng minh. Max/learned weighting là giả thuyết cần kiểm chứng, không phải quyết định cuối. Không dùng nhãn Dataset vị trí làm đầu vào lựa chọn radar khi test.

## 4. Không gộp diễn giải fall ignored với evaluable

Trên radar 29444, ignored median 5.328e-5 gần ADL interior 4.695e-5 hơn evaluable 1.510e-4. Trên 30722, ignored median 2.247e-5 còn thấp hơn ADL interior 2.478e-5. Không suy ra các event này là ADL/nhãn sai chỉ vì yếu.

Có hai yếu tố trộn quan trọng:

- Dataset 3 chiếm 104/173 (~60.1%) event ignored, nhưng chỉ 16/186 (~8.6%) evaluable. Vị trí vốn có đáp ứng radar khác nhau, nên khác biệt gộp không tách được tác động của quality/needs_review.
- Median phần cửa sổ thuộc nhãn fall là 0.91 ở evaluable và 0.73 ở ignored. Một số ignored chỉ có 0.24 cửa sổ thuộc event mục tiêu. Dataset 3 ignored có median độ phủ 0.655 so với evaluable 0.830. Cửa sổ ngắn có context, event dài bị cắt giữa; không phải đặc trưng của toàn bộ event.

Không đổi ignored thành negative và chưa quyết định bỏ chúng khỏi huấn luyện. Bước so sánh sau cần phân tầng vị trí, độ phủ/thời lượng và junction trước khi quy khác biệt cho chất lượng nhãn.

## 5. Frame lặp và nguy cơ shortcut

Median cặp lặp: ADL interior 28.28%, junction 26.26%, fall evaluable 18.18%, ignored 14.14% trên cả ba radar. Với 99 cặp/cửa sổ, các tỷ lệ bước ~1.01 điểm phần trăm là tự nhiên. Median trùng giữa radar không có nghĩa chúng lặp ở cùng tất cả thời điểm.

Hàng dưới của hình cho thấy fall có xu hướng ít cặp lặp hơn ADL, nhưng phần chồng lấp lớn. Khác biệt có thể liên quan chuyển động hoặc cách thu/đồng bộ/biên soạn các nguồn; chưa phân biệt được nguyên nhân. Repeat fraction có thể trở thành shortcut nếu mô hình dựa vào dấu vết nguồn thay vì hình thái té ngã. Giữ nó để audit; chưa chọn làm tiêu chí detector hoặc lý do sửa dữ liệu.

## 6. Nhiều cửa sổ không đồng nghĩa nhiều nguồn độc lập

5,224 cửa sổ ADL interior chỉ thuộc 90 source path khác nhau; ví dụ `Faire_pates_5.json` góp 240 cửa sổ trên 13 stream. Điều này xác nhận dùng lại file nguồn ở train, không tự chứng minh các cửa sổ chứa frame gốc giống hệt nhau hoặc có train/val leakage. Muốn kiểm tra rò rỉ phải đối chiếu cả source path và khoảng thời gian nguồn giữa split.

Sau median theo source path rồi median giữa các path, ADL interior P95 lần lượt là 1.618e-5, 4.889e-5, 2.715e-5: gần median theo cửa sổ ở cả ba radar. Hai tóm tắt cùng hỗ trợ khác biệt fall/interior quan sát được, nhưng không biến các mẫu thành độc lập theo người/phòng/buổi ghi.

Đặc biệt không so trực tiếp hai median junction rồi bảo hiệu ứng biến mất sau cân bằng nguồn: bảng source-balanced bỏ 1,117/1,416 cửa sổ junction có nhiều source path, còn 299 cửa sổ một nguồn trước khi gom thành 78 path. Đây là thay đổi tập mẫu, không chỉ thay trọng số. 186 và 173 source key fall trong bảng lần lượt bằng số event cùng nhóm; cân bằng theo file chưa giảm ảnh hưởng các event chung người/buổi ghi.

## 7. Hướng EDA tiếp theo, chưa viết Cell 8

Ưu tiên phân tích event-level phối hợp radar và tiến trình thời gian trước/trong/sau fall: tần suất radar phản ứng mạnh nhất, trường hợp cả ba yếu, độ tăng so với nền cục bộ, độ trễ/đỉnh so với t_start/t_end. Kiểm soát junction, mọi fall lân cận và overlap; nền trước event không tự mặc định là sạch. Nếu dùng bộ lọc có trạng thái phải tính liên tục theo stream, không reset tại cửa sổ/event.

Phân tích này sẽ giúp chọn cách kết hợp radar và chiều dài context cho temporal localization, thay vì chỉ xem một cửa sổ có năng lượng cao. Cần thêm audit source path/interval giữa split trước khi thiết kế validation hay cửa sổ train, không tạo random window split trên các đoạn dùng chung nguồn.

Chưa chọn kiến trúc cuối, chưa huấn luyện, chưa báo cáo detection score. Lần capture đầu chỉ có một hình; đã nhận và lưu bổ sung hình thứ hai trong lượt tiếp theo, không yêu cầu chạy lại cell.

## 8. Bổ sung khi nhận hình phân tầng theo vị trí

Màu xanh dương/xanh lá/tím lần lượt là Dataset 1/2/3; nét liền là evaluable, nét đứt là ignored. Ba panel vẫn là ba radar. Đường càng sang phải thì P95 sai phân thường càng lớn; không phải accuracy cao hơn. Các thang x hiển thị trong ảnh cần được đọc theo nhãn tick, không so biên độ bằng vị trí pixel giữa các panel.

Quan sát mới hỗ trợ kết quả từ bảng: ở radar 29444, Dataset 1 ở phía phải Dataset 2, rồi Dataset 3; ở radar 30722, Dataset 2 ở phía phải Dataset 1, rồi Dataset 3. Ở radar 29171, evaluable Dataset 3 dịch phải mạnh, nhưng ignored Dataset 3 trải rộng hơn và dịch về trái. Đây là quan hệ thống kê trong train, chưa tách nguyên nhân hình học, loại fall, người hay buổi ghi.

Nhãn ignored không đồng nghĩa biên độ yếu trong mọi nhóm. Ví dụ Dataset 1/radar 29444: median ignored 6.805e-4, evaluable 5.534e-4, tức ignored còn cao hơn khoảng 23% theo median. Dataset 2/radar 30722: ignored 9.991e-4 so với evaluable 1.160e-3, thấp hơn khoảng 14%. Dataset 3/radar 29171: evaluable 1.277e-4 so với ignored 3.657e-5, tỷ số median khoảng 3.49. Tất cả tỷ số là tính từ bảng đã làm tròn, không phải so sánh ghép cặp/có kiểm định hay hiệu quả detection.

Sự tách rõ ở Dataset 3/radar 29171 đáng điều tra theo từng event, nhưng chỉ có 16 evaluable so với 104 ignored. Đường liền có bước lớn là hệ quả ECDF mẫu nhỏ (mỗi event ~6.25 điểm phần trăm), không tự chứng minh lượng tử hóa hay tín hiệu lỗi. Khác biệt độ phủ cửa sổ, subtype fall, vị trí và phiên ghi vẫn là yếu tố trộn cần kiểm soát; chưa kết luận quality là nguyên nhân duy nhất và chưa suy ra chính sách loại/giữ mẫu khi train.

Ảnh bổ sung củng cố hướng phân tích phối hợp radar ở cấp event và theo diễn tiến thời gian. Không chọn radar bằng nhãn Dataset tại test, không bỏ kênh 29171, và chưa kết luận fusion max hay attention sẽ tốt hơn trước khi kiểm chứng.
