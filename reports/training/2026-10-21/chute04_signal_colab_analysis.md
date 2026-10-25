# Diễn giải audit tín hiệu Chute04 — checkpoint epoch 12

## Bằng chứng và lưu trữ

Nguồn: output người dùng gửi sau cell 8, gồm năm bảng, sáu dòng PASS và bảy PNG. Hai cặp ảnh giống nhau byte-for-byte: attachment 1/2 (case01), 3/4 (case02). Có năm hình khác nhau: case01, case02, case04, case05, case06. Chưa có ảnh case03/gt_0444. Đã giữ cả bảy file gốc trong archive; notebook nhúng mỗi ảnh khác nhau một lần và lưu ánh xạ duplicate trong provenance. Không tạo lại hình còn thiếu.

Các bảng được chép từ hội thoại, giữ độ làm tròn và phần selection bị cắt như đã hiển thị, thêm header row_index và chuẩn hóa khoảng trắng. Không nhận CSV/NPZ/settings gốc; không coi dữ liệu đã chép là kết quả full precision. Đã xác minh GT ID, stream, khoảng thời gian, cờ evaluable và thời gian segment với metadata local. Không chạy training hay inference mới.

## Những kết luận được hỗ trợ

### 1. Các cửa sổ được kiểm tra có mapping nội bộ nhất quán

Cả sáu cửa sổ có timestamp 50 Hz phù hợp, sai phân raw CIR khớp cache với max absolute error hiển thị 0, target khớp quy tắc nhãn/ignore. Điều này làm giảm khả năng lỗi đơn giản như lệch chỉ số raw→delta→target ở chính các cửa sổ này.

Không chứng minh nhãn khớp sự kiện vật lý, không chứng minh toàn tập đúng, không xác minh lại toàn bộ EMA từ đầu stream, không kiểm tra lại trực tiếp model inference với trọng số. Artifact consistency của cell 7 và cache consistency của cell 8 là các kiểm tra khác nhau.

Case03 có 551 frame, window_start 1298,82 thay vì 1298,84 do floor trên số thực lúc chọn cửa sổ. Đây là thêm một frame 20 ms ở ngữ cảnh bên trái; time axes và indexing đều dùng chỉ số frame thực. Không phải bằng chứng GT/prediction bị dịch hàng giây; chưa đổi source cell đã chạy.

### 2. Ít nhất các FN được chọn không đơn giản là không có biến động CIR

Case01 (Dataset 1, FN): radar 29444 có normalized delta RMS pre 0,2896 → GT 2,9744 → post 2,1020; normalized EMA RMS trong GT 1,9220. Heatmap/đường delta cho thấy biến động trong vùng nhãn, trong khi p_max trong GT chỉ 0,0001. Probability tăng cao muộn khoảng +5 s trong hình, nhưng không thể khẳng định đó là phát hiện cùng cú té hoặc xác định hành động từ radar đơn thuần.

Case03 (Dataset 1, FN có overlap, chỉ có bảng trong lượt này): radar 29444 delta RMS GT 2,5296; p_max 0,9450. Bảng cùng audit trước phù hợp với sai định vị thay vì hoàn toàn không phản ứng. Không nhận thêm heatmap case03 nên không suy diễn cấu trúc hình mới.

Case04 (Dataset 1, TP): radar 29444 delta RMS GT 3,2100, p_max 0,9983; xác suất cao phần lớn vùng GT rồi giảm quanh sau GT. Biên độ gộp 2,9744 của FN01 và 3,2100 của TP04 không khác theo một trật tự đủ để kết luận ngưỡng năng lượng phân biệt được đúng/sai. Hai mẫu không phải matched pair chỉ khác một yếu tố; duration và ngữ cảnh khác nhau.

Case02 (Dataset 2, FN): radar 30722 delta RMS pre 2,1136, GT 2,1916, post 0,1285. Biến động đã mạnh trước GT, duy trì trong GT rồi giảm sau; EMA RMS GT 1,4728. Mô hình gần như không phản ứng trong cả cửa sổ đã vẽ (p_max trong GT 0,0004). Mẫu này không phải phiên bản giống case01 nhưng mọi tín hiệu bị yếu đi. Không thể định danh động tác thực tế hoặc kết luận sai nhãn từ các đường RMS.

Các số trên chia cho train RMS riêng từng radar/channel: không phải SNR hay công suất vật lý chung; radar có normalized RMS lớn không tự động là radar có chất lượng tốt nhất. Biến động có thể do chuyển động, nhiễu hoặc yếu tố khác. Phát hiện không chỉ dựa vào độ lớn RMS.

### 3. Khác biệt giữa radar đáng thử nghiệm, nhưng chưa chứng minh fusion là nguyên nhân

Trong các ví dụ Dataset 1 đã chọn, biến động nổi bật ở 29444; ở hai ví dụ Dataset 2, biến động nổi bật ở 30722. Đây là tín hiệu để cân nhắc fusion thích nghi hoặc tăng tính bền vững theo radar trong một ablation. Không suy rộng thành quy tắc cố định dataset→radar cho test; không sử dụng nhãn vị trí làm feature.

Mô hình concat hiện tại vẫn có thể học trọng số theo radar, không mặc định trộn trung bình bằng nhau. Các hình không cho biết nó thực sự dựa vào radar nào; cần thí nghiệm mới để xác định.

### 4. Repeat bất thường ở một FN, không phải lời giải thích chung

Case02 có 36,2832% repeat pair trong GT ở 29171 và 30722, 21,2389% ở 29444; case01 chỉ 0–3% nhưng cũng là FN. Case04 TP khoảng 5,4545%. Case02 đáng thử tính bền vững trước frame lặp, nhưng chưa có bằng chứng lặp là nguyên nhân tạo FN. Repeat không tự chứng minh mất gói; không nội suy/xóa frame và đổi timeline tùy tiện.

### 5. Junction và EMA có thể tạo thông tin ngữ cảnh mạnh

Ở case01/03/04/05/06, cửa sổ có segment boundary trước GT. Những vệt rộng trong EMA heatmap quanh biên segment và đỉnh delta ngắn trước GT phù hợp với chuyển nền khi ghép clip. Segment onset so với GT là −1,72 / −1,36 / −2,80 / −2,08 / −2,04 s tương ứng. Case02 nằm hoàn toàn trong một segment, bắt đầu source segment trước GT 4,66 s; không có junction nằm trong cửa sổ pre 4 s.

EMA liên tục không đồng nghĩa đã loại bỏ mọi ảnh hưởng của biên ghép. Với tau=3 s, dấu vết thay đổi nền có thể tồn tại vào vùng GT. Đây là giả thuyết shortcut/context cần kiểm chứng, không phải kết luận mô hình đang dùng junction. Biên ghép xuất hiện cả TP và FN; không reset EMA hoặc cắt prediction theo composition để cải thiện validation.

### 6. Train có Chute04, không thiếu nghiêm trọng về số event so với loại khác

Đếm lại GT train evaluable: Chute01=42, Chute02=52, Chute03=51, Chute04=41. Chute04 có số lượng gần Chute01, trong khi recall validation thấp hơn nhiều. Không nên quy toàn bộ lỗi cho mất cân bằng giữa bốn loại té hay lập tức nhân trọng số Chute04 rất lớn. Vẫn có mất cân bằng fall/background, khác biệt hình thái và khác biệt chất lượng trong từng nhóm.

Case05 train Dataset 1: radar 29444 delta RMS GT 4,1181; case06 train Dataset 2: radar 30722 delta RMS GT 1,1342. Có ví dụ train với radar nổi bật tương ứng các ví dụ val. Chưa chạy prediction trên train nên không biết chúng đã được mô hình học đúng hay chưa; không gọi hai trường hợp này là TP hoặc là bằng chứng tổng quát hóa thất bại.

## Ưu tiên thí nghiệm sau audit

Đủ bằng chứng để chuyển sang thí nghiệm có kiểm soát, không cần lặp lại audit rộng. Hiện chưa chọn một nguyên nhân duy nhất.

1. Giữ baseline/decoder/weights epoch12 làm đối chứng. Thực hiện một thử nghiệm decoder nhỏ chốt trước trên probabilities đã có để đo mức cải thiện có thể đạt chỉ bằng hậu xử lý. Đánh giá mean F1 0,1/0,3/0,5, số TP/FP/FN và từng stream; không cố tối ưu riêng sáu ví dụ. Không kỳ vọng decoder cứu các vùng có xác suất gần 0.
2. Nếu bước decoder không xử lý nút thắt chính, ưu tiên một ablation biểu diễn/ngữ cảnh hoặc fusion, mỗi lần một nhóm thay đổi. Baseline temporal receptive field là 129 frame, khoảng 2,58 s, dù input window 8 s; EMA vẫn mang trạng thái quá khứ nên không gọi 2,58 s là toàn bộ lịch sử tín hiệu. Khi mở rộng receptive field phải tăng context padding phù hợp, không chỉ tăng input window.
3. Khi thiết kế run mới, có thể bổ sung inference train để biết Chute04 khó ngay trên train hay chủ yếu ở val. Các hard negatives và oversampling phải lấy từ train, giữ ignored mask. Chưa có cơ sở sửa nhãn, dịch toàn bộ prediction hoặc chọn radar theo metadata nguồn.

Chỉ chọn cấu hình cuối bằng điểm development validation đã dùng lựa chọn checkpoint. Không tuyên bố điểm test, thứ hạng hay lợi ích paper từ các mẫu được chọn có chủ đích. Chưa viết cell9 hoặc thay code training trong lượt này.
