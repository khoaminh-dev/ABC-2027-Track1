# Đọc nghiên cứu sau baseline và ensemble — ABC2027

Ngày: 22/10/2026. Mục tiêu: chọn thí nghiệm có cơ sở, ưu tiên điểm challenge. Đây là ghi chép nghiên cứu và đề xuất, không phải kết quả huấn luyện mới. Không sửa notebook, trọng số, decoder hay submission trong lượt này.

## 1. Điểm xuất phát từ thực nghiệm của chúng ta

| Cấu hình, cùng decoder D08 | Mean event F1 | F1@0.5 | Chute04 TP/evaluable @0.3 |
|---|---:|---:|---:|
| Baseline epoch 12 | 0.75058 | 0.67133 | 6/14 |
| Dilation ×2 epoch 15 | 0.74510 | 0.63235 | 5/14 |
| Ensemble xác suất 50/50 | 0.75524 | 0.65734 | 5/14 |

Nguồn: [phân tích ensemble](../../training/2026-10-22/ensemble_colab_analysis.md). Ensemble tăng 0.46620 điểm phần trăm metric chính nhưng không cải thiện mọi ngưỡng; hai mô hình cùng bỏ sót 11 GT ở tIoU 0.3. Vì thế, tiếp tục trung bình xác suất không trực tiếp giải quyết điểm yếu chung. Chưa chứng minh nguyên nhân là fusion, sampling hay biểu diễn. Chưa có test độc lập và chưa đo biến động giữa seed.

## 2. Phạm vi đọc và chất lượng bằng chứng

Đã đọc lại các phần phương pháp/thực nghiệm liên quan của hai PDF LIARA trong workspace; kiểm tra trực quan trang 8 bài CNN-LSTM. Đã đọc các phần phương pháp của TGRS 2022, MS-TCN++, ASRF, ActionFormer và preprint radar 2026 qua toàn văn. Không có nghĩa đã thẩm định mã hoặc tái lập kết quả của các tác giả.

Phân biệt ba lớp bằng chứng: cùng nguồn LIARA nhưng khác protocol; continuous radar trên bộ khác; phương pháp phân đoạn/định vị hành động từ video. Chưa xác minh được bài nào trong đợt đọc này báo kết quả trên đúng stream và evaluator ABC2027 hiện tại.

Không dùng accuracy phân loại clip hoặc frame để so trực tiếp với event F1. Q1/Q2 là xếp hạng tạp chí theo hệ thống, năm và ngành; xem bảng SJR 2024 trong [bản rà soát trước](../2026-10-21/literature_review_and_training_plan.md), chưa kiểm tra lại quartile trong lượt này. GoodIT, WACV và ECCV là hội nghị; arXiv là preprint, không gán Q1/Q2.

## 3. Những bài cần học phương pháp

### A. Cùng nguồn LIARA: CNN-LSTM và augmentation thứ tự radar

Maître, Bouchard, Gaboury. **Fall Detection With UWB Radars and CNN-LSTM Architecture**, IEEE JBHI, 2021. [DOI](https://doi.org/10.1109/JBHI.2020.3027967); [PDF local](../../../docs/Fall_Detection_With_UWB_Radars_and_CNN-LSTM_Architecture.pdf).

Trang PDF 8 mô tả tạo thêm năm hoán vị từ mỗi bộ ba chuỗi radar, tức sáu thứ tự đầu vào. Đây là chi tiết đáng bổ sung vào kế hoạch. Bài dùng CNN-LSTM, cửa sổ 15 giây và protocol khác challenge. Không sao chép cách dùng test để theo dõi/lưu trọng số được mô tả trên cùng trang.

**Giả thuyết của chúng ta:** thử hoán vị radar trong train để giảm phụ thuộc vào vị trí kênh trong concat. Chuẩn hóa theo đúng radar vật lý trước; hoán vị nguyên cặp EMA/delta và toàn bộ thời gian của cửa sổ. Không hoán vị thời gian, range bin hoặc nhãn. Danh tính radar có thể hữu ích, nên đây là giả thuyết cần đối chứng, không phải bất biến vật lý đã được bảo đảm.

### B. Cùng nguồn LIARA: tiền xử lý là một biến thực nghiệm

Imbeault-Nepton và cộng sự. **Fall Detection from UWB Radars: A Comparative Analysis of Deep Learning and Classical Machine Learning Techniques**, GoodIT 2023. [DOI](https://doi.org/10.1145/3582515.3609535); [PDF local](../../../docs/FallDetectionfromUWBRadarsAComparativeAnalysisofDeepLearningandClassicalMachineLearningTechniques.pdf).

Bài so sánh biểu diễn/lọc tín hiệu với CNN và học máy cổ điển. Kết quả phân loại clip cao không chuyển thành bảo đảm event F1. Cấu hình bin trong bài cũng khác tensor challenge. Nếu cần kiểm tra shortcut ngữ cảnh, một ablation riêng chỉ dùng delta là bước rẻ hơn thay toàn bộ mô hình; bộ lọc mới phải xử lý liên tục, không reset theo segment nguồn.

### C. Radar liên tục đa cảm biến: fusion ở mức đặc trưng

Zhu, Guendel, Yarovoy, Fioranelli. **Continuous Human Activity Recognition With Distributed Radar Sensor Networks and CNN–RNN Architectures**, IEEE TGRS 60, 2022. [DOI](https://doi.org/10.1109/TGRS.2022.3189746); [repository tác giả](https://repository.tudelft.nl/record/uuid%3A6f1d02f9-a313-4f52-b65c-cc84dbd2c98a); [toàn văn đã đọc](https://tdsr-uwb.com/wp-content/uploads/2024/10/3_Continuous_Human_Activity_Recognition_With_Distributed_Radar_Sensor_Networks_and_CNNRNN_Architectures.pdf).

Mục III.C–E: encoder CNN chia sẻ trọng số, fusion đặc trưng bằng channelwise max pooling rồi mô hình thời gian. So sánh early/halfway/late fusion. Dữ liệu năm radar và spectrogram khác LIARA. Bài hỗ trợ việc kiểm tra cách kết hợp góc nhìn, không chứng minh max pooling sẽ tốt hơn concat trên CIR của ta.

### D. MS-TCN++: phối hợp gần và xa, không chỉ tăng dilation

Li và cộng sự. **MS-TCN++: Multi-Stage Temporal Convolutional Network for Action Segmentation**, IEEE TPAMI, bản online 2020, volume 45(6), 2023. [DOI](https://doi.org/10.1109/TPAMI.2020.3021756); [bản tác giả](https://pages.iai.uni-bonn.de/gall_juergen/download/jgall_MSTCN_pami2020.pdf).

Dual-dilated layer kết hợp receptive field ngắn và dài; tách bước sinh dự đoán và tinh chỉnh, duy trì độ phân giải thời gian. Đây là bằng chứng trên video. Thử nghiệm ×2 của ta không tương đương thiết kế này. Một nhánh thời gian đa tỉ lệ nhỏ là giả thuyết tiếp theo; tránh smoothing mạnh làm mất sự kiện ngắn hoặc làm mờ biên.

### E. ASRF: nhận diện sự kiện và nhận diện biên là hai nhiệm vụ

Ishikawa và cộng sự. **Alleviating Over-Segmentation Errors by Detecting Action Boundaries**, WACV 2021. [Trang hội nghị](https://openaccess.thecvf.com/content/WACV2021/html/Ishikawa_Alleviating_Over-Segmentation_Errors_by_Detecting_Action_Boundaries_WACV_2021_paper.html); [toàn văn arXiv](https://arxiv.org/pdf/2007.06866).

Hai nhánh dự đoán lớp hành động và biên không phụ thuộc lớp; dùng biên để tinh chỉnh phân đoạn. Majority voting của bài không nên sao chép nguyên cho fall hiếm. Đề xuất riêng của ta là head start/end nhẹ với target mềm quanh biên, giữ mask ignored. Đây không phải mô tả nguyên bản ASRF; cần kiểm nghiệm và không kỳ vọng cứu FN có xác suất gần zero chỉ bằng head biên.

### F. ActionFormer: dự đoán trực tiếp khoảng sự kiện

Zhang, Wu, Li. **ActionFormer: Localizing Moments of Actions with Transformers**, ECCV 2022. [DOI](https://doi.org/10.1007/978-3-031-19772-7_29); [toàn văn](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136640485.pdf).

Thiết kế anchor-free dự đoán lớp và khoảng cách đến đầu/cuối hành động. Bài dùng đặc trưng đa tỉ lệ và attention cục bộ trên video. Có thể học nguyên lý boundary regression mà không bê cả Transformer vào dữ liệu ít sự kiện. Xếp sau các ablation nhẹ vì thay head/target/decoder sẽ tăng chi phí kiểm chứng.

### G. Preprint mới: fusion thích nghi và RadarDropout

Hiam, Soleymani. **Robust Continuous Human Activity Recognition Using Deep Learning and Distributed Radar Sensors**, arXiv:2609.10419v1, 09/09/2026. [Toàn văn](https://arxiv.org/html/2609.10419v1).

Shared ConvNeXt encoder, attention giữa radar, BiGRU; RadarDropout và time–frequency masking. Dữ liệu năm radar, chín hoạt động, không phải LIARA. Đây là preprint; chưa có bằng chứng đã phản biện và chưa xác minh ablation tách riêng lợi ích RadarDropout. Với ta, bỏ radar có thể vô tình xóa góc nhìn duy nhất hữu ích: chỉ thử riêng, mức nhẹ, sau phép hoán vị.

### Các bài chỉ dùng để tham khảo, chưa dựa vào chi tiết phương pháp

- **Hybrid vision transformer and ResNet for fall detection using UWB radar signals**, Applied Intelligence, 2025, [DOI](https://doi.org/10.1007/s10489-024-06156-9): truy cập abstract, không toàn văn trong lượt này. Accuracy cao trên LIARA không phải lý do đủ để chuyển sang ViT.
- **Classification Strategies for Radar-Based Continuous Human Activity Recognition with Multiple Inputs and Multi-Label Output**, IEEE Sensors Journal, 2024, [DOI](https://doi.org/10.1109/JSEN.2024.3429549): abstract và tóm tắt do tác giả cung cấp. Multi-label theo cửa sổ không đồng nghĩa định vị chính xác đầu/cuối sự kiện.
- **mmWave-CSARNet**, [DOI](https://doi.org/10.1016/j.patcog.2026.113830): chỉ thấy preview, toàn văn bị chặn. Issue ghi tháng 11/2026; chưa xác minh ngày online. Không dùng làm căn cứ chính cho quyết định hôm nay.

## 4. Thứ tự thí nghiệm đề xuất — chưa triển khai

1. **Chẩn đoán toàn bộ train bằng baseline đã lưu.** D08 cố định, cùng evaluator; recall theo loại té, probability trên GT, FP/hour. Đây là in-sample diagnostic. Train Chute04 thấp: xem khả năng học, sampling và tín hiệu; train cao nhưng val thấp: ưu tiên regularization/tổng quát hóa. Hai trường hợp chỉ gợi ý, không tự chứng minh nguyên nhân.
2. **Ứng viên training đầu tiên: chỉ thêm radar permutation**, nếu audit ủng hộ hướng tổng quát hóa. Giữ kiến trúc baseline, nhãn, mask, decoder, lịch học và budget. Dùng cùng seed để đối chiếu, sau đó kiểm tra nhiều seed nếu có lợi ích đáng kể. Không thêm dropout, loss mới và sampling mới cùng lúc.
3. **Học biên hoặc multi-scale TCN, từng thí nghiệm riêng.** Chọn theo loại lỗi còn lại. Không lấy composition junction làm nhãn biên fall. Boundary target mềm là giả thuyết để xử lý bất định nhãn, không sửa GT đánh giá.
4. **Fusion thích nghi/RadarDropout**, chỉ khi kết quả tiếp tục cho thấy phụ thuộc góc nhìn. Giữ log theo radar và event, tránh giải thích attention weight như bằng chứng nhân quả.
5. **Ensemble sau khi có mô hình bổ sung lỗi thực sự.** Không dò hàng loạt tỷ trọng trên cùng 67 GT validation. Giữ baseline và ensemble hiện tại làm mốc đối chứng.

## 5. Quy tắc để không đánh đổi khả năng tái lập lấy điểm validation

- Chỉ dùng dữ liệu challenge được phép cho training/inference; không tải thêm bản ghi hoặc checkpoint LIARA bên ngoài để huấn luyện. Metadata nguồn chỉ audit, không làm input.
- Mean event F1 gộp @0.1/0.3/0.5 là tiêu chí chọn chính. Luôn báo thêm từng ngưỡng, TP/FP/FN, FP/hour, Chute04 recall, chi phí inference và event được/mất match.
- D08 cố định cho so sánh mô hình ban đầu; không đổi decoder ngầm để làm đẹp từng nhánh. Lưu toàn bộ thử nghiệm, kể cả giảm điểm.
- Mọi phép fit thống kê chỉ trên train. Không random split cửa sổ chồng lấn; không dùng test để chọn checkpoint. Chọn bằng val nhiều lần phải ghi rõ là development results.
- CIR hiện có không mặc nhiên là complex I/Q. Không gọi FFT tùy ý là Doppler/vận tốc vật lý nếu chưa kiểm chứng đặc tả.
- Kết quả ×2 dilation kém không phủ định mọi mô hình ngữ cảnh dài; ensemble tăng ít không chứng minh cải thiện tổng quát. Không hứa mức điểm tương lai từ bài báo.

**Kết luận:** nghiên cứu gợi ý cải thiện cách dùng ba góc nhìn và cách học khoảng sự kiện, thay vì chỉ tăng kích thước mô hình. Bước ngay trước training mới vẫn là audit Chute04 toàn train; radar permutation là ứng viên rẻ, sát nguồn dữ liệu và dễ kiểm chứng nhất trong đợt đọc này.
