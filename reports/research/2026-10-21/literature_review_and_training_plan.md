# Tổng quan nghiên cứu và hướng triển khai ABC2027

Ngày rà soát: 21/10/2026. Ưu tiên: điểm challenge trước, đóng góp bài báo sau.

Trạng thái: chưa huấn luyện mô hình; không thay đổi notebook hoặc cache trong lượt rà soát này. Đây là tổng hợp bằng chứng và đề xuất thử nghiệm, không phải kết quả thực nghiệm của nhóm.

## 1. Kết luận để ra quyết định

Hướng xuất phát hợp lý là encoder CIR nhỏ cho từng radar, kết hợp ba góc nhìn và mô hình thời gian dự đoán xác suất fall theo frame. Cần đánh giá cả pipeline chuyển xác suất thành event bằng evaluator chính thức. Chưa có bằng chứng để chọn một mô hình lớn chỉ vì bài cũ báo accuracy gần 99%.

Trong phạm vi rà soát, chưa tìm thấy bài được xác minh là đánh giá trên đúng các stream và protocol ABC2027 hiện tại. Các bài gần nhất sử dụng nguồn LIARA gốc: cùng dòng dữ liệu, nhưng không cùng bài toán/chia tập/nhãn/chỉ số. Những công trình liên quan trên FMCW và video chỉ cung cấp nguyên lý thiết kế, không phải kết quả có thể chuyển trực tiếp sang challenge.

## 2. Quy ước Q1/Q2 và mức độ đọc

Dùng SCImago SJR **năm tham chiếu 2024**, không phải JCR, không mặc định là quartile tại năm xuất bản của từng bài. Q1/Q2 là thuộc tính tạp chí theo hệ thống/năm/ngành, không bảo đảm mọi protocol trong bài đều phù hợp.

| Tạp chí | SJR 2024 | Quartile tham chiếu | Bằng chứng |
| --- | ---: | --- | --- |
| IEEE Journal of Biomedical and Health Informatics | 1.649 | Q1, best quartile | [SCImago](https://www.scimagojr.com/journalrank.php?country=US&min=300&min_type=cd&ord=desc&order=cpd&page=8&total_size=1757) |
| IEEE Sensors Journal | 1.039 | Q1, best quartile | [SCImago](https://www.scimagojr.com/journalrank.php?area=3100&ord=desc&order=tc) |
| IEEE Transactions on Pattern Analysis and Machine Intelligence | 3.910 | Q1, best quartile | [SCImago](https://www.scimagojr.com/journalrank.php?category=1703&ord=desc&order=titem) |
| Applied Intelligence | 0.932 | Q2, Artificial Intelligence | [SCImago](https://www.scimagojr.com/journalsearch.php?q=23674&tip=sid) |

Một số trang SCImago chặn mở trực tiếp; các giá trị trên được đối chiếu qua nội dung SCImago được công cụ tìm kiếm lập chỉ mục. Bảng xếp hạng có thể đổi khi trang cập nhật năm. Không gắn nhãn “bài tạp chí Q1/Q2” cho GoodIT hay bài trong Transportation Research Procedia.

Đã đọc phần phương pháp/kết quả liên quan trong toàn văn ba PDF nguồn LIARA đang có trong workspace; kiểm tra trực quan bảng kết quả và protocol ở các trang quan trọng. Có thêm hai bản tác giả công khai về continuous radar và temporal segmentation. Các bài chỉ tiếp cận được abstract được đánh dấu rõ bên dưới; không suy diễn chi tiết huấn luyện chưa đọc được.

## 3. Những bài trực tiếp về nguồn LIARA

### P1. Maître, Bouchard, Gaboury (2021): CNN-LSTM

**Fall Detection With UWB Radars and CNN-LSTM Architecture.** IEEE JBHI 25(4), 1273-1283. Online 2020. DOI: [10.1109/JBHI.2020.3027967](https://doi.org/10.1109/JBHI.2020.3027967).

Toàn văn: [PDF local](../../../docs/Fall_Detection_With_UWB_Radars_and_CNN-LSTM_Architecture.pdf). Phần phương pháp và đánh giá: trang PDF 5-10; kiểm tra trực quan trang 8.

- Dữ liệu gồm 600 cú ngã mô phỏng, 10 nam giới khỏe mạnh 23-39 tuổi, ba vị trí thảm và bốn kiểu ngã. Đây không phải quần thể người cao tuổi ngã tự nhiên.
- Cửa sổ 15 giây, chồng lấn 95%. Kết hợp CNN và LSTM; so sánh chia instance, chia file và leave-one-subject-out (LOSO: giữ một người ngoài tập huấn luyện).
- Kết quả phụ thuộc vị trí và protocol. Accuracy trung bình LOSO theo ba vị trí khoảng 88.1%, 91.5%, 82.6%; không phải event F1 trên ABC2027.
- Trang 8 mô tả sử dụng test như validation trong quá trình theo dõi huấn luyện/lưu trọng số. Vì vậy không nên xem đây là final test hoàn toàn không tham gia chọn mô hình. Cửa sổ chồng lấn khi chia ngẫu nhiên cũng tạo nguy cơ tương quan cao giữa hai phía.

**Kế thừa:** mô hình hóa động học theo thời gian và kiểm tra tổng quát hóa giữa người/vị trí. **Không sao chép:** nhãn cho cả clip 15 giây, random window split hoặc chọn checkpoint bằng final test. Các hạn chế protocol không đồng nghĩa mọi đóng góp của bài đều vô giá trị.

### P2. Imbeault-Nepton và cộng sự (2023): tiền xử lý và CNN/RF

**Fall Detection from UWB Radars: A Comparative Analysis of Deep Learning and Classical Machine Learning Techniques.** ACM GoodIT, 197-204. DOI: [10.1145/3582515.3609535](https://doi.org/10.1145/3582515.3609535).

Toàn văn: [PDF local](../../../docs/FallDetectionfromUWBRadarsAComparativeAnalysisofDeepLearningandClassicalMachineLearningTechniques.pdf). Đọc phương pháp/kết quả trang 3-7; kiểm tra trực quan Tables 4-6 trang 7.

- Cùng nguồn 600 falls, ba radar, 50 Hz; cửa sổ 15 giây, overlap 95%, đánh giá LOSO.
- So sánh CNN với đặc trưng thủ công và Random Forest; thử Butterworth/Chebyshev I bandpass 1-5 Hz. CNN có lọc đạt accuracy rất cao, khoảng 99.2-99.8% ở các vị trí trong protocol của bài.
- Bài bỏ 50 frame đầu mỗi recording để giảm transient bộ lọc. Bài mô tả 184 giá trị range, khác 368 bins trong gói challenge.

**Kế thừa:** tiền xử lý là một giả thuyết đáng thử trước khi tăng model. **Không suy ra:** bandpass này chắc chắn tối ưu event localization. Không cắt một giây ở mọi cửa sổ hay reset filter tại junction; phải giữ đồng hồ stream. Không tự suy đoán 368 là hai kênh I/Q hoặc chia đôi range khi chưa có bằng chứng.

### P3. Abudalfa & Bouchard (2025): transfer learning ảnh

**Transfer Learning using Computer Vision Models for Fall Detection from UWB Radars.** Transportation Research Procedia 84, 19-26. DOI: [10.1016/j.trpro.2025.03.039](https://doi.org/10.1016/j.trpro.2025.03.039).

Toàn văn: [PDF local](../../../docs/1-s2.0-S2352146525000870-main.pdf). Phương pháp/kết quả trang 2-7; Table 1 và confusion matrices trang 7 đã kiểm tra trực quan.

- Cửa sổ 4 giây, overlap 90%; ba radar làm các kênh đầu vào cho ResNet18/VGG16/AlexNet. LOSO bên ngoài và validation trong phần train; cách nhóm các fold nội bộ chưa đủ rõ để kết luận có hay không leakage do cửa sổ.
- ResNet có F1 khoảng 0.94/0.95/0.90 theo vị trí; đây là F1 phân loại cửa sổ, không phải F1 ghép event theo tIoU.
- Phân bố nhãn trong confusion matrices có fall chiếm khoảng 72%, rất khác challenge hiện tại.

**Phân tích riêng:** với tỷ lệ positive 72%, một bộ đoán tất cả là fall đã có F1 = 2×0.72/(1+0.72) ≈ 0.837. Đây là minh họa tác động của phân bố lớp, không phải kết luận các mạng trong bài luôn đoán fall. Không lấy F1 cao giữa các protocol khác nhau làm bằng chứng kiến trúc mạnh hơn.

### P4. Abudalfa & Bouchard (2025): ViT + ResNet

**A hybrid vision transformer and residual neural network model for fall detection using UWB radars.** Applied Intelligence 55, article 222; online 26/12/2024. DOI: [10.1007/s10489-024-06156-9](https://link.springer.com/article/10.1007/s10489-024-06156-9).

**Chỉ đọc abstract và metadata của nhà xuất bản/cơ quan tác giả; chưa có toàn văn.** Bài kết hợp ViT và ResNet, sử dụng ba radar, mười người, ba vị trí và LOSO; báo accuracy gần 99%. Liên quan trực tiếp nguồn dữ liệu, nhưng chưa có căn cứ từ phần đọc được để xác nhận khả năng định vị event hoặc sao chép cấu hình huấn luyện. Giữ làm hướng đối chứng sau, chưa ưu tiên triển khai.

## 4. Nghiên cứu bổ trợ có giá trị thiết kế

### P5. Shrestha và cộng sự (2020): continuous radar

**Continuous Human Activity Classification From FMCW Radar With Bi-LSTM Networks.** IEEE Sensors Journal 20(22), 13607-13619. DOI: [10.1109/JSEN.2020.3006386](https://doi.org/10.1109/JSEN.2020.3006386).

Bản tác giả: [nguồn Đại học Glasgow](https://eprints.gla.ac.uk/219214/1/219214.pdf), [PDF local](../../../docs/literature_review/Shrestha2020_Continuous_Radar_BiLSTM.pdf). Đã đọc nội dung liên quan continuous activity, đánh giá và clutter, không khẳng định đọc từng trang.

Dữ liệu 15 người với sáu hoạt động liên tục; bài xem xét chuyển tiếp hoạt động và khái quát hóa giữa người. Gợi ý đáng dùng là đánh giá tín hiệu liên tục thay vì chỉ clip sạch, cùng ablation tiền xử lý. Cảm biến FMCW khác CIR của challenge; không gọi sai phân CIR hiện tại là Doppler hay suy vận tốc theo công thức không được xác minh.

### P6. Shen và cộng sự (2023): kết hợp nhiều góc nhìn

**An Indoor Fall Monitoring System: Robust, Multistatic Radar Sensing and Explainable, Feature-Resonated Deep Neural Network.** IEEE JBHI 27(4), 1891-1902. DOI: [10.1109/JBHI.2023.3237077](https://pubmed.ncbi.nlm.nih.gov/37022061/).

**Đọc abstract và chú thích hình trên PubMed; chưa đọc toàn văn.** Hệ thống hai radar FMCW vuông góc, multi-stream feature fusion; báo accuracy nhị phân 99.3%. Hỗ trợ động cơ kết hợp góc nhìn, không chứng minh cần ba backbone lớn hoặc attention chắc chắn tốt hơn concatenation cho ABC2027.

### P7. Yang & Ye (2024): phát hiện ngã liên tục hai giai đoạn

**Design of a Two-Stage Continuous Fall Detection System Using Multiframe Radar Range-Doppler Maps.** IEEE Sensors Journal 24(21), 36066-36075. DOI: [10.1109/JSEN.2024.3458068](https://ieeexplore.ieee.org/abstract/document/10682489).

**Chỉ đọc abstract nhà xuất bản.** Kết hợp bước sàng lọc và CNN+TCN trên range-Doppler. Có ích cho ý tưởng xử lý liên tục hiệu quả; không chuyển trực tiếp gate dựa trên chuyển động trọng tâm sang CIR thiếu thông tin hình học tương ứng. Một gate cứng cũng có thể bỏ mất fall yếu trước khi mạng nhìn thấy.

### P8. Li và cộng sự (2023, online 2020): temporal segmentation

**MS-TCN++: Multi-Stage Temporal Convolutional Network for Action Segmentation.** IEEE TPAMI 45(6), 6647-6658. DOI: [10.1109/TPAMI.2020.3021756](https://doi.org/10.1109/TPAMI.2020.3021756).

[Trang tác giả](https://mmcheng.net/ms-tcn/), [PDF local](../../../docs/literature_review/Li2020_MSTCNpp_author_version.pdf). Đọc phần kiến trúc/loss và ablation trong bản tác giả. Bài về video, không phải radar. Dilated temporal convolution và refinement giúp thiết kế chuỗi nhãn; ablation cũng cảnh báo smoothing quá mạnh làm hỏng biên. Chỉ kế thừa nguyên lý và kiểm tra thực nghiệm, không mặc định sao chép mạng nhiều tầng.

### Theo dõi thêm, chưa làm nền tảng quyết định

Lin và cộng sự (2026), **Adaptive temporal convolutional network with multi-head EMA-gated attention for continuous radar-based human activity recognition**, Biomedical Signal Processing and Control 117, 109667. [DOI 10.1016/j.bspc.2026.109667](https://www.sciencedirect.com/science/article/abs/pii/S1746809426002211). Chỉ đọc preview/abstract; FMCW 77 GHz, không cùng dữ liệu. Chưa xác minh quartile trong rà soát này; không gắn nhãn Q1/Q2 hoặc lấy accuracy làm dự báo điểm ABC2027.

## 5. Đối chiếu với dữ liệu và evaluator hiện tại

Nguồn quy tắc: [README gói challenge](../../../data/README.md), [evaluator](../../../data/src/abc2027/evaluate.py). Nguồn số liệu: output Colab người dùng và báo cáo EDA/training đã lưu; chưa truy cập trực tiếp cache trên Drive.

| Vấn đề | Bằng chứng hiện tại | Hệ quả triển khai |
| --- | --- | --- |
| Đích đánh giá | Mean event F1 tại tIoU 0.1/0.3/0.5 | Chọn mô hình bằng event score, không frame accuracy |
| Fall ngắn | Trung vị evaluable train 1.82 s, val 2.00 s | Cần dự đoán biên, không đánh dấu cả clip 4-15 s |
| Mất cân bằng | Positive 1.6184% toàn train; khoảng 1.6935% frame có tính loss | Kiểm soát sampling/loss và false alarms trên toàn stream |
| Nhãn không chắc | 173/359 fall train và 52/119 val bị ignore | Không đổi ignored thành negative sạch |
| Vị trí 3 | Train 16 evaluable; val 0 evaluable | Không thể đo recall vị trí 3 trên val; không tự loại radar/vị trí này |
| Dấu vết bối cảnh | README báo pre-fall/ADL AUC 1.000; sau EMA vẫn cao | EMA không chứng minh đã loại shortcut vị trí |
| Stream ghép | Junction crossfade 0.2 s, có frame lặp quan sát được | Audit lỗi; không dùng composition làm input hoặc reset filter |
| Split | Metadata không có đường dẫn nguồn dùng chung; README mô tả khác người | Giữ split chính thức; không xem audit đường dẫn là chứng minh độc lập mọi tín hiệu/bối cảnh |

Energy baseline trong README có mean F1 0.315; logistic baseline 0.258, F1 tại tIoU 0.5 chỉ 0.014. Đây là kết quả ban tổ chức công bố trên val, không phải kết quả nhóm vừa chạy. Nó minh họa rõ rủi ro nhận ra clip có fall nhưng khoanh sai khoảng thời gian.

Evaluator ghép evaluable trước, sau đó mới loại prediction chưa match chạm vùng ignore mở rộng ±2 s. Mask trong loss không cho phép dùng ground truth để xóa prediction tại inference. Chấm với `--ignore-flagged`.

Nguồn LIARA gốc hoặc bản sao ngoài gói **bị cấm dùng cho training/inference** theo README. Đọc bài báo không vi phạm điều đó; không tải thêm recording gốc để tăng dữ liệu, không đưa checkpoint học trên nguồn bị cấm vào pipeline. Chưa có việc tải dữ liệu gốc trong lượt nghiên cứu này.

## 6. Audit bản model đã chuẩn bị

Nguồn: [training03_model_smoke.py](../../../notebooks/cells/training03_model_smoke.py). Chỉ smoke test tổng hợp local đã được ghi nhận; chưa có kết quả huấn luyện thực.

- Encoder chung cho ba radar, fusion concatenation, temporal convolution, khoảng 327,213 tham số: phù hợp làm baseline có kiểm soát, chưa chứng minh tối ưu.
- Input 400 frame = 8 s; core tính loss 200 frame = 4 s. Tuy nhiên receptive field thực qua mạng là **129 frame**: 1 + 4 từ encoder + 4×(1+2+4+8+16) từ TCN. Tương đương 2.58 s theo số frame; khoảng cách giữa frame đầu/cuối là 2.56 s. EMA cung cấp trạng thái quá khứ dài hơn trong đầu vào nhưng không tương đương learned context dài của mạng.
- Mạng noncausal nhìn tối đa 64 frame tương lai (~1.28 s), chưa tính độ trễ gom cửa sổ/compute. Không gọi đây là online zero-latency; `t_alarm` phải phản ánh thời điểm thật nếu báo cáo.
- Khi thử receptive field dài hơn phải tăng context padding/core phù hợp; chỉ tăng chiều dài input không tự tăng receptive field.
- Sampling 50% event-centered + 50% uniform đã tăng positive. Không đồng thời gán máy móc class weight ~58 từ phân bố toàn train; có thể tạo quá nhiều false alarms. Uniform không đồng nghĩa negative-only.

## 7. Kế hoạch thử nghiệm gọn, do nhóm đề xuất

Các bước dưới đây là đề xuất dựa trên tổng hợp, chưa phải kết quả hay cam kết tăng điểm.

1. **Kiểm tra đường chấm trước.** Chạy sample submission bằng evaluator chính thức, đối chiếu baseline README; kiểm tra đổi frame/s và ignore. Tiny overfit một phần train để bắt lỗi loss/nhãn/gradient. Chạy thử inference toàn val và xuất event trước một lượt train dài.
2. **Baseline đầu tiên.** Giữ EMA residual + frame difference và RMS fit train; encoder nhỏ + TCN, masked BCE, sampler hiện có. Cố định seed/ngân sách. Theo dõi event F1 từng tIoU, false alarms/hour và lỗi start/end, không chỉ loss.
3. **Ablation theo thứ tự.** Thử từng thay đổi: delta-only so với EMA+delta; receptive field ngắn/dài; rồi mới bandpass lấy cảm hứng từ 1-5 Hz. Giữ nguyên kiến trúc khi so preprocessing, ghi rõ delay/transient và causal/noncausal. Không thay năm yếu tố cùng lúc.
4. **Chốt decoder nhỏ.** Tập ứng viên threshold, hysteresis, merge gap và duration được giới hạn trước. Tuning trên val là hợp lệ nhưng đó là điểm phát triển, không phải đánh giá độc lập. Không tìm kiếm hàng nghìn cấu hình trên 67 evaluable events.
5. **Sửa theo lỗi quan sát.** Nếu false positives nhiều: khai thác hard negatives chỉ từ train, loại vùng mask khỏi negative pool. Nếu một radar lấn át: thử fusion có trọng số hoặc radar dropout. Nếu event vỡ vụn/biên lệch: thử refinement hoặc boundary head; không làm trơn mạnh mặc định.
6. **Xác nhận ứng viên cuối.** Chạy 2-3 seed cho một vài cấu hình tốt, lưu tất cả thử nghiệm cả thất bại. Giữ official held-out test cho đánh giá cuối. Không coi khác biệt rất nhỏ trên 67 event là bằng chứng chắc chắn.

Không ưu tiên lúc đầu: ViT lớn, nhiều backbone ImageNet, GAN/SMOTE trực tiếp trên CIR, pseudo-label cho toàn bộ ignored, gate năng lượng cứng hoặc ensemble hàng loạt. Đây là quyết định quản lý thời gian/rủi ro của nhóm, không phải kết luận rằng các kỹ thuật đó luôn kém.

## 8. Hướng bài báo, sau khi có kết quả

Câu hỏi có ý nghĩa hơn việc ghép thêm attention là: kết hợp đa radar và ngữ cảnh thời gian có thể định vị fall ngắn tốt đến đâu khi nhãn bất định, background chiếm đa số và stream có junction nhân tạo?

Cần ablation chứng minh vai trò từng thành phần; phân tích missed falls/false alarms/biên, chi phí tính toán, giới hạn nhãn và khả năng tổng quát hóa. Điểm cao trên stream mô phỏng của một căn phòng không chứng minh sẵn sàng triển khai cho người cao tuổi hoặc môi trường mới. Tính mới và chất lượng xuất bản chỉ đánh giá được sau đối chiếu rộng hơn và có kết quả độc lập.

## 9. Hồ sơ nguồn và tái lập

- Ba PDF LIARA vốn có trong `docs/`; hai bản tác giả bổ sung trong `docs/literature_review/`.
- Không ghi đè notebook, không thay đổi output Colab, không chạy optimizer trong lượt này.
- Số liệu công bố, output người dùng, phân tích code và đề xuất riêng đã được phân biệt trong từng mục.
- Trước khi trích dẫn vào bản thảo chính thức: kiểm tra metadata DOI lần cuối; lấy toàn văn hợp lệ của P4/P6/P7 nếu cần mô tả chi tiết; ghi rõ hệ thống/năm/category khi dùng nhãn Q1/Q2.
