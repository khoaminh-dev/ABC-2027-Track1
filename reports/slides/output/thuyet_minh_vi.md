# Thuyết minh phương pháp ABC 2027 Track 1

Bản slide cơ bản, 24 trang. Số liệu chốt ngày 27/10/2026.

## Slide 1. Phát hiện khoảng té ngã từ tín hiệu radar

Hãy hình dung ta nhận một bản ghi radar dài, trong đó có nhiều hoạt động liên tiếp. Ta chưa biết cú té xuất hiện ở đâu. Hệ thống phải vừa tìm được cú té, vừa chỉ ra thời điểm bắt đầu và kết thúc. Phương pháp hiện tại dùng CNN–TCN, thêm một nhánh đặc trưng ngữ cảnh, rồi kết hợp sáu mô hình. Điểm tốt nhất đã xác minh là 0,83204 trên validation. Đây là kết quả phát triển mô hình, chưa phải kết quả test độc lập.

Nguồn: `notebooks/baselines/04_latest_083204_train.ipynb`, `notebooks/cells/latest083_fusion_export.py`

## Slide 2. Một stream chứa những gì?

Một stream là chuỗi frame xếp theo thời gian. Mỗi frame chứa tín hiệu của ba radar, mỗi radar có 368 giá trị theo bin trễ hoặc khoảng cách. Cứ 20 mili giây có một frame mới. Các stream của bài toán được xây dựng từ các đoạn nguồn, có nhiều hoạt động và có thể có nhiều lần té. Mô hình phải đọc cả nền hoạt động thường ngày. Các bin không phải 368 hành động, cũng không thể tự quy đổi sang mét nếu thiếu thông tin hiệu chuẩn.

Nguồn: `notebooks/baselines/04_latest_083204_train.ipynb`, `notebooks/cells/training02_prepare_cache.py`

## Slide 3. Dữ liệu và nhãn tham chiếu

Ta giữ nguyên split chính thức: 13 stream train và 5 stream validation. Số lần té được chấm là 186 ở train và 67 ở validation. Các event có cờ ignore vẫn tồn tại trong dữ liệu, nhưng pipeline tốt nhất che chúng khỏi loss theo quy tắc đã định. Mô hình chỉ dự đoán té hoặc ngoài té. Chute01 đến Chute04 là nhóm con dùng phân tích lỗi, không phải bốn đầu ra phân loại của hệ thống. Tập train chỉ có khoảng 1,62 phần trăm frame positive nên bài toán mất cân bằng rõ rệt.

Nguồn: `notebooks/baselines/04_latest_083204_train.ipynb`, `notebooks/cells/training02_prepare_cache.py`

## Slide 4. Định vị sự kiện và cách tính điểm

Dự đoán có té thôi chưa đủ. Khoảng dự đoán còn phải khớp đủ tốt với khoảng tham chiếu. Temporal IoU lấy độ dài giao chia cho độ dài hợp. Trong ví dụ minh họa này, khoảng chuẩn từ 10 đến 12 giây và dự đoán từ 10,5 đến 12,5 giây cho tIoU bằng 0,6. Điểm chính lấy trung bình F1 ở ba ngưỡng 0,1, 0,3 và 0,5. F1 tổng hợp khả năng tìm đủ event và hạn chế báo giả. Ta gộp event toàn validation trước khi tính điểm.

Nguồn: `data/src/abc2027/evaluate.py`

## Slide 5. Quy trình xử lý tổng thể

Ta đi qua sáu công đoạn. Đầu tiên đọc stream. Sau đó tạo hai kênh biến đổi tín hiệu và chuẩn hóa bằng thống kê chỉ lấy từ train. Các cửa sổ tám giây đi vào nhóm mô hình, với phần bốn giây ở giữa dùng làm dự đoán chính. Nhóm context có thêm các thống kê mô tả tín hiệu trước và sau. Ta ghép xác suất theo frame, giải mã thành các khoảng event, rồi bổ sung một số ứng viên context theo quy tắc cố định. Cuối cùng xuất CSV và chấm bằng evaluator chính thức.

Nguồn: `notebooks/cells/training02_prepare_cache.py`, `notebooks/cells/training03_model_smoke.py`, `notebooks/cells/context_state_features.py`, `notebooks/cells/event_fusion_core.py`, `notebooks/cells/latest083_fusion_export.py`

## Slide 6. Tiền xử lý: hai cách nhìn chuyển động

Tín hiệu gốc có cả thành phần nền và chuyển động. EMA tạo một nền cập nhật chậm với hằng số thời gian ba giây. Lấy tín hiệu hiện tại trừ nền này tạo kênh residual. Kênh còn lại lấy frame hiện tại trừ frame liền trước, nên nhấn mạnh thay đổi nhanh. Hai kênh bổ sung nhau, không phải hai phép đo vật lý độc lập. Ta tính chúng liên tục trên cả stream rồi mới chia window, tránh tạo biên giả ở đầu từng cửa sổ. EMA giảm ảnh hưởng thành phần tĩnh, nhưng không bảo đảm xóa mọi nhiễu hay khác biệt phòng.

Nguồn: `notebooks/cells/training02_prepare_cache.py`

## Slide 7. Chuẩn hóa biên độ bằng dữ liệu train

Các radar và các kênh có thang biên độ khác nhau. RMS tạo một thước đo điển hình cho từng radar và từng kênh, tổng cộng sáu giá trị. Ta chỉ fit RMS trên train, sau đó giữ cố định cho validation và test. Phép asinh giữ dấu của tín hiệu, gần tuyến tính khi giá trị nhỏ và nén các giá trị lớn. Nhờ vậy mạng bớt bị một kênh có biên độ lớn chi phối. Đây là biến đổi thang đo, không phải một thuật toán khẳng định đã loại nhiễu.

Nguồn: `notebooks/cells/training02_prepare_cache.py`

## Slide 8. Cửa sổ 8 giây và vùng dự đoán trung tâm

Ta không đưa nguyên một stream dài vào GPU cùng lúc. Mỗi lần mạng nhìn tám giây, nhưng chỉ chịu trách nhiệm cho bốn giây ở giữa. Hai giây bên trái và bên phải cung cấp ngữ cảnh. Khi suy luận, ta trượt phần trung tâm từng bốn giây và nối các phần này theo đúng thời gian. Mỗi frame thật được giữ một lần. Ở hai mép stream, phần thiếu dùng zero padding. Với context features dùng cả tương lai, toàn pipeline hiện tại là offline, chưa phải một hệ cảnh báo causal tức thì.

Nguồn: `notebooks/cells/training03_model_smoke.py`, `notebooks/cells/training04_evaluation_pipeline.py`, `notebooks/cells/context_state_features.py`

## Slide 9. CNN trích đặc trưng cho từng radar

Có thể hiểu CNN là bộ lọc học được, tìm những cấu trúc tín hiệu hữu ích. Cùng một bộ CNN xử lý cả ba radar, thay vì học ba bộ lọc riêng. Các lớp giảm chiều range mạnh hơn chiều thời gian. Sau pooling, mỗi radar còn 32 kênh với bốn vị trí range đại diện. Ghép ba radar tạo 384 đặc trưng cho mỗi frame rồi nén xuống 96. Các đặc trưng này do mạng học, không nên diễn giải trực tiếp thành tư thế như đang đứng hay đang nằm nếu chưa có kiểm chứng.

Nguồn: `notebooks/cells/training03_model_smoke.py`

## Slide 10. TCN học diễn biến theo thời gian

Một frame riêng lẻ có thể rất giống hoạt động thường ngày. TCN nhìn chuỗi đặc trưng để học cách tín hiệu thay đổi. Dilation là khoảng cách giữa các điểm mà bộ lọc nhìn tới. Ta dùng năm mức 1, 2, 4, 8 và 16 để tổng hợp diễn biến ở nhiều khoảng thời gian. Mỗi block có hai convolution và đường cộng residual giúp tối ưu dễ hơn. Đầu cuối tạo một logit cho mỗi frame rồi sigmoid thành xác suất. Base model có 327.213 tham số, chưa tính nhánh context bổ sung.

Nguồn: `notebooks/cells/training03_model_smoke.py`

## Slide 11. Huấn luyện mô hình từ đầu

Mỗi epoch lấy 2.048 cửa sổ. Một nửa được chọn quanh các event evaluable để mạng nhìn thấy đủ positive. Nửa còn lại lấy đều theo stream-time, nên vẫn có thể chứa té. Loss chỉ tính trên core và bỏ các frame mask. Positive weight là trọng số phạt khi dự đoán sai frame té. Tăng nó không đảm bảo F1 tăng vì có thể làm nhiều báo giả hơn. Các mô hình khởi tạo ngẫu nhiên theo seed đã chốt. Train không dùng validation trong loss, nhưng validation dùng chọn checkpoint nên điểm báo cáo vẫn là development.

Nguồn: `notebooks/cells/training06_baseline_fit.py`, `notebooks/cells/ensemble_retrain_run.py`, `notebooks/cells/latest083_context_train.py`

## Slide 12. Sáu mô hình trong cấu hình cuối

Ensemble cuối có hai gia đình mô hình. Bốn mô hình cũ cùng kiến trúc nhưng khác seed hoặc positive weight. Hai mô hình context thêm nhánh đặc trưng ngữ cảnh và dùng positive weight một. Bảng ghi trọng số xác suất cuối cùng của từng thành viên. Tổng bốn mô hình cũ chiếm 75 phần trăm, hai context chiếm 25 phần trăm. Seed thay đổi khởi tạo và thứ tự lấy mẫu, không phải một tín hiệu đầu vào. Nhóm cũ có early stopping, còn context chạy 30 epoch và giữ checkpoint tốt nhất theo D08.

Nguồn: `notebooks/cells/ensemble_retrain_run.py`, `notebooks/cells/latest083_context_train.py`, `notebooks/cells/latest083_fusion_export.py`

## Slide 13. Nhánh context: 129 đặc trưng mỗi frame

Nhánh context bổ sung những phép đo do ta thiết kế, nhưng tính trực tiếp từ tín hiệu chứ không từ nhãn. Ví dụ, năng lượng nằm ở vùng range nào, phân bố tập trung hay trải rộng, radar nào ghi nhận nhiều chuyển động hơn. Ta còn so sánh trước và sau ở các khoảng một, hai và bốn giây. Điều này cung cấp thông tin diễn biến mà mô hình nhỏ có thể chưa học đủ. Tất cả scaler được fit chỉ trên train. Các feature không chứng minh một nguyên nhân vật lý cụ thể của cú té.

Nguồn: `notebooks/cells/context_state_features.py`

## Slide 14. Ghép ngữ cảnh vào CNN–TCN

Ta giữ nhánh radar đã có, đồng thời mã hóa vector 129 chiều bằng một mạng nhỏ. Mạng context giảm xuống 32 chiều, qua hai temporal block dilation một và hai, rồi chiếu lên 96 chiều cho tương thích với nhánh radar. Hai nhánh cộng ở không gian đặc trưng với một hệ số g học được, khởi tạo 0,1. Sau đó cùng đi qua TCN chính và head dự đoán. Vì vậy context bổ sung thông tin vào mô hình chứ không thay toàn bộ hệ cũ.

Nguồn: `notebooks/cells/context_state_model.py`, `notebooks/cells/context_state_features.py`

## Slide 15. Ghép xác suất của sáu mô hình

Mỗi mô hình tạo một đường xác suất theo thời gian. Ta lấy trung bình bốn đường của nhóm cũ, trung bình hai đường của nhóm context, rồi trộn hai trung bình với tỷ lệ 75/25. Đây là phối hợp mềm ở mức frame, không phải bỏ phiếu nhãn cứng. Lợi ích kỳ vọng là các mô hình bù cho sai số riêng của nhau. Tuy nhiên lấy trung bình cũng có thể làm yếu đỉnh xác suất của event chỉ một nhóm nhìn thấy. Vì thế pipeline còn có nhánh bổ sung event độc lập ở bước sau.

Nguồn: `notebooks/cells/latest083_fusion_export.py`

## Slide 16. Suy luận trên toàn bộ stream

Khi chạy thực tế, hệ thống không biết vị trí té và không dùng GT để cắt các đoạn cần xem. Nó duyệt grid cố định trên cả stream. Mỗi window trả xác suất cho core. Ghép các core theo đúng chỉ số frame tạo đường xác suất liên tục dài T. Các member phải có cùng stream, số frame và căn thời gian trước khi ensemble. Chỉ sau bước này ta mới giải mã thành event. Cách làm này bảo đảm cả nền dài giữa những lần té cũng tham gia đánh giá báo giả.

Nguồn: `notebooks/cells/training04_evaluation_pipeline.py`, `notebooks/cells/latest083_fusion_export.py`, `notebooks/cells/latest083_inference.py`

## Slide 17. Giải mã xác suất thành khoảng té

Decoder trước tiên tìm các đoạn liên thông mà xác suất đạt ngưỡng thấp. Chỉ giữ đoạn có ít nhất một điểm đạt ngưỡng cao. Sau đó gộp các đoạn gần nhau và bỏ đoạn quá ngắn. Trong triển khai offline này, đoạn có thể bắt đầu trước thời điểm chạm ngưỡng cao. E35 áp lên blend để tạo event chính, còn D08 áp lên context để tạo ứng viên bổ sung. Score ban đầu là xác suất trung bình trong event. Các ngưỡng trong bảng là cấu hình đã chốt, không tự điều chỉnh theo nhãn của một stream mới.

Nguồn: `notebooks/cells/training04_evaluation_pipeline.py`, `notebooks/cells/event_fusion_core.py`

## Slide 18. Bổ sung event từ nhánh context

Các event chính từ blend E35 tạo anchor. Ta giữ nguyên chúng, xét thêm các event context D08 theo thứ tự score. Ứng viên phải không chồng thời gian với anchor hoặc ứng viên đã nhận trước đó. Ngoài ra cả hai context member đều phải có ít nhất 20 phần trăm frame trong đoạn đạt xác suất 0,35. Cuối cùng xếp mọi anchor trước rescue bằng cách đổi thang score. Đây là score phục vụ thứ tự matching, không phải xác suất đã hiệu chuẩn. Trên validation, quy tắc này thêm ba TP và ba FP tại tIoU 0,3 so với blend E35.

Nguồn: `notebooks/cells/event_fusion_core.py`, `notebooks/cells/latest083_fusion_export.py`, `notebooks/baselines/04_latest_083204_train.ipynb`

## Slide 19. Evaluator chính thức và vùng ignored

Ta cần phân biệt mask khi train và ignore khi chấm điểm. Khi train, mask khiến frame không đóng góp vào loss. Khi chấm, evaluator ưu tiên ghép prediction với event evaluable trước, theo score giảm dần và ràng buộc một-một. Sau đó mới xét prediction chưa ghép có chồng vùng ignored mở rộng hai giây hay không. Nếu có thì prediction đó bị loại khỏi việc tính FP theo quy tắc evaluator. Những prediction chưa ghép còn lại là FP. Việc một prediction nằm gần ignored không cho phép bỏ qua bước ghép evaluable trước.

Nguồn: `data/src/abc2027/evaluate.py`, `notebooks/cells/training02_prepare_cache.py`

## Slide 20. Các mốc kết quả trên validation

Bảng này tổng hợp các mốc phát triển, không phải một ablation kiểm soát duy nhất. Sample energy chính thức đạt khoảng 0,315. Baseline CNN–TCN đạt 0,72. Chỉ đổi decoder sang D08 đã lên 0,75058. Ensemble bốn mô hình cùng decoder được chọn đạt 0,81771. Hệ cuối có context và event rescue đạt 0,83204. So với mốc 0,81771, mức tăng là khoảng 1,43 điểm phần trăm F1. Ta đã thử nhiều cấu hình trên validation nên không thể coi đây là ước lượng test hoàn toàn độc lập.

Nguồn: `reports/slides/progress_pipeline_source_2026-10-27.md`, `notebooks/baselines/04_latest_083204_train.ipynb`

## Slide 21. Đóng góp của ghép mô hình và event rescue

Đây là bảng so sánh trực tiếp các đầu ra từ sáu checkpoint trong notebook hiện tại. Context riêng tìm được 61 trong 67 cú té ở ngưỡng 0,3 nhưng có 16 báo giả. Blend E35 giảm FP xuống bốn, đồng thời bỏ sót nhiều hơn. Event rescue bổ sung một phần các event mà blend bỏ qua, đưa TP lên 55 và FP lên bảy. Chỉ số chính tăng lên 0,83204. F1 ở ngưỡng 0,5 không cao nhất trong bảng, nên cải thiện chỉ số tổng không đồng nghĩa mọi khía cạnh đều tăng.

Nguồn: `notebooks/baselines/04_latest_083204_train.ipynb`, `notebooks/cells/latest083_fusion_export.py`

## Slide 22. Những lỗi còn lại của hệ tốt nhất

Kết quả tổng chưa phản ánh đầy đủ sự khác nhau giữa các nhóm té. Ở ngưỡng 0,3, Chute04 chỉ nhận được sáu trong 14 event, thấp hơn ba nhóm còn lại. Tổng cộng vẫn còn 12 FN và bảy FP. Một phần lỗi có thể nằm ở việc không tạo được event, một phần ở biên không khớp, hoặc ở quy tắc chọn event. Những giả thuyết như thiếu tín hiệu hay ảnh hưởng tư thế vẫn cần kiểm chứng riêng. Không thể suy ra nguyên nhân vật lý chỉ từ xác suất thấp hay đồ thị hình học.

Nguồn: `reports/slides/progress_pipeline_source_2026-10-27.md`, `notebooks/cells/event_fusion_analysis.py`

## Slide 23. Phạm vi kết luận và khả năng tái lập

Điểm mạnh của quy trình là có notebook train từ đầu, có checkpoint và có bundle inference cùng các giá trị chuẩn hóa. Nhưng vẫn có giới hạn quan trọng. Validation chỉ có 67 cú té và đã tham gia nhiều vòng chọn mô hình. Do đó cần một tập test độc lập để đo khả năng tổng quát cuối cùng. Pipeline dùng ngữ cảnh tương lai nên mang tính offline. Seed và checkpoint giúp tái lập, nhưng kernel CUDA adaptive pooling hiện dùng có cảnh báo không hoàn toàn deterministic, nên chạy lại không bảo đảm giống từng bit.

Nguồn: `notebooks/baselines/04_latest_083204_train.ipynb`, `notebooks/cells/latest083_fusion_export.py`, `reports/slides/progress_pipeline_source_2026-10-27.md`

## Slide 24. Pipeline hiện tại và sản phẩm cuối

Tóm lại, ta xử lý một stream radar dài bằng các cửa sổ có ngữ cảnh, học xác suất té theo frame, ghép sáu mô hình rồi biến đường xác suất thành các event. Nhánh context và rescue giúp bổ sung một phần sự kiện còn thiếu. Sản phẩm cuối là CSV đúng các trường mà bài toán yêu cầu. Notebook 04 là bản train đầy đủ của recipe tốt nhất, còn bundle có sáu checkpoint, scaler, cấu hình decoder, inference và evaluator. Việc nạp bundle không cần train lại. Ta chưa gửi submission và chưa báo điểm test.

Nguồn: `notebooks/baselines/04_latest_083204_train.ipynb`, `notebooks/cells/latest083_fusion_export.py`
