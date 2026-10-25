# Sơ đồ pipeline hoàn chỉnh — dữ liệu thật, bản tiếng Anh và tiếng Việt

Xem [trang mở nhanh](../README.md). Hình hiện tại ở `../figures/`, hình tín hiệu ở `../examples/`, dữ liệu trích ở `../data/`, mã dựng ở `../src/`. Tên tệp nhắc bên dưới được hiểu theo các thư mục này; hình/caption phiên bản trước được lưu riêng trong `../archive/`.

## Dữ liệu và bằng chứng thật

Ba heatmap đầu vào lấy trực tiếp `abs(CIR)` trong `data/streams/val/stream_02.h5`, cửa sổ 1299.84–1307.84 s, ba radar 29171/29444/30722. Trục ngang là thời gian, trục dọc là range. Dùng chung thang màu log với giới hạn P1–P99,5 của cả ba radar **chỉ để hiển thị**, giúp thấy tín hiệu yếu và tránh nền gần như đen. Không sửa dữ liệu hay đầu vào mô hình; đây không phải phép log trong pipeline huấn luyện. Đây là độ lớn CIR gốc, không phải SNR.

Ô audit dùng **toàn bộ ảnh gốc không chỉnh sửa** `reports/training/2026-10-21/error_audit_case04_original.png`, tương ứng Chute04, GT 1302.84–1304.84 s. Đây là kết quả baseline lịch sử epoch 12, high/low .35/.20, gap/min .20/.20 s, mean F1 .720; **không phải suy luận mới, không phải D08, không phải kết quả sweep hiện tại**. Không số hóa lại đường xác suất, không vẽ thêm xác suất hay event giả. Chú thích gốc của audit được giữ nguyên trong cả hai bản ngôn ngữ.

Tệp `real_example_manifest.json` ghi nguồn dữ liệu, mốc thời gian và checksum. `complete_pipeline_verification.json` ghi thêm hash của NPZ và ảnh audit. Hình phối cảnh feature map vẫn là minh họa kiến trúc; số chiều tensor là chính xác.

## Cách đọc

Đọc ba dải suy luận từ trái sang phải, từ trên xuống dưới. Cặp ký hiệu A nối cuối dải 1 với đầu dải 2; cặp B nối cuối dải 2 với đầu dải 3. Đây là cùng một luồng, không phải nhánh thêm hay phép xử lý.

1. **Tín hiệu và cửa sổ:** ba heatmap CIR minh họa → tách nhánh EMA residual / frame difference → xếp hai kênh → RMS chỉ fit trên TRAIN → asinh → cửa sổ 400 frame. Stride 200 là đường suy luận; cửa sổ train được lấy mẫu theo quy trình huấn luyện.
2. **Mạng học:** ba đường radar riêng, cùng encoder θ → 128 đặc trưng mỗi radar → concatenate theo thứ tự 29171, 29444, 30722 → 384 đặc trưng → Conv1D 1×1 và GELU → năm residual block với dilation 1, 2, 4, 8, 16. Nhánh identity và nút cộng được vẽ trong từng block.
3. **Từ frame đến sự kiện:** LayerNorm → Conv1D 1×1 → sigmoid → giữ core 200 giữa cửa sổ → ghép core trên trục thời gian → decoder đúng thứ tự low runs, high support, merge gaps, minimum duration → khoảng té và confidence.

Các ô E và R phía dưới chỉ phóng chi tiết encoder và residual block; không thêm stage vào mạng. Ô T là đồ thị huấn luyện riêng: nhãn/mask và dự đoán đưa vào BCE, rồi AdamW cập nhật θ. Nhãn và metadata nguồn không phải input của suy luận.

## Quy ước hình

- Chồng mặt phẳng: tensor hoặc feature map; không phải số lớp tùy ý. Chiều hình chỉ minh họa, kích thước số là chính xác.
- Màu xanh dương/cam/xanh lá ở encoder: convolution feature maps / GELU riêng / adaptive average pooling.
- Hình chữ nhật: phép toán; ký hiệu ∥: concatenate; vòng tròn +: cộng residual.
- Mũi tên liền: phụ thuộc dữ liệu. Nét đứt tím: dùng chung trọng số hoặc cập nhật tham số. Mũi tên xanh nhạt trong hình ghép core chỉ ánh xạ vị trí thời gian.
- Heatmap là CIR thật; đường xác suất và thanh GT/dự đoán nằm trong ảnh audit gốc lịch sử. Các chồng mặt phẳng và sơ đồ ghép core là hình minh họa cấu trúc, không phải giá trị activation đo được.

## Những điểm khoa học cần giữ

- EMA/difference được tính trên stream liên tục, giữ state qua I/O chunk và reset tại ranh giới stream.
- RMS chỉ fit trên training. Thời gian vẫn là 400 qua encoder, fusion và TCN; không có pooling/dropout xen giữa ba Conv2D–GELU.
- Không lấy trung bình radar. Mỗi radar tạo 32 × 4 = 128 đặc trưng/frame; concatenation giữ thứ tự radar vật lý.
- Mô hình noncausal. Vùng nhìn tích chập 129 feature frame ≈ 2.58 s; EMA còn giữ lịch sử raw signal trước đó.
- Sigmoid trước crop; chỉ ghép core hợp lệ, không trung bình overlap; decoder chạy trên xác suất toàn stream.
- Decoder giữ run vượt low nếu có điểm vượt high, rồi merge gap, rồi lọc duration. Confidence là trung bình xác suất trên khoảng cuối, kể cả gap được merge.
- Ensemble nếu được chọn: trung bình xác suất toàn stream trước decoder, không trung bình trọng số. Không khẳng định cấu hình thắng của sweep chưa hoàn tất.
- Validation dùng cho model selection là development data, không phải test độc lập.

## Suggested English caption

Graphical overview of continuous multi-radar fall localization. (1) Genuine CIR excerpts from validation stream_02 branch into EMA residual and frame-difference features, which are stacked, scaled using training-fitted RMS, transformed by asinh and windowed. The common 99.5th-percentile color clipping is for display only. (2) Three parallel radar paths use the same range encoder; fixed-order concatenation and learned feature fusion precede five residual temporal blocks. (3) The frame head produces probabilities; valid central cores are stitched before hysteresis, gap merging and duration filtering yield scored intervals. The complete archived Chute04 audit image is reproduced unchanged as historical evidence, not newly executed inference or a current-sweep result. A and B denote flow continuation. E and R expand the encoder and residual block, while T shows the separate training graph. Tensor dimensions omit batch; feature-plane geometry is schematic. The model is noncausal. Optional ensemble probabilities are averaged before decoding.

## Files and verification

- `fig00_complete_pipeline.svg`: editable vector master, 18 × 16 inches, including reference and training details.
- `fig00_complete_pipeline.png`: 4680 × 4160 px export.
- `fig00_main_flow.svg` and `fig00_main_flow.png`: same-scale main inference diagram without lower insets; PNG is 4680 × 2893 px.
- `fig00_complete_pipeline_vi.svg` / `.png` và `fig00_main_flow_vi.svg` / `.png`: bản dịch đầy đủ nhãn tiếng Việt; giữ tên phép toán kỹ thuật và nhãn ảnh audit gốc.
- `pipeline_vietnamese.py`: bảng nhãn song ngữ dùng chung cho hình chính và inset encoder.
- `render_complete_pipeline.py`: loads the actual model classes and verifies all stage shapes, parameter count and stable model source during rendering; it does not write the notebook.
- `complete_graphic.py`: graphical renderer and text-boundary checks.
- `complete_pipeline_verification.json`: source hash and verified forward shapes.

No training is performed and the notebook is not modified. Adapt final size and typography to the journal; the complete figure is intentionally large so it can be inspected at full resolution or split into its main diagram and reference details.
