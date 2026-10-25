# Tư liệu EDA ngày 2026-10-21

Nguồn là output/ảnh người dùng gửi sau khi chạy Google Colab. Ngày ghi nhận theo Asia/Saigon; không có giờ chạy chính xác. Không gán các output này cho một lượt chạy trực tiếp của trợ lý trên Colab.

## Tệp lưu trữ

- `setup_initial_missing_streams.txt`: lần chạy đầu có lỗi không thấy HDF5, trước khi giải nén/đổi tên folder. Xuống dòng được chuẩn hóa từ bản dán.
- `setup_zip_extraction_output.txt`: output giải nén ZIP vào Drive, trước khi người dùng đổi tên folder thành `data_abc`.
- `cell01_colab_output.txt`: lần chạy Cell 1 thành công sau khi đổi tên folder.
- `cell02_colab_output.txt`: output Cell 2 do người dùng gửi. Bảng được chuẩn hóa thành tab-delimited text, lặp lại chỉ mục cho từng hàng; giữ nguyên số liệu đã hiển thị, không dựng lại độ chính xác không có trong bản dán.
- `cell02_plots_original.png`: ảnh người dùng đính kèm, sao chép nguyên byte từ attachment. Không phải hình tái tạo từ local.
- `cell02_analysis.md`: nhận xét của trợ lý; tách quan sát, ví dụ minh họa, giới hạn và đề xuất thí nghiệm.
- `cell03_colab_output.txt`: hai bảng Cell 3 người dùng dán, giữ số liệu đã làm tròn; hai placeholder `svg` không phải hình nhận được. Chưa nhận dòng báo hoàn tất/lưu file.
- `cell03_analysis.md`: phân tích riêng dựa trên bảng; chưa phân tích hình hay kết luận đại diện toàn tập.
- `cell03_01_train_01_0055.png` đến `cell03_05_train_03_0091.png`: 5 attachment Cell 3 nhận sau bảng, sao chép nguyên byte; đã bổ sung nhận xét hình vào `cell03_analysis.md`. Không xác nhận đây là file savefig gốc từ Drive hay ảnh clipboard.
- `archive_manifest.json`: nguồn và SHA-256 của tư liệu, hash source code của các cell tại lúc nhập output.
- `cell04_colab_output.txt`: attachment văn bản Cell 4 được giữ nguyên byte; có đủ bảng 18 stream, 54 stream-radar và thông báo hoàn tất.
- `cell04_plot_original.png`: attachment PNG Cell 4 được giữ nguyên byte và nhúng vào notebook.
- `cell04_analysis.md`: nhận xét riêng về tính toàn vẹn, frame lặp, biên độ và các giới hạn diễn giải; không đưa vào notebook.
- `cell05_colab_output.txt`: attachment văn bản Cell 5 nguyên byte, gồm 5 bảng và tổng kết; đây là bản dán số hiển thị, chưa có CSV/settings gốc.
- `cell05_plot_original.png`: attachment PNG Cell 5 nguyên byte, nhúng vào notebook cùng output.
- `cell05_analysis.md`: nhận xét riêng về chuỗi lặp ngắn/dài và các phép so sánh junction; không đưa diễn giải dài vào notebook.
- `cell06_colab_output.txt`: ba bảng và thông báo kết thúc người dùng dán trực tiếp; chuẩn hóa khoảng trắng/tab, giữ nguyên số đã làm tròn và chuỗi bị cắt, chưa có CSV/settings gốc.
- `cell06_01_long_repeat.png`, `cell06_02_junction_29171.png`, `cell06_03_junction_30722.png`: ba PNG attachment nguyên byte, sắp theo case (thứ tự nhận là 03, 01, 02), nhúng vào output Cell 6.
- `cell06_analysis.md`: phân tích riêng ba ví dụ chủ đích; tách quan sát, suy luận, giới hạn đối chứng và đề xuất EDA tiếp theo; không đưa vào notebook.
- `cell07_colab_output.txt`: attachment văn bản nguyên byte, đủ bảng phân bố fall/ADL, độ phủ nhãn và source reuse; giữ số đã làm tròn.
- `cell07_window_distributions_original.png`: PNG đầu tiên của Cell 7 nguyên byte và nhúng vào notebook.
- `cell07_fall_position_distributions_original.png`: PNG thứ hai người dùng gửi bổ sung, nguyên byte và nhúng sau hình đầu; đã nhận đủ hai hình, chưa có CSV/settings/ipynb gốc.
- `cell07_analysis.md`: phân tích riêng về phản ứng theo radar/vị trí, junction, nhãn ignored, độ phủ cửa sổ và giới hạn source-balanced; chưa viết Cell 8.
- `cell08_colab_output.txt`: ba bảng người dùng dán trực tiếp, chuẩn hóa tab/chỉ mục, giữ số đã làm tròn.
- `cell08_imbalance_overview_original.png`, `cell08_fall_timeline_original.png`: hai PNG Colab được gửi sau khi chạy Cell 8, giữ nguyên byte; tách biệt với preview local lượt trước.
- `cell08_analysis.md`: phân tích riêng mất cân bằng thời gian/vị trí/loại té và cách đọc timeline; không đưa vào notebook.
- `notebook_before_output_import.ipynb`: bản sao notebook trước khi đưa output và nhận xét vào.

Notebook local `notebooks/01_EDA_Colab.ipynb` giữ text output và ảnh gốc. Theo yêu cầu tiếp theo của người dùng, Markdown nhận xét dài đã được bỏ khỏi notebook; nhận xét vẫn lưu riêng trong `cell02_analysis.md`. `execution_count` giữ null vì không biết số thứ tự thực thi trên Colab. Metadata đánh dấu `user_provided_colab_capture`; đây không phải một notebook do kernel local chạy lại và ghi output.

Ảnh được nhúng trong notebook để vẫn xem được nếu notebook được sao chép riêng. Tư liệu độc lập trong thư mục này được giữ để đối chiếu nguồn. Chưa thay đổi notebook đang mở trên Google Colab hay upload các tệp lưu trữ lên Drive.

Từ đây, mỗi lượt output/ảnh mới do người dùng gửi sẽ được lưu theo cell/lần chạy, giữ lại lịch sử cũ và lưu nhận xét riêng trước khi viết cell phân tích tiếp theo. Không tự chèn các nhận xét dài vào notebook. Nếu chỉ nhận bản dán hoặc screenshot, hồ sơ sẽ ghi rõ giới hạn đó; để có HTML, giá trị chưa làm tròn và thông tin thực thi đầy đủ cần bản `.ipynb` gốc từ Colab.
