# Pipeline cho bài báo

## Mở nhanh

| Bản | Luồng chính dễ đọc | Đầy đủ chi tiết | Vector chỉnh sửa |
|---|---|---|---|
| Tiếng Việt | [PNG](figures/fig00_main_flow_vi.png) | [PNG](figures/fig00_complete_pipeline_vi.png) | [SVG](figures/fig00_complete_pipeline_vi.svg) |
| English | [PNG](figures/fig00_main_flow.png) | [PNG](figures/fig00_complete_pipeline.png) | [SVG](figures/fig00_complete_pipeline.svg) |

[Hướng dẫn đọc và caption](docs/complete_pipeline_guide.md) · [Tín hiệu thật trước/sau tiền xử lý](examples/real_signal_example_vi.png)

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `figures/` | Pipeline hiện tại, Việt/Anh, đầy đủ/luồng chính, PNG/SVG |
| `examples/` | Hình tín hiệu thật ở kích thước dễ đọc |
| `data/` | Đoạn CIR đã trích và thông tin nguồn/checksum |
| `src/` | Mã dựng hình, bản dịch và script trích dữ liệu |
| `docs/` | Hướng dẫn, caption và kết quả kiểm chứng |
| `archive/` | Các hình phiên bản trước và caption cũ; giữ để tham khảo |

## Dựng lại

Chạy từ thư mục gốc dự án `ABC2027`:

```powershell
python -B pipeline/paper/src/render_complete_pipeline.py
```

Chỉ khi cần trích lại dữ liệu minh họa:

```powershell
python -B pipeline/paper/src/prepare_real_example.py
python -B pipeline/paper/src/render_complete_pipeline.py
```

Các script không huấn luyện và không sửa notebook. Cần dữ liệu gốc trong `data/`, notebook hiện tại và ảnh audit gốc trong `reports/` của dự án. Hình đầu vào dùng CIR thật; đầu ra minh họa là ảnh audit lịch sử được giữ nguyên, không phải suy luận mới.

Đã sắp xếp lại 28 tệp, kiểm tra SHA256 khi di chuyển. Không xóa hình, dữ liệu hay mã nguồn; các bản trước nằm trong `archive/`. Liên kết trong các tin nhắn cũ có thể không còn đúng đường dẫn — dùng các liên kết trên đây.
