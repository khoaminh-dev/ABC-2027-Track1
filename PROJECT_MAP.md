# Bản đồ project sau đóng gói supplementary

| Thư mục | Vai trò | Có trong ZIP nộp? |
|---|---|---|
| `supplementary/` | Code portable, hướng dẫn, config, kiểm thử và bundle được chọn | Có, theo allowlist |
| `releases/` | ZIP nộp, checksum và thư mục kiểm chứng giải nén | Chỉ ZIP là file nộp |
| `artifacts/` | ZIP tải Drive và bundle gốc bất biến | Bundle được sao vào supplementary |
| `notebooks/` | Notebook nghiên cứu đã chạy; cells là nguồn lịch sử | Không nén cả thư mục |
| `scripts/` | Builder/test/audit nghiên cứu và công cụ đóng gói | Không cần cho người nhận ZIP |
| `reports/` | Nhật ký, bằng chứng, phân tích lỗi và slide | Chỉ báo cáo kiểm chứng nhỏ được chọn |
| `paper/` | Bản thảo khoa học, bảng và bằng chứng trích xuất | Không |
| `pipeline/` | Hình pipeline, nguồn vẽ, minh họa | Không |
| `output/` | Báo cáo PDF và sản phẩm trình bày | Không |
| `data/` | Gói dữ liệu chính thức local; không thay đổi | Không |
| `docs/` | Tài liệu tham khảo bên thứ ba | Không |
| `tmp/` | Nơi tạo file tạm mới; bản cũ đã archive | Không |
| `archive/cleanup_20261108/` | File tạm và README cũ, khôi phục được | Không |
| `.venv-supplementary/` | Môi trường thực thi/kiểm thử riêng | Không |

Không dời notebook/cell/script nghiên cứu đang tham chiếu lẫn nhau chỉ để đổi tên cho đẹp:
giữ liên kết và output lịch sử, tách một gói nộp sạch có entry point duy nhất.
Không xóa dữ liệu, checkpoint gốc, bản thảo hoặc slide.
