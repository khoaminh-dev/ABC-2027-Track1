# ABC-2027-Track1

Phát hiện và định vị sự kiện té ngã trên stream UWB liên tục.

## Bản nộp supplementary

**Gói portable:** [supplementary/README.md](supplementary/README.md)  
**ZIP để nộp:** [ABC2027_Supplementary_083204.zip](releases/ABC2027_Supplementary_083204.zip)

Gói gồm code train/inference, đúng sáu checkpoint gốc, cấu hình, môi trường khóa phiên bản,
README tiếng Anh và kiểm thử. Không có dữ liệu gốc hoặc yêu cầu truy cập Drive cá nhân.

Pipeline: 4 CNN–TCN cơ bản + 2 CNN–TCN có context → blend 75/25 → E35 anchor +
D08 dual-context event rescue. Development mean event F1 tham chiếu **0,8320413436692506**
tại tIoU 0,1/0,3/0,5. Đây không phải accuracy hoặc điểm test độc lập.

Đã tái chạy từ CIR validation thật trên RTX 3050 6 GB trong môi trường riêng và khớp điểm,
event cùng các số đếm chính thức. Train lại từ đầu có thể khác số do môi trường/phép toán GPU;
không gán điểm lịch sử cho một lần train mới.

## Chọn đúng quy trình

| Mục đích | Điểm bắt đầu |
|---|---|
| Người nhận ZIP, máy mới | [README portable](supplementary/README.md) |
| Chạy lại đúng checkpoint 0,83204 | `supplementary/run.py validate` |
| Train sáu mô hình từ đầu | `supplementary/train.py` |
| Xuất CSV test đủ 5 cột | `supplementary/run.py predict` |
| Notebook portable | [supplementary/notebooks/](supplementary/notebooks/) |
| Notebook Colab nghiên cứu cũ | [notebooks/](notebooks/) — giữ nguyên output |
| Bản đồ thư mục | [PROJECT_MAP.md](PROJECT_MAP.md) |
| Biên bản đóng gói và dọn thư mục | [reports/research/supplementary_packaging_20261108.md](reports/research/supplementary_packaging_20261108.md) |

## Quy tắc bảo toàn

- `artifacts/best_083204/` giữ bundle tải từ Drive cùng manifest gốc.
- Không chỉnh lại đặc trưng, trọng số, threshold hoặc event-fusion của bản đã chốt.
- Chuẩn hóa chỉ fit train; validation dùng chọn checkpoint và đánh giá development.
- Đầu vào chứa 368 thành phần lưu trữ I/Q của 184 complex bins, không phải 368 bin khoảng cách vật lý.
- Có future context: pipeline offline/noncausal.
- Các notebook, báo cáo, slide và lịch sử thí nghiệm không bị xóa.
- File tạm trước đợt đóng gói được chuyển vào `archive/cleanup_20261108/`, có thể khôi phục.
- README dài trước đây được giữ tại `archive/cleanup_20261108/README_before_supplementary.md`.
  Một số trạng thái trong bản đó là lịch sử, không phải tình trạng hiện tại.

Dữ liệu `data/`, môi trường local, cache và các artifact thí nghiệm khác không đưa vào Git.
Repo bao gồm sáu checkpoint đã chốt trong `supplementary/checkpoints/` và một ZIP supplementary
kèm SHA-256 trong `releases/`; các file đã niêm phong được giữ nguyên byte khi clone.
ZIP supplementary được tạo theo danh sách cho phép, không bao gồm dữ liệu gốc.
Không tự động nộp bài cho ban tổ chức.
