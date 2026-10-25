# ABC-2027-Track1

Phát hiện và định vị té ngã trong stream UWB radar liên tục. Repo gồm notebook, mã nguồn thí nghiệm, kết quả phân tích và sơ đồ phương pháp. Dữ liệu và checkpoint được lưu riêng trên Google Drive.

## Bắt đầu ở đâu?

| Mục đích | Notebook | Cách chạy |
| --- | --- | --- |
| Khôi phục pipeline tốt nhất **0,81771** | [Ensemble baseline](notebooks/baselines/02_ensemble_08177_restore.ipynb) | GPU → Run all; cần bốn checkpoint cũ trên Drive; **không train lại** |
| Train baseline lịch sử **0,72000** | [Historical baseline](notebooks/baselines/01_historical_072_train.ipynb) | Phần 1–6 là baseline từ đầu; phần 7–10 là thí nghiệm hard-negative R0/D1 |
| Train và tìm cấu hình/ensemble | [CNN–TCN sweep — trước đây là main](notebooks/experiments/01_cnn_tcn_sweep.ipynb) | 12 mô hình, tìm decoder và ensemble; tốn nhiều giờ GPU |
| Kiểm tra sử dụng nhãn ignored của train | [Ignored supervision](notebooks/experiments/02_ignored_supervision.ipynb) | 4 trọng số × 2 seed, 30 epoch/run; tự resume với cấu hình không đổi |
| Khảo sát dữ liệu | [EDA](notebooks/analysis/01_eda.ipynb) | Thống kê, chất lượng tín hiệu, nhãn và mất cân bằng |
| Phân tích lỗi, ngữ cảnh và đặc trưng | [Fall error analysis](notebooks/analysis/02_fall_error_analysis.ipynb) | Audit tất cả kiểu té, tập trung các trường hợp khó; không phải notebook train |
| Xem quy trình cũ | [Legacy Run All](notebooks/archive/03_run_all_legacy.ipynb) | Chỉ tham khảo; không phải entry point được khuyến nghị |

Notebook độc lập, mở bằng Google Colab. Dữ liệu mặc định ở `/content/drive/MyDrive/ABC2027/data_abc`; sửa `DATA_ROOT` nếu cần. Một số notebook phân tích/khôi phục yêu cầu artifacts của các run trước, không chỉ dữ liệu gốc.

Output đã chạy được giữ nguyên khi sắp xếp thư mục. Không cần chạy lại thí nghiệm chỉ vì đổi tên notebook. Đường dẫn dữ liệu, checkpoint và study **trên Drive không thay đổi**.

## Baseline hiện tại

**`ensemble_35`: development mean event F1 = 0,81770833.**

- Bốn CNN–TCN: `s3407_pw1_drop0.15`, `s2027_pw1.5_drop0.15`, `s3407_pw2_drop0.15`, `s2027_pw1_drop0.15`; trọng số probability 0,25 mỗi mô hình.
- Decoder: high/low = 0,80/0,30; merge gap = 0,40 s; minimum duration = 0,20 s.
- F1 tại tIoU 0,1 / 0,3 / 0,5: **0,87500 / 0,828125 / 0,75000**.
- Tại tIoU 0,3: TP=53, FP=8, FN=14; khoảng 3,90 false alarms/giờ.
- Đây là **điểm validation development sau chọn cấu hình nhiều lần**, không phải điểm test độc lập.

Notebook khôi phục kiểm tra cấu hình, hash checkpoint, probability, CSV và evaluator, rồi inference lại CIR validation. Nếu thiếu artifacts hoặc điểm không khớp, notebook báo lỗi; không tự thay mô hình, train lại hay gán điểm tham chiếu cho một run mới.

Pipeline: ba radar × 368 range bins ở 50 Hz → EMA residual tau 3 s và sai phân frame → RMS fit chỉ trên train, asinh → shared CNN + TCN → probability theo frame → decoder event. Mỗi mô hình có 327.213 tham số. Input 8 s, core 4 s, ngữ cảnh 2 s mỗi phía: **không phải detector online nhân quả**.

Baseline lịch sử 0,72000, cùng checkpoint với D08 đạt 0,75058. Ignored-supervision là nhánh riêng, **chưa được đưa vào ensemble baseline**: trên hai seed, weight 1 gần hòa đối chứng về mean F1; weight 0,25/0,5 giảm. Hai seed chưa đủ để kết luận ý nghĩa thống kê.

## Lưu và tiếp tục trên Drive

- Baseline lịch sử: `ABC2027/baseline_reproduction/`; muốn resume, điền `last.pt` vào `BASELINE_RESUME_FROM`. Không dùng `best.pt` để khôi phục optimizer.
- Sweep: `ABC2027/training_studies/cnn_tcn_scratch_sweep_v1_<signature>/`.
- Ignored supervision: `ABC2027/training_studies/ignored_supervision_<signature>/`; Run all với cấu hình không đổi tự tiếp tục từ epoch hoàn tất.
- Ensemble khôi phục: `ABC2027/baseline_latest/<run_id>/`; bản sao checkpoint và notebook restore nằm trong run mới, không ghi đè study gốc.
- Analysis: `ABC2027/chute04_analysis/` và `ABC2027/audit_reports/`.

Validation không tham gia loss, sampling hoặc fit chuẩn hóa. Trong thí nghiệm training, validation chỉ dùng đánh giá/chọn checkpoint và cấu hình. Giữ quy tắc ignore-flagged chính thức.

## Cấu trúc repo

```text
notebooks/
  baselines/       baseline lịch sử và ensemble đã chốt
  experiments/     sweep và ignored-supervision
  analysis/        EDA và phân tích lỗi/đặc trưng
  archive/         notebook quy trình cũ
  cells/           mã Python nguồn để dựng notebook tự chứa
scripts/           builders, appenders, kiểm thử và công cụ lưu bằng chứng
reports/           bảng, log và hình EDA/training
pipeline/paper/    sơ đồ khoa học, giải thích, bản Anh/Việt và mã render
output/pdf/        báo cáo EDA do dự án tạo
```

[Sơ đồ và hướng dẫn pipeline](pipeline/paper/README.md) · [Báo cáo EDA](output/pdf/ABC2027_EDA_Report_Revised.pdf)

Dữ liệu gốc, `data/`, checkpoint, cache, ZIP, môi trường local và PDF nghiên cứu bên thứ ba không được commit. Bản sao notebook lịch sử trong `reports/` giữ local; notebook hiện hành vẫn giữ output. Một số script `archive_*`, `update_training*`, `verify_training*` phục vụ phiên notebook cũ, không phải quy trình Run all hiện tại.

## Đổi tên notebook

| Tên cũ | Đường dẫn mới |
| --- | --- |
| `notebooks/main.ipynb` | `notebooks/experiments/01_cnn_tcn_sweep.ipynb` |
| `notebooks/baseline.ipynb` | `notebooks/baselines/01_historical_072_train.ipynb` |
| `notebooks/baseline_latest.ipynb` | `notebooks/baselines/02_ensemble_08177_restore.ipynb` |
| `notebooks/ignored_supervision.ipynb` | `notebooks/experiments/02_ignored_supervision.ipynb` |
| `notebooks/chute04_analysis.ipynb` | `notebooks/analysis/02_fall_error_analysis.ipynb` |
| `notebooks/01_EDA_Colab.ipynb` | `notebooks/analysis/01_eda.ipynb` |
| `notebooks/03_RunAll_Colab.ipynb` | `notebooks/archive/03_run_all_legacy.ipynb` |

Tên cũ trong output, manifest hoặc mô tả lịch sử được giữ làm bằng chứng. Builders/test scripts hiện hành dùng đường dẫn mới; không chạy builder lên notebook có output nếu chưa sao lưu.

## Kiểm tra phát triển

Cần Python cùng PyTorch, NumPy, pandas, SciPy, matplotlib, h5py; thêm nbformat để kiểm tra schema. Đặt evaluator chính thức tại `data/src/abc2027/evaluate.py` và metadata của gói dữ liệu trong `data/` (không phân phối qua Git).

```bash
python scripts/test_repository_layout.py
python scripts/test_baseline_latest.py
python scripts/test_ignored_supervision.py
python scripts/test_baseline_hn.py
python scripts/test_chute04_analysis.py --hypotheses
```

Các bài kiểm tra dùng dữ liệu tổng hợp, kiểm tra hợp đồng/split, tính loss, hash, cache, evaluator, artifact export và resume. Chúng không thay thế đánh giá trên CIR thật hoặc xác minh điểm GPU.
