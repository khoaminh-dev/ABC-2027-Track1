# Old-pool completion và evidence review

Notebook: `notebooks/analysis/05_old_pool_completion_evidence.ipynb`.
Ngày thiết kế: 2026-10-26. Chưa có kết quả dữ liệu thật của bước mới.

## Vì sao cần

Audit sâu đã hoàn tất tại `proposal_boundary_deep/20261026T072659_773314Z`.
Trong 12 FN @.3: 5 eligible context bị gate loại, 1 bị overlap chặn, 4 overlap thấp và 2 no_pool_overlap.
Ở .5: 3 gate, 2 overlap, 12 overlap thấp, 2 không overlap. Đây là phân loại theo pool cụ thể, không phải lỗi vật lý.
Pool trước gồm selected, anchor blend, context mean D08 và hai context member D08, chưa có old E35 riêng.
Ví dụ val_01_0120 có old activation rõ nhưng blend giảm thấp; không được diễn giải no_pool_overlap thành mọi model không nhận ra.

## Thiết kế cố định

Thêm đúng old E35 từ run fusion đã xác minh; không grid decoder mới. Giữ provenance theo interval, deduplicate exact bounds.
So cơ hội tIoU trước/sau trên cùng GT, giữ bảng mọi edge và các proposal đủ tIoU với nhiều GT.
So old official matches với selected official matches; không cộng kết quả hai hệ thành điểm ensemble.
Ghi mọi overlap giữa pool và selected, không thực hiện GT-guided replacement. Giữ điểm .83204 và winner cũ.
Tính đặc trưng interval old từ probability và trace thật đã lưu; không reset EMA hoặc inference lại.
Hiển thị đầy đủ bảng nguồn về joins/exposure/ignore, .3→.5, member theo loại, feature median/IQR.

## Giới hạn

GT dùng audit, không tạo threshold, selector, classifier hoặc submission mới.
Eligible từng GT không phải achievable TP vì một-một và score-order competition. Không oracle F1.
Feature descriptive không phải bằng chứng generalization; nguồn labels trên bảng là context standalone, không selected status.
Join gross exposure chứa ignored time; tương quan với join không chứng minh học tắt.
Val được dùng nhiều lần, mẫu nhỏ và phụ thuộc theo stream; không test độc lập.

## Tái lập

CPU Run all. Cần fusion run `20261026T044204_246985Z`, deep audit run nêu trên, context study metadata và published val H5.
Output mới `ABC2027/audit_reports/old_pool_completion/<UTC>/`, REPORT.md/protocol/source/CSV/images/manifest.
Không sửa nguồn hay notebook đã chạy. Kiểm thử tổng hợp: `python scripts/test_pool_completion.py`.
Sau đó mới thiết kế OOF TRAIN với group source, scaler và checkpoint selection đúng fold; không OOF training trong notebook này.
