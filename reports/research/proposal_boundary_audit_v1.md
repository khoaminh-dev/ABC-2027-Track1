# Kế hoạch audit sâu sau mốc 0,83204

Notebook mới: `notebooks/analysis/04_proposal_boundary_deep_audit.ipynb`.
Run nguồn: `ABC2027/event_fusion_experiments/20261026T044204_246985Z`.
Ngày thiết kế: 2026-10-26. Chưa có kết quả thật của audit này tại thời điểm viết.

## Mốc xuất phát

Blend E35: mean F1 .82385, TP/FP/FN .3 = 52/4/15.
Blend rescue dual moderate: .83204, TP/FP/FN .3 = 55/7/12; F1 .5 = .74419.
Chute04 .3 = 6/14; context D08 riêng 10/14 nhưng nhiều FP hơn.
Không gate thêm 8 TP +13 FP; dual moderate thêm 3 TP +3 FP. Không coi đồng thuận hai seed là hai bằng chứng độc lập.

## Mục tiêu và quy tắc

Phân biệt lỗi generation, gate, overlap, localization và matching competition.
Chỉ đọc checkpoint/probability/artifacts, published H5 và metadata BTC. Không optimizer/scaler fitting/threshold sweep.
Không sửa nguồn hoặc nhãn, không gán loại té cho FP, không dùng GT cắt feature.
Pool chẩn đoán cố định: selected + context D08 + hai member D08. Eligible theo tIoU là cơ hội hình học, không phải TP đạt được.
Mọi bảng giữ đủ event; hình chỉ minh họa có chủ đích. Không train bộ lọc bằng dữ liệu validation được xuất.

## Bảng và features

- Mỗi GT ở .1/.3/.5/.7: official match, errors tương đối theo duration, pmax trong GT riêng AUDIT_ONLY.
- Mỗi prediction: TP/FP/ignored và hình học; mọi gate decision tái lập và đối chiếu nguồn.
- Threshold transitions theo cùng GT, không lấy chênh TP tổng thay số lost match.
- Member: joint/exclusive support, Jaccard activation, onset/offset disagreement, peak lag (cảnh báo bão hòa), runs và variation.
- Tín hiệu: continuous EMA/difference từ đầu stream, saved train RMS; energy, normalized bin centroid, entropy, signed-band profile changes/variance.
- Window feature: proposal và pre/post 2s, coverage rõ ở cạnh stream. Không mặc định pre/post sạch.
- Join: vùng giữa end nguồn trước và start nguồn sau ±2s; hợp nhất exposure. Đối chứng join gần GT, join không gần GT và xa join thành vùng không chồng nhau; lưu ignored exposure.
- Không diễn giải correlation với join thành học tắt; source/dataset/ignore/GT distribution là confounders chưa được loại trừ.

## Đọc kết quả để quyết định

1. Eligible proposal bị gate loại chiếm nhiều: thử learned verifier trên OOF TRAIN.
2. Overlap thấp / TP .3 mất .5 chiếm nhiều: thử quality và boundary head riêng.
3. Không có proposal trong pool: xem representation/time-range/state progression trước khi chỉnh gate.
4. Tín hiệu tập trung biên ghép: thiết kế đối chứng trên train, không dùng join metadata làm input.

OOF sau này cần group theo nguồn và kiểm tra sự phụ thuộc; không random window split, không fit scaler trên heldout,
không early-stop bằng nhãn fold đang sinh OOF. Không đưa validation chính thức vào học.
Đây chỉ là kế hoạch tiếp theo có điều kiện; notebook audit không tự thực hiện training.

## Bằng chứng và tái lập

CPU Run all. Cần fusion run đầy đủ, context study metadata/leaderboard và published val H5.
Output Drive: `ABC2027/audit_reports/proposal_boundary_deep/<timestamp>/`.
`REPORT.md`, protocol/source/runtime versions, CSV toàn bộ, signal traces, hình, source verification, completion và SHA256.
Run thực sự hoàn tất phải có `completion.json` COMPLETE; no source mutations.
Test local bằng `python scripts/test_proposal_audit.py`, dùng dữ liệu tổng hợp để kiểm tra phần mềm, không thay kết quả thật.
Development đã dùng nhiều vòng; 0,83204 không phải test độc lập. Report không tự tuyên bố significance hoặc gain mới.
