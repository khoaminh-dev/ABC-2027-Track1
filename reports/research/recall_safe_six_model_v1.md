# Recall-safe rescue — protocol v1

Ngày thiết kế: 2026-10-26. Notebook:
`notebooks/experiments/06_recall_safe_six_model_refiner.ipynb`.

Trạng thái tại lúc tạo: code/kiểm thử tổng hợp, **chưa có kết quả dữ liệu thật**.
Mục tiêu là kiểm tra một tầng rescue train-only; không thay pipeline 0,83204.

## Bằng chứng và giả thuyết

Notebook 05 đạt 0,80000 với quality + boundary so với pool control 0,70782,
nhưng thấp hơn hệ sáu model 0,83204. Quality giảm FP 36→7 đồng thời giảm TP 59→51;
Chute04 từ 9/14 trong pool xuống 3/14 sau filter. Boundary cho tín hiệu định vị tốt ở tIoU .7.

Giả thuyết: giữ anchor sáu-model bất biến rồi chỉ dùng recall-constrained refiner cho proposal
không overlap có thể cứu TP mà không lặp lại lỗi xóa anchor. Đây là giả thuyết development đã xem,
không phải blind preregistration hay bảo đảm cải thiện.

## Thiết kế khóa trước

- Nguồn train: proposal/features/targets stream-OOF của notebook 05.
- Quality ExtraTrees: positive multiplier 1/3/6; threshold 0→.7 theo danh sách cố định.
- Chọn bằng official train event F1, nhưng TP @.3 và @.5 phải ≥ceil(95% unfiltered).
- Boundary Ridge alpha 30, clip ±1 s, grid 50 Hz.
- Nested benefit ExtraTrees: outer-held score; inner-held boundary gain làm nhãn train.
- Benefit threshold: disabled/.10/.05/.02/.00/-.02; TP train @.3/.5 không được thấp hơn quality-only.
- Final quality/boundary/benefit model fit toàn bộ OOF sau khi chọn; serialize/check replay.
- Validation chỉ được đọc sau `frozen_refiner.json`.

Deployment experiment dùng old mean (4 member), context mean (2 member), blend 75/25.
Proposal pool = old E35 + context D08 + blend E35, exact dedup. Anchor là toàn bộ CSV của
`blend_rescue_dual_moderate` đạt 0,83204. Mọi anchor được giữ, re-rank >.5 theo thứ tự cũ;
rescue <.49. Reject mọi positive overlap với anchor; rescue–rescue NMS tIoU>.30.
Boundary chỉ đổi rescue đã qua quality và predicted benefit; rollback nếu đụng anchor hoặc <.2 s.

So bốn arm cố định: anchor; anchor + all rescue; anchor + recall-safe;
anchor + recall-safe + boundary. Assert mọi GT anchor TP vẫn TP tại .1/.3/.5/.7.
Không tự promote dù điểm development tăng. Lưu mọi kết quả âm và post-hoc subtype/stream.

## Chống leakage và giới hạn

Không dùng validation loss/target/scaler/threshold; không dùng fall type, source/dataset,
stream identity hay absolute timestamp làm X. Ignored giữ semantics evaluator hiện tại.
Tuy nhiên stream OOF có source paths lặp (89/85/81) và không phải source-disjoint.
Meta selection trên cùng train OOF không phải nested CV estimate. OOF hai-model sang sáu-model
có distribution shift. Chỉ một seed, 186/67 event; validation đã dùng nhiều vòng nghiên cứu.
Không có test độc lập. Offline/noncausal; không gọi start offset là online latency.

## Tái lập

CPU → Run all. Nguồn Drive mặc định: OOF run `stream_oof_refiner_5ec9f0b34220f81d7421`
và event-fusion run `20261026T044204_246985Z`. Sửa hai path đầu nếu di chuyển.
Output mới, protocol trước fit, notebook backup, model/hash, toàn bộ candidate/decision/report.
Builder: `scripts/build_recall_safe_refiner.py`; tests: `scripts/test_recall_safe_refiner.py`.
