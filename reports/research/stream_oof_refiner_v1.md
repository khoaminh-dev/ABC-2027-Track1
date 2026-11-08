# Stream-OOF proposal refinement — thí nghiệm tiếp theo

Ngày thiết kế: 2026-10-26. Trạng thái: **code + kiểm thử tổng hợp**, chưa có kết quả GPU dữ liệu thật.

Notebook: `notebooks/experiments/05_stream_oof_proposal_refiner.ipynb`.
Builder: `scripts/build_oof_refiner.py`. Tests: `scripts/test_oof_refiner.py`.

## Bằng chứng dẫn đến giả thuyết

- Event rescue sáu mô hình từng đạt development mean event F1 khoảng 0,83204.
- Audit pool completion thêm 70 interval độc nhất từ old E35; đây không phải 70 lần té mới.
- Một số event được old model nhận ra nhưng mất khi blend; một số TP @0,3 thành FN @0,5 do định vị.
- Các đặc trưng của vài ca chọn thủ công chưa đủ căn cứ để đặt threshold theo lỗi validation.

Giả thuyết: pool đủ nguồn + quality filter học trên train và điều chỉnh biên có thể tốt hơn rule rescue cố định.
Không hứa tăng điểm. Không mở sweep theo từng GT validation.

## Phạm vi bản pilot

Đây **không phải** nâng cấp trực tiếp đầy đủ sáu mô hình lịch sử. Để giới hạn chi phí,
dùng một old CNN–TCN và một context CNN–TCN, cùng seed 2027, cùng last epoch 20.
Đối chứng chính dùng cùng hai mô hình/cùng pool. Mốc sáu-model chỉ là tham chiếu bổ sung.

3 fold theo stream train, seed 2027; mỗi fold train 2 mô hình từ đầu trên các stream còn lại.
Không dùng validation hay held fold để chọn epoch. Toàn bộ held stream được inference rồi decode.
Sau đó train 2 mô hình full-train với cùng cấu hình. Tổng 8 × 20 × 256 = 40.960 update.
RMS của neural input và scaler context đều fit riêng trên fit streams của từng fold.
Base EMA/delta cache label-free có thể chia sẻ, không chia sẻ scaler học trên held data.

### Giới hạn OOF cần công bố

Đường dẫn nguồn lặp trong train. Với phép chia hiện tại, audit metadata local thấy lần lượt
89 / 85 / 81 đường dẫn dùng chung giữa fit và held fold. Notebook tính lại và lưu bảng thực tế.
Đây là **stream-out-of-fold, không source-disjoint**. Fold model không được train trên held stream,
nhưng có thể đã gặp cùng nguồn ở stream khác. Không khẳng định OOF loại hoàn toàn ghi nhớ nguồn.
Không xem chỉ số fit refiner là generalization/CV score; bản này không chạy nested/meta CV.
Nếu pilot có tín hiệu tốt, cần thiết kế source-disjoint/purged folds trước khi diễn giải mạnh hơn.

## Proposal và học tầng sau

- Pool: old E35, context D08, blend 75/25 E35; dedup cùng interval frame, giữ các bit nguồn.
- Input: duration, provenance, thống kê probability trong/trước/sau proposal, disagreement,
  joint support, thống kê nhóm descriptor CIR liên tục. Không absolute start/time, stream identity,
  subtype, source/dataset, điểm nối hoặc GT làm feature.
- Quality label: trung bình `max_tIoU >= .1/.3/.5` với evaluable GT của train.
  Đây là soft localization target, **không phải** TP chính thức theo matching one-to-one.
- Evaluable overlap ưu tiên. Proposal chỉ trúng ignored ±2 s không có evaluable overlap bị loại
  khỏi fit; không coi mọi ignored là negative hoặc mở thêm giám sát ignored.
- Các proposal cùng GT được giảm trọng số theo số proposal, tránh một event được nhân trọng số nhiều lần.
- Quality regressor: ExtraTrees 200 trees, depth 6, min leaf 8, max_features .8, seed 2027.
  `n_jobs=1` giữ thứ tự cộng khi predict để replay khớp chính xác.
- Boundary: StandardScaler + Ridge alpha 30, học trên proposal IoU ≥ .3; target start/end residual
  giới hạn ±1 s, inference cũng clip ±1 s. Làm tròn grid 50 Hz, clamp stream; rollback nếu interval <.2 s.
- Không thay proposal bằng GT-shaped windows. Không fit model/scaler/threshold bằng val.

## Đối chứng chốt trước

| Arm | Quality filtering/ranking | Boundary correction | NMS |
| --- | --- | --- | --- |
| pool_control | score model gốc | Không | IoU .30 |
| quality_only | quality ≥ .45 | Không | IoU .30 |
| boundary_only | score model gốc | Có | IoU .30 |
| quality_boundary | quality ≥ .45 | Có | IoU .30 |

Thêm fresh old E35, fresh context D08, fresh blend E35. Nếu artifact lịch sử tồn tại,
checksum và replay CSV qua evaluator trước khi đưa điểm vào bảng tham chiếu.
Score quality dùng xếp hạng, không diễn giải như probability TP đã calibration.
NMS có thể loại hai lần té gần nhau; không bảo đảm bảo toàn recall, cần xem bảng gained/lost/matching.

## Đánh giá và kết luận

Metric BTC: mean event F1 @tIoU .1/.3/.5, ignore_flagged=True, evaluator trong data release.
So nhánh refiner với pool_control và các fresh native controls, sau đó mới so hệ historical khác ngân sách.
Lưu CSV, full reports, per-stream, recall subtype, từng quyết định proposal và full GT matching.
Không tự promote winner, không sửa baseline, không gửi submission.
Development đã dùng nhiều lần; không gọi đây là test độc lập hay chứng minh ý nghĩa thống kê.
Mô hình có ngữ cảnh tương lai, không phải online causal; start error không phải alarm latency.

Các hạn chế khác: một seed, ít GT, boundary Ridge có thể quá đơn giản, shift clip có thể bỏ sót
hiệu chỉnh lớn, fit folds ít dữ liệu hơn full-train gây distribution shift, quality model chưa xử lý
one-to-one competition trực tiếp. Giữ mọi kết quả âm; không chữa hậu nghiệm bằng threshold subtype.

## Vận hành

GPU → Run all; dự trù vài giờ T4 gồm cache/Drive I/O, không cam kết thời gian cứng.
Drive: `ABC2027/training_studies/stream_oof_refiner_<signature>/`.
Persist last.pt mỗi epoch với optimizer/RNG/config/fingerprint; probabilities, descriptor cache,
refiner, source, protocol, RUN_ALL_BACKUP.ipynb, REPORT.md và checksum.
Ngắt runtime: Run all lại cùng notebook/config. Epoch dở chạy lại, epoch hoàn tất không train lại.
Không chạy hai runtime ghi cùng study. Bundle này là thí nghiệm, chưa có inference raw-H5 test đóng gói.

## Kiểm thử local

Kiểm thử tổng hợp chạy kiến trúc thật trên CPU với stream nhỏ: train hai nhánh, coverage toàn frame,
resume completed và interrupted, fold RMS/scaler, evaluator synthetic contracts, dedup/feature schema,
train-only target guard, ignored precedence, empty proposal, bốn ablation, serialize/replay,
full reporting, historical reference verification, notebook backup round-trip, bảo toàn notebook cũ.
Các tests này không thay thế training/evaluation thật trên Colab; chưa công bố điểm mới.
