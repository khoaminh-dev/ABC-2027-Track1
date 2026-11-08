# Nhật ký nghiên cứu: Event-level context rescue v1

Ngày thiết kế: 2026-10-26. Trạng thái: **đã thiết kế, chưa có kết quả dữ liệu thật của thí nghiệm này**.
Notebook: `notebooks/experiments/04_event_level_fusion.ipynb`.
Mọi số liệu mới phải lấy từ `REPORT.md` và manifest của lần chạy trên Drive, không điền điểm dự đoán vào báo cáo.

## 1. Vấn đề và tiêu chí

Phát hiện các khoảng té ngã trong stream UWB liên tục, không phải phân loại clip đã cắt sẵn.
Ba radar [29171,29444,30722], 368 range bins, 50 Hz. Train 13 streams, 186 evaluable + 173 ignored;
validation 5 streams, 67 evaluable + 52 ignored. Giữ split chính thức.
Mean event F1 là trung bình F1 gộp toàn bộ event tại tIoU .1/.3/.5, **không trung bình F1 từng stream**.
Tie-break: median absolute start error @.3, rồi false alarms/hour. Matching score-descending, một-một theo stream;
evaluable được ưu tiên, sau đó unmatched prediction chồng ignore ±2s mới bị loại khỏi chấm.
`ignore_flagged=True` bao gồm ignore, quality thấp và needs_review.

Nguồn tiêu chí là evaluator và README release BTC trong repo, không phải protocol clip-classification của bài báo khác.
Không so F1 này với số accuracy 99.x% trên clip như cùng một thước đo.

## 2. Lược sử có bằng chứng (không phải kết quả thí nghiệm mới)

| Nhánh đã chạy | Development mean event F1 | Ghi chú |
| --- | ---: | --- |
| CNN–TCN lịch sử, epoch 12, decoder gốc | .72000 | 327.213 tham số; input 8s, core 4s |
| Cùng weights, D08 | .75058 | high .35, low .20, merge .20s, min .60s |
| Dilation x2 + baseline 50/50, D08 | .75524 | Tăng nhỏ; không giải quyết chắc chắn Chute04 |
| Radar permutation đơn / ensemble 50/50 | .66667 / .71368 | Nhánh âm theo objective chung, dù một số Chute04 được cứu |
| Sweep CNN–TCN, ensemble_35 + E35 | .81770833 | 4 member, weights đều .25; có chọn trên development |
| Ignored supervision weight .25/.5 | Giảm trung bình 2.56/2.90 pp | Hai seed, không đưa vào ensemble tốt nhất |
| Ignored supervision weight 1 | +.03202 pp trung bình | Gần hòa, chưa bằng chứng cải thiện vững |
| Context mean + D08 | .81944444 | 61 TP /16 FP /6 FN @.3; Chute04 10/14 |
| .75 old + .25 context + E35 | khoảng .82385 | 52 TP /4 FP /15 FN @.3; Chute04 4/14 |

Nhánh retrain bốn member đã tái lập metric .817708333; không khẳng định weights trùng bit.
Audit mới nhất: `notebooks/analysis/03_ensemble_context_error_audit.ipynb`.
Study nguồn: `/content/drive/MyDrive/ABC2027/training_studies/context_state_27d7d2cfc24d83e87dfa`.
Audit Drive: `/content/drive/MyDrive/ABC2027/audit_reports/ensemble_context_comparison/20261026T025912_451788Z`.
Các giá trị trên là lịch sử development; notebook sẽ xác nhận lại artifacts của ba control trước khi thử fusion.

## 3. Quan sát dẫn đến giả thuyết

Old E35 → context D08: thêm 9, mất 1, giữ 52 TP @.3. Context D08 → blend E35: mất 9, không thêm TP.
Hai decoder khác nhau nên không quy hết khác biệt cho kiến trúc; audit cùng D08: thêm 6/mất 2;
cùng E35: thêm 4/mất 3. Context chứa thông tin bổ sung nhưng trộn xác suất có thể làm mất activation.

Với p_mix = .75 p_old + .25 p_context và high=.8, khi p_old gần 0 thì dù p_context=1,
p_mix vẫn chỉ khoảng .25. Đây là giới hạn số học của gate, không chứng minh mọi FN có cùng nguyên nhân.
Ví dụ đã audit: val00 862.48–864.74s, p_max old=.0069, context=.5061, blend=.1302;
context match tIoU .5172, old và blend FN. Ngược lại val01 1452.92–1455.86s, old có TP nhưng blend mất.
Val02 309.90–311.90s: các nhánh đều thấp trong GT dù radar có chuyển động; chưa biết vấn đề nằm ở nhãn, signal hay representation.
Không suy luận tín hiệu yếu/không tồn tại chỉ từ p_max thấp; repeat frame không tự chứng minh mất gói.

**H1:** Giữ event anchor; thêm context proposals độc lập, không overlap, có thể cứu các ca bị trộn xác suất triệt tiêu.
**H2:** Support của hai context member có thể lọc bớt FP thêm vào, nhưng cũng có thể loại TP hữu ích.
**H3:** Giữ nguyên biên/thứ tự anchor giúp bảo toàn matching cũ, cô lập tác động rescue khỏi boundary refinement.

## 4. Kế hoạch cố định: 9 cấu hình

Không train, không update optimizer, không fit scaler; giữ 4 old + 2 context checkpoint.
Control: old E35, context D08, blend E35. Sáu policy = 2 anchor {old, blend} × 3 gate:

1. Không gate: thêm proposal context D08 nếu không overlap event đã giữ.
2. Single strong: có ít nhất một context member đạt p≥.8 trên ≥20% frames proposal.
3. Dual moderate: mỗi context member đạt p≥.35 trên ≥20% frames proposal; **không yêu cầu cùng frame**.

Anchor E35: high=.8, low=.3, gap=.4s, min=.2s.
Context D08: high=.35, low=.2, gap=.2s, min=.6s.
Reject overlap có độ dài dương; chạm biên nửa mở không tính overlap.
Không chỉnh biên/merge lại với anchor. Xét proposal theo score context giảm dần.
Tính support trên **interval dự đoán**, không dùng interval GT, loại té, dataset, ignore hoặc biên ghép nguồn.

### Score bảo toàn thứ tự

Với N anchor của một stream, rank r=0..N−1 theo raw score giảm dần (stable tie), score mới:
`s_anchor = .5 + .5*(N-r)/(N+1)`; tất cả >.5.
`s_context = .49 * mean_probability_in_proposal` ≤.49.
Đây là **ranking score**, không phải xác suất hiệu chỉnh. Evaluator chấm anchor trước, theo đúng thứ tự cũ.
Kiểm tra từng GT cũ vẫn match chính interval cũ tại .1/.3/.5/.7; không chỉ kiểm tra số TP tổng.

### Quy tắc chọn và dừng

Chọn bằng official ranking trong tất cả 9 cấu hình, gồm control. Nếu fusion không thắng thì giữ control.
Khi tie hoàn toàn, giữ thứ tự kế hoạch ổn định, control được xét trước.
Không mở rộng grid sau khi nhìn điểm trong notebook. Mọi thay đổi sau này là phiên bản thí nghiệm mới với log riêng.
Protocol được ghi trước khi chấm sáu policy, nhưng dựa trên audit development đã xem — không gọi là blind preregistration.

## 5. Phân tích bắt buộc và âm tính

- Điểm đủ 9 cấu hình; TP/FP/FN, F1@.5, FA/h; delta so blend.
- Từng context proposal: support, overlap, accepted/rejected, lý do.
- Từng added event: TP/FP/ignored theo official matching tại .1/.3/.5/.7.
- Gate rejects đối chiếu **matching của toàn bộ ungated policy**, không oracle best-IoU đơn lẻ.
- GT được cứu/mất/giữ theo anchor và blend, toàn bộ bốn kiểu té; recall từng loại ở .3/.5.
- Boundary rows, per-stream, độ nhạy bỏ từng stream; không coi là CV độc lập.
- Hình xác suất thật từ checkpoints và GT/event, vài ca chọn có chủ đích, không đại diện tỷ lệ.
- Nếu không cải thiện, giữ nguyên mọi kết quả âm và lý do, không che bằng chọn metric phụ.

## 6. Giới hạn / những việc chưa làm

Không xóa anchor FP, không sửa biên, không cho overlap-context thay event anchor, nên có giới hạn recall và localization.
Không có test độc lập; validation đã dùng nhiều vòng chọn. Không diễn giải vài event tăng thành ý nghĩa thống kê.
Không đảm bảo gain ở test. Không suy diễn sang stream thực địa liên tục từ dataset có ghép nguồn.
Hệ dùng tương lai: offline/noncausal, start error không phải online alert latency.
Không huấn luyện với validation. Không dùng file nguồn LIARA/external copies ngoài published stream.
Không tái thực hiện H5 inference ở thí nghiệm này; kiểm tra cached probability và artifacts, checksum và replay độc lập.
Module xuất hỗ trợ postprocess probabilities label-free; chưa nối raw-H5 inference mới để trả toàn bộ member probabilities.

## 7. Tái lập và lưu trữ

Run all notebook mới trên Colab CPU. Cell đầu đặt DATA_ROOT/STUDY_DIR, mặc định đúng study đã audit.
Hash CIR có thể tốn thời gian đọc Drive; mặc định bật. Không tạo cache 12GiB hay train mới.
Mỗi lần chạy tạo thư mục riêng `ABC2027/event_fusion_experiments/<UTC timestamp>/`.
Lưu protocol/source/runtime versions, source/output SHA256, CSV/JSON tất cả cấu hình, bảng lỗi, hình và REPORT.md.
Bundle selected chứa bản sao checkpoint, rule, evaluator, module và notebook cached replay; không ghi study cũ.
Chỉ `completion.json` status COMPLETE mới chứng minh toàn bộ notebook hoàn tất. Thư mục dở dang không phải run hoàn chỉnh.

## 8. Khung để viết báo cáo sau khi chạy

1. Dataset/protocol: mô tả stream/ignore/metric, không dùng accuracy clip thay thế.
2. Baseline/history: nêu cả nhánh âm, phân biệt model gain với decoder/sweep selection.
3. Motivation: các lost/gained match và ví dụ p_mix bị giảm, không kết luận nhân quả vật lý.
4. Method: sơ đồ giữ anchor + proposal context + gate + priority ranking; phương trình nêu trên.
5. Results: bảng đầy đủ, control, recall mọi loại, tradeoff TP/FP/boundary; trích run_id và hashes.
6. Ablation: gate none/single/dual, anchor old/blend, không mở rộng ngầm sau kết quả.
7. Limitations: development reuse, mẫu nhỏ, không có test, offline, rescue-only.
8. Future work: nếu cần học gate/biên thì dùng train/OOF và kiểm tra độc lập; không học từ nhãn val này.

Local tests là fixture tổng hợp kiểm tra phần mềm, không phải kết quả dữ liệu thật. Ghi kết quả thật vào báo cáo tự sinh của đúng run.
