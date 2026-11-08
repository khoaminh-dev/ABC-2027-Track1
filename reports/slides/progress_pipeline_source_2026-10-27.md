# ABC 2027 Track 1 — nguồn thông tin cho slide tiến độ

Ngày chốt: 27/10/2026 (Asia/Saigon). Đây là nguồn nội dung; chưa phải slide hoàn chỉnh.

## 1. Bài toán và metric

- Input thật là **stream UWB radar liên tục**, không phải clip đã biết sẵn có té.
- Hệ thống phải phát hiện và định vị `[t_start, t_end)` của từng cú té.
- Submission: `stream_id, t_start, t_end, score`.
- Metric chính: mean event F1 tại temporal IoU 0,1 / 0,3 / 0,5.
- Matching one-to-one; event ignored được xử lý theo evaluator, có vùng ±2 giây.
- Đây là pipeline offline/noncausal hiện tại; start offset không phải độ trễ cảnh báo online.

## 2. Dữ liệu chính thức đang dùng

| Split | Streams | Frames | Giờ | Evaluable falls | Ignored events |
|---|---:|---:|---:|---:|---:|
| Train | 13 | 1.112.735 | 6,1819 | 186 | 173 |
| Validation | 5 | 368.790 | 2,0488 | 67 | 52 |

- 50 Hz; ba radar serial 29171/29444/30722; mỗi radar 368 range bins.
- Frame train: khoảng 93,94% negative, 1,62% positive, 4,44% masked.
- Bốn subtype: Chute01–Chute04; Chute04 là nhóm khó nhất trên validation.
- Metadata không có source path dùng chung giữa train/validation, nhưng source paths lặp giữa các
  stream train; stream-OOF hiện tại chưa source-disjoint.

## 3. Pipeline mô hình hiện tại

```text
Continuous CIR: 3 radar × 368 bins × 50 Hz
        │
        ├─ EMA residual, τ = 3 s
        └─ Frame difference
        │
Train-only RMS normalization → asinh
        │
8 s window = 2 s left context + 4 s loss core + 2 s right context
        │
Shared range CNN per radar → radar fusion → dilated TCN → frame probability
        │
4 old members + 2 context/state members
        │
75% old + 25% context probability blend
        │
E35 anchor decoder + independent context event rescue
        │
Event CSV → official BTC evaluator
```

- Base CNN–TCN cũ: 327.213 tham số/model.
- Context branch dùng 129 label-free descriptors theo frame: radar/range energy, entropy,
  profile change, variance và radar correlation ở horizon 1/2/4 giây.
- Bốn old member có probability weight 0,1875 mỗi model; hai context member 0,125 mỗi model.
- E35: high .80, low .30, merge .40 s, minimum duration .20 s.
- Context proposal D08: high .35, low .20, merge .20 s, minimum duration .60 s.
- Selected rescue rule lịch sử: anchor blend E35; thêm context D08 không overlap khi hai context member
  đều có ≥20% frame đạt probability .35. Anchor được xếp trước rescue.

## 4. Các mốc development đã xác minh

| Mốc | Mean event F1 | F1@.1 | F1@.3 | F1@.5 | TP/FP/FN @.3 |
|---|---:|---:|---:|---:|---:|
| Official energy sample | 0,31509 | 0,35821 | 0,33831 | 0,24876 | 34/100/33 |
| Baseline epoch 12, decoder gốc | 0,72000 | 0,78667 | 0,73333 | 0,64000 | 55/28/12 |
| Baseline epoch 12 + D08 | 0,75058 | 0,81119 | 0,76923 | 0,67133 | 55/21/12 |
| Four-model ensemble E35 | 0,81771 | 0,87500 | 0,82812 | 0,75000 | 53/8/14 |
| Six-model blend + event rescue | **0,83204** | **0,89922** | **0,85271** | **0,74419** | **55/7/12** |

Tất cả là validation development sau nhiều vòng nghiên cứu, **không phải test độc lập**.

## 5. Phân tích lỗi đã chốt

- Hệ 0,83204 @.3: TP 55, FP 7, FN 12; false alarm ≈3,42/giờ.
- Chute04 recall @.3: 6/14 = 42,86%; đây là nút thắt subtype chính.
- Pool đầy đủ chứa proposal có thể cứu event mà blend/rescue hiện tại bỏ qua.
- Notebook 05: quality+boundary đạt 0,80000 trên pilot hai-model; filter giảm FP nhưng mất quá nhiều TP.
- Notebook 06, giữ anchor 0,83204:
  - add all rescue: TP 55→61, FN 12→6, Chute04 6→10, Chute03 18→20;
  - nhưng FP 7→18, mean F1 giảm 0,83204→0,80822;
  - filter cũ chọn zero rescue do ràng buộc 95% áp sai lên **tổng TP** thay vì **TP tăng thêm**.
- Kết luận: bottleneck hiện tại là **proposal selection / false-alarm rejection**, không phải hoàn toàn thiếu tín hiệu.

## 6. Notebook 07 — marginal rescue: kết quả âm nhưng có giá trị

- Anchor bất biến: **0,83204**, F1@.3 = 0,85271, TP/FP/FN = 55/7/12.
- Add-all rescue: 0,80272, TP/FP/FN = 61/19/6.
- Marginal selector: **0,81119**, TP/FP/FN = 60/16/7; thấp hơn anchor 2,085 điểm phần trăm.
- Selector giữ toàn bộ TP của anchor và tăng Chute04 6/14→10/14, Chute03 18/20→19/20.
- Tuy nhiên 16 proposal được nhận chỉ gồm 5 TP và 9 FP tại .3. Với 5 TP mới, cần khoảng ≤6 FP để có cơ hội vượt anchor.
- Chẩn đoán chính: selector học trên OOF hai-model nhưng triển khai trên proposal sáu-model; đồng thời train anchor cũ chỉ là blend E35, chưa khớp exact event-rescue anchor.
- Kết luận: không promote; giữ **0,83204134**.

## 7. Thí nghiệm kế tiếp — Notebook 08

- Mỗi fold dùng đúng 4 old + 2 context member; reuse hai model/fold từ notebook 05, train thêm 12 model.
- Epoch 20 cố định; không dùng held fold/validation để chọn checkpoint.
- Dựng exact OOF anchor bằng `blend_rescue_dual_moderate`.
- Bổ sung feature đồng thuận/bất đồng sáu member: số model ủng hộ, phân tán probability, support theo family và pre/post context.
- Học official marginal gain/FP trên train OOF, serialize/freeze rồi mới đọc validation.
- Mọi anchor event/TP được bảo toàn; output/checkpoint/RNG/notebook backup lưu trên Drive và có resume.

## 8. Cấu trúc slide đề xuất

1. Motivation và định nghĩa event localization.
2. Dataset/split/imbalance/ignore protocol.
3. Signal preprocessing và window construction.
4. CNN–TCN old branch + context/state branch.
5. Six-member fusion và event decoder/rescue.
6. Bảng tiến độ 0,315 → 0,720 → 0,751 → 0,818 → 0,832.
7. Error analysis: Chute04, missing proposals, boundary vs FP trade-off.
8. Negative experiment 05/06/07 và bài học về precision–recall, OOF/deployment shift.
9. Notebook 08: deployment-matched six-member OOF selector.
10. Limitations, reproducibility và next milestones.

## 9. Những câu không được nói quá

- Không gọi 0,83204 là test score/SOTA độc lập.
- Không dùng accuracy 99,8% từ clip classification để so trực tiếp với continuous event F1.
- Không gọi source metadata là input model; chỉ audit.
- Không gọi start boundary error là online alarm latency.
- Không tuyên bố Chute04 khó vì một nguyên nhân vật lý cụ thể nếu chưa có thí nghiệm nhân quả.
- Không nói stream-OOF đã loại leakage nguồn; source path vẫn lặp giữa fold train.
