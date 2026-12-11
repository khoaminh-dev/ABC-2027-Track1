# Paper 165 — Phân tích review và phương án sửa (11/12/2026)

Nguồn: 4 review trên CMT (IABC2027, track Challenge), `paper/abc2027_ieee/main.tex` (10 trang),
`references.bib` (22 mục), mã nguồn `supplementary/`, xác suất 6 member đã lưu
`supplementary/results/validation_rtx3050/members/*.npz`, log huấn luyện trong
`paper/abc2027_ieee/evidence/03_context_state_fusion.json`.

Phân tích sơ bộ đã chạy (chỉ CPU, không train lại), script + output tại
`reports/research/review165_prelim/`. Từ xác suất đã lưu, các script tái lập **đúng**
mọi số TP/FP/FN của Bảng 1 và Bảng 3, nên các phân tích hậu kiểm bên dưới đáng tin.

---

## 1. Đánh giá tổng quan

| Reviewer | Quyết định | Trọng tâm |
|---|---|---|
| R1 | Accept, minor | Thống kê (CI), báo cáo trung thực đánh đổi, ablation context, shortcut, I/Q, chi tiết trình bày |
| R2 | **Position paper (không xuất bản)** | Mức tăng nhỏ, chọn trên validation, F1@0.5 thấp hơn base, novelty của anchor constraint |
| R3 | Major → accept sau khi kiểm lại | Hình 1, ablation, trích dẫn, ≥30 tài liệu, câu dẫn giữa các heading, mở rộng Discussion/Conclusion |
| R4 | Accept, minor | CI/paired test, làm mềm claim, F1@0.5, shortcut ở điểm nối, complexity vs blend, ghi rõ offline |

**Ý chung của cả 4 reviewer:** mức tăng 1,43 pp (≈2 TP trên 67 ngã) được chọn và báo cáo
trên cùng một tập 67 ngã → cần khoảng tin cậy, làm mềm claim, và ablation tách biệt đóng góp.
R2 là rủi ro lớn nhất; R3 là khối lượng việc lớn nhất nhưng phần lớn là việc viết.

**Chiến lược đề xuất:** đổi trọng tâm bài từ "phương pháp X tăng điểm" sang
"một phân tích có kiểm soát, minh bạch về việc *sinh proposal* và *chấp nhận event* tách
rời nhau", trong đó con số 0,832 chỉ là một điểm phát triển có độ bất định được báo cáo
đầy đủ. Hướng này trung thực với dữ liệu, và là cách thuyết phục R2 tốt nhất: không cố
chứng minh mức tăng có ý nghĩa thống kê (dữ liệu không cho phép), mà chứng minh
cơ chế được định nghĩa rõ, so với các cách fusion thông thường, và có ablation.

---

## 2. Phát hiện mới từ phân tích sơ bộ (đã có số)

### 2.1 Bootstrap theo khối thời gian (block 120 s, 63 khối, 10.000 lần, paired)

| So sánh | Δ mean F1 | 95% CI paired | P(Δ ≤ 0) |
|---|---:|---|---:|
| Final − Base (E35) | +1,43 pp | [−3,09; +6,37] | 0,29 |
| Final − Blend (E35) | +0,82 pp | [−2,58; +5,07] | 0,35 |
| Final − Blend + rescue không gate | +2,19 pp | [−2,41; +6,89] | 0,17 |
| Blend − Base | +0,61 pp | [−2,94; +3,85] | 0,37 |

CI của từng hệ: Base [0,730; 0,895], Blend [0,740; 0,896], Final [0,760; 0,896].

**Kết luận:** mọi khoảng tin cậy chứa 0. Bài phải nói thẳng điều này. Đây không phải
thảm họa (R1, R4 đã đoán vậy và chỉ yêu cầu báo cáo + làm mềm), nhưng mọi câu kiểu
"demonstrating the importance of…" phải bỏ.

### 2.2 Vì sao cổng "one strong" trùng với không có cổng (R1)

Trong 23 proposal không overlap anchor, **23/23** có ít nhất một context member đạt
p ≥ 0,80 trên ≥ 20% số frame. Lý do cơ chế: D08 cắt trên trung bình 2 member với
ngưỡng cao 0,35, nên một proposal gần như luôn xuất hiện khi *một* member rất tự tin
(p ≈ 1) dù member kia ≈ 0. Cổng one-strong vì thế không loại được gì.

### 2.3 Chute04 (R1)

17 proposal bị cổng dual-support loại. 5 trong số đó trùng một ngã evaluable với tIoU ≥ 0,3:
4 là Chute04 (tIoU 0,87; 0,52; 0,70; 0,33) và 1 là Chute03 (0,40).
**Cả 5 chỉ được một context member hỗ trợ** (member kia ≤ 1,2% frame đạt 0,35). 12 proposal
bị loại còn lại (FP/ignored) có *cùng kiểu* bất đồng một-member. Vậy cổng không "quá chặt
riêng với Chute04" theo nghĩa chỉnh ngưỡng được: Chute04 rơi đúng vào vùng hai context
model bất đồng. Nới cổng để giữ 4 ca này sẽ nhận lại gần như toàn bộ FP, tức quay về
rescue không gate (60/17/7). Đây là phân tích ngắn mà R1 yêu cầu, và nó cung cấp luôn một
hướng phát triển cụ thể: tăng đa dạng hoặc số lượng context member.

### 2.4 Kiểm tra shortcut vị trí thảm / điểm nối (R1, R4)

Xác suất anchor p_A theo loại segment (cách ngã > 3 s):

| Vùng | Thời lượng | Tỉ lệ frame p_A ≥ 0,3 |
|---|---:|---:|
| ADL | 85,7 phút | 0,09% |
| "Other" (bản ghi từ corpus ngã, không có ngã: Empty/Autre) | 11,3 phút | 0,43% |
| Biên segment ngã, cách event > 3 s (trên thảm) | 9,9 phút | 0,72% |
| Biên segment ngã, trong ±3 s quanh event | 11,0 phút | 9,3% |
| Trong event | 4,1 phút | 48% |

Trong 74 dự đoán cuối cùng, 11 dự đoán có tIoU < 0,3 với mọi event: **10 nằm trong segment
ngã** (bắn sớm/muộn quanh cú ngã, tIoU 0–0,29), **chỉ 1 nằm trong ADL**, không có dự đoán nào
trong 6 segment "other". Không có dự đoán sai nào cách điểm nối segment gần nhất < 2,2 s.

**Diễn giải:** mô hình gần như không phát hiện "bản ghi ở vị trí thảm" một cách chung chung
(tỉ lệ kích hoạt trên thảm khi xa cú ngã chỉ 0,7%, và các bản ghi Autre cùng phiên chỉ 0,4%).
Lỗi tập trung ở *định vị biên* quanh cú ngã. Đây là bằng chứng phủ định tốt, nhưng **chưa
loại trừ hoàn toàn** shortcut (Autre chỉ có 8 phút; các segment "other" cũng có trong train
làm mẫu âm). Cần bổ sung ablation bỏ đặc trưng profile U (mục 4, WP-B2).

### 2.5 Checkpoint epoch khác nhau giữa context và control (R1)

Log 30 epoch của cả 4 run có sẵn. Trên epoch 11–30:
- Seed 2027: context > control ở **20/20** epoch; mean F1 trung bình 0,778 so với 0,709.
- Seed 3407: context > control ở **15/20** epoch; 0,776 so với 0,753.
- Tại epoch 30 cố định: 2027: 0,748 so với 0,706; 3407: 0,779 so với 0,782 (control nhỉnh hơn).

→ Lợi ích context không phải do chọn epoch may mắn ở seed 2027, nhưng ở seed 3407 thì yếu
hơn. Báo cáo cả ba cách (best-checkpoint, trung bình epoch 11–30, epoch cố định).

### 2.6 Các số liệu khác có sẵn

- Sai số biên (tIoU 0,3, các event khớp): start median 0,14 s / mean 0,393 s;
  end median 0,22 s / mean 0,381 s (`selected_policy.json`).
- Runtime: `validate` replay 5 stream (2,05 h) trên RTX 3050 mất 79,6 s, gồm đọc H5, đặc trưng,
  6 mạng và fusion → **khoảng 39 s cho mỗi giờ radar** (cần đo lại tách riêng từng phần, mục WP-A6).
- F1@0.5: Final 48/14/19 so với Base 48/13/19 → **cùng số TP, thêm 1 FP**. So với Blend 46/10/21.
- FA/h: Blend 1,95 → Final 3,42 (+3 FP trong 2,05 h).

---

## 3. Bảng đối chiếu từng yêu cầu → hành động

Loại: **T** = chỉ sửa chữ; **A** = phân tích hậu kiểm từ xác suất đã lưu (CPU, vài giờ);
**R** = cần train lại (GPU).

| # | Reviewer | Yêu cầu | Loại | Hành động | Vị trí trong bài |
|---|---|---|---|---|---|
| 1 | R1, R4, R2 | CI bootstrap + paired, làm mềm claim | A+T | WP-A1; thêm cột CI vào Bảng 1, bảng paired Δ; viết lại claim | §Results, Abstract, Discussion, Conclusion |
| 2 | R1 | Abstract/Discussion: rescue làm FA/h 1,95→3,42, F1@0.5 giảm nhẹ so với blend; balance chỉ cải thiện so với rescue không gate | T | Viết lại abstract (bản nháp ở §6) | Abstract, §Discussion |
| 3 | R4 | Ghi F1@0.5 không tăng; lợi ích đến từ ngưỡng lỏng | T | Như trên + câu "gain at 0.1/0.3 only" | Abstract, Conclusion |
| 4 | R4 | Ghi rõ offline, non-causal trong abstract | T | Câu đầu abstract + Bảng look-ahead | Abstract, §Scope |
| 5 | R1, R2, R3 | Ablation context: capacity-matched, nhóm descriptor, thêm seed | R | WP-B1, B2, B3 | Bảng ablation mới |
| 6 | R1 | Bàn về epoch khác nhau | A+T | §2.5; WP-A4 | Bảng 2 + đoạn văn |
| 7 | R1, R4 | Kiểm tra shortcut recording/thảm, điểm nối | A+R | §2.4 (A) + ablation bỏ U (R) | Subsection mới "Shortcut checks" |
| 8 | R1 | Lý giải trục I/Q nối tiếp hoặc so với magnitude / 2 kênh I/Q | T+R | Đoạn lý giải + WP-B4 | §Backbone, Bảng ablation |
| 9 | R1 | E35/D08 dùng trước khi giải thích | T | Đổi tên "anchor decoder (E35)" / "proposal decoder (D08)" ở lần đầu, caption Hình 1, bảng | Toàn bài |
| 10 | R1 | Start/end cùng báo cáo median và mean | T | §2.6 | §Results |
| 11 | R1 | 5 chữ số thập phân → 3 | T | 0,832 / 0,818 / 0,824; bỏ "0.83204" khỏi tiêu đề/thân bài (giữ trong supplement) | Toàn bài |
| 12 | R1 | Giải thích one-strong = no gate | A+T | §2.2 | §Event acceptance |
| 13 | R1 | Phân tích Chute04 bị loại | A+T | §2.3 + bảng nhỏ 5 proposal | §Subtype errors |
| 14 | R1, R2 | Runtime (s cho mỗi giờ radar) và latency của future context | A+T | WP-A6: đo runtime; bảng look-ahead thuật toán | §Scope |
| 15 | R2 | Test chưa đụng tới | ? | WP-C (cần thông tin từ bạn) | §Scope |
| 16 | R2 | Uncertainty theo từng stream | A | WP-A2: F1 theo stream + bootstrap theo stream | Bảng phụ |
| 17 | R2 | Định nghĩa anchor constraint, so với smoothing/fusion thông thường | A+T | WP-A5: so với NMS-union, WBF thời gian, max fusion, smoothing + 1 decoder | §Method (định nghĩa hình thức), Bảng so sánh |
| 18 | R3 | Sửa Hình 1 ("AI images") | T | WP-D1: vẽ lại bằng TikZ + panel dữ liệu thật; sửa luôn Hình 2 | §Method |
| 19 | R3 | Thêm ablation | R+A | WP-A5 + WP-B | §Results |
| 20 | R3 | Trích dẫn theo thứ tự xuất hiện | T | `plain` → `unsrt` (hiện số đang theo alphabet) | preamble |
| 21 | R3 | ≥ 30 tài liệu, ưu tiên ABC | T | WP-D2: thêm ≥ 10 mục đã kiểm DOI | Related Work, Method |
| 22 | R3 | Câu dẫn giữa hai heading | T | Thêm 1–2 câu dưới mỗi `\section` trước `\subsection` đầu (Method, Results, Discussion) | Toàn bài |
| 23 | R3 | Discussion/Conclusion quá ngắn | T | Mở rộng (§5) | §Discussion, §Conclusion |
| 24 | R4 | Đánh đổi complexity–benefit so với blend | A+T | Bảng: số mạng/tham số/runtime/FA/h/F1 cho Base, Blend, Final; đoạn khuyến nghị | §Discussion |

---

## 4. Các gói công việc thực nghiệm

### WP-A — Phân tích hậu kiểm (CPU, không train, ~1–2 ngày)

Tất cả chạy trên xác suất 6 member đã lưu và evaluator chính thức; mỗi script ghi JSON có
sha256 đầu vào, giống quy ước `paper_extract_evidence.py`.

- **A1. CI và kiểm định paired.** Hoàn thiện `review165_prelim/bootstrap_paired.py`:
  (i) block bootstrap (block 60/120/300 s để chứng minh không nhạy với kích thước block),
  (ii) bootstrap theo event (resample 67 ngã, FP theo khối), (iii) paired cho mọi cặp trong
  Bảng 1 và 3, báo cáo CI cho F1 ở từng tIoU và cho FA/h. Thêm McNemar chính xác trên
  các ngã mà hai hệ khác nhau ở tIoU 0,3 (final vs base: chỉ vài ngã khác nhau, nên đây là
  cách trình bày dễ hiểu nhất cho R4).
- **A2. Theo stream (R2).** Bảng F1/TP/FP/FN cho 5 stream; lưu ý val_04 chỉ có 3 event, val_03
  có 6 → bootstrap theo stream (n = 5) chỉ để tham khảo, nói rõ hạn chế.
- **A3. Ước lượng đã hiệu chỉnh độ lạc quan của bước chọn policy.** Trong mỗi mẫu bootstrap,
  chọn lại policy tốt nhất trong 6 policy (và lưới gate, xem A7) trên khối in-bag, đánh giá
  trên khối out-of-bag. Ra một con số "selection-adjusted" cho R1/R2/R4. Nói rõ giới hạn:
  chỉ hiệu chỉnh bước fusion, không hiệu chỉnh bước chọn decoder/checkpoint.
- **A4. Epoch (R1).** Bảng/hình F1 theo epoch cho 4 run context/control (đã có log), cả ba
  cách tóm tắt ở §2.5.
- **A5. So sánh với fusion thông thường (R2, R3).** Cùng 6 member, cùng evaluator, cùng ngân sách
  tinh chỉnh trên validation:
  1. trung bình 6 member + 1 decoder đã tối ưu (không anchor);
  2. blend + làm mượt trung vị/Gaussian rồi decode;
  3. union event của blend và context + temporal NMS (giữ điểm cao hơn khi tIoU > τ);
  4. weighted-box-fusion theo thời gian (hợp nhất biên các event overlap);
  5. max-fusion các xác suất;
  6. anchor-preserving không gate / one-strong / dual-support (đã có).
  Mục tiêu: cho thấy khác biệt *định tính* (anchor giữ biên và thứ tự; cổng kiểm soát FP)
  chứ không chỉ một con số. Báo cáo kèm CI paired.
- **A6. Runtime và look-ahead (R1, R2).** Đo bằng `run.py validate` có timer từng bước
  (I/O, đặc trưng, từng mạng, fusion), trên RTX 3050 và CPU, báo cáo s/giờ radar và số tham số.
  Look-ahead thuật toán: descriptor tương lai 4 s + nửa receptive field TCN chính (64 frame ≈ 1,28 s)
  + context TCN (d = 1,2) + decoder cần kết thúc interval → tính chính xác bằng cách lan
  truyền xung (impulse) qua mô hình đã nạp, không ước lượng tay.
- **A7. Độ nhạy ngưỡng gate (R1, R4).** Lưới moderate ∈ {0,25…0,50} × fraction ∈ {0,05…0,40},
  vẽ heatmap mean F1 + FA/h. Nếu (0,35; 0,20) nằm trên vùng phẳng → bằng chứng ít overfit;
  nếu nằm trên đỉnh nhọn → nói thẳng.
- **A8. Shortcut / điểm nối (R1, R4).** Hoàn thiện §2.4: phân phối khoảng cách dự đoán tới
  điểm nối ADL–ADL và ADL–fall, FP theo loại segment, tỉ lệ kích hoạt trên Autre. Có thể
  thêm "occlusion" ở inference: đặt nhóm descriptor U về giá trị trung bình huấn luyện (0 sau
  chuẩn hóa) trên 2 context model đã đóng băng; rẻ nhưng chỉ là bằng chứng phụ, không thay
  được B2.
- **A9. Số chính xác cho Chute04** (§2.3) thành bảng 5 dòng trong bài.

### WP-B — Train lại (GPU; ~60–80 s/epoch trên T4 theo log, 30 epoch ≈ 35–45 phút/run;
RTX 3050 dự kiến chậm hơn 1,5–2×)

Dùng đúng recipe context/control (`configs/training.json`, cặp cửa sổ giống nhau, D08 cố định),
seeds 2027 và 3407 trước, rồi thêm seed nếu kịp.

| Gói | Run | Số run (2 seed) | Trả lời |
|---|---|---:|---|
| B1. Capacity-matched control | (a) cùng nhánh context nhưng descriptor bị xáo trộn theo thời gian giữa các stream (giữ thống kê và số tham số, hủy căn chỉnh thời gian); (b) backbone rộng hơn để có ≈ 347k tham số | 4 | R1, R2 |
| B2. Ablation nhóm descriptor | (a) bỏ profile U (kiểm tra shortcut); (b) **chỉ quá khứ** (bỏ mọi khoảng tương lai → context nhân quả; trả lời luôn R2 về latency); (c) chỉ h = 1 s (bỏ đa thang); (d) bỏ cross-radar | 8 (ưu tiên a, b = 4) | R1, R2, R3, R4 |
| B3. Thêm seed | context + control với 3 seed mới → 5 cặp; sign test / paired bootstrap qua seed | 6 | R1, R2 |
| B4. Biểu diễn I/Q | (a) magnitude √(I²+Q²), 184 bin; (b) I và Q xếp thành kênh (4 kênh × 184) | 4 | R1 |

Tổng: 22 run (bản tối thiểu: B1a + B2a + B2b + B4a = 8 run). Với RTX 3050 ≈ 1–1,3 h/run → khoảng 25 giờ GPU
cho bản đầy đủ, ~10 giờ cho bản tối thiểu; chạy song song trên Colab rút ngắn được.

Quy tắc để không làm vấn đề selection tệ thêm: **khóa trước** checkpoint rule (D08 cố định, như
cũ) và báo cáo cả epoch cố định; không chỉnh decoder/gate theo run mới; ablation chỉ so cặp
với control cùng seed. Thêm thay đổi kiến trúc mới (B4) chỉ làm thí nghiệm, không thay hệ
đã nộp test.

Lưu ý: xác suất của 2 mô hình control không có trên máy (nằm trên Drive:
`training_studies/context_state_27d7d2cfc24d83e87dfa`). Cần tải về để làm bootstrap paired
cho Bảng 2; nếu không lấy được thì B3 sẽ train lại cả control.

### WP-C — "Untouched test" (R2)

Không thể tạo test sạch từ `segments/` (README v1.1: segments chứa cả train và val). Các lựa chọn:
1. **Điểm hidden test của ban tổ chức** cho file đã nộp ngày 02/11 — lựa chọn tốt nhất, cần bạn
   kiểm tra leaderboard/email. Nếu có, báo cáo nó như đánh giá độc lập duy nhất.
2. Nếu chưa có: nói rõ đây là ước lượng phát triển, kèm A3 (hiệu chỉnh selection) + A7 (độ nhạy) +
   mô tả quy trình đóng băng trước test (đã có bằng chứng sha256 trong supplement).
3. (Tùy chọn, tốn) cross-validation theo stream trên 13 stream train với recipe và policy đóng băng
   → kiểm tra policy chọn trên val có chuyển sang các stream khác không. ≈ 6 mạng × số fold; chỉ làm
   nếu có nhiều thời gian.

### WP-D — Hình và tài liệu tham khảo

**D1. Hình 1 và Hình 2** (vẽ bằng reportlab `scripts/paper_pipeline_ijabc.py`,
`scripts/render_architecture_figure.py`, không phải AI, nhưng có lỗi thật):
- Hình 1: đường nối cắt qua tiêu đề "(B) FEATURE LEARNING" và "(C) ENSEMBLE AND EVENTS"; nhánh base
  đi vòng vào "Mean of 4" từ cạnh trái; hộp "129 context descriptors" ghi "CIR + motion" nhưng chỉ
  nhận mũi tên từ motion channels (đặc trưng U dùng tín hiệu thô x); "pB/pC" là chữ thường thay
  vì p_B, p_C; mã E35/D08 không giải thích; mũi tên cung cấp p_1, p_2 cho gate không có nhãn.
- Hình 2: không có mũi tên từ "Radar fusion" tới "Add", nên f + γg(C) không có f; Add phải nằm
  *giữa* radar fusion và TCN (theo §3.4 và code), không phải đi vào từ dưới đầu ra.
- Phương án: vẽ lại bằng TikZ (font LaTeX, ký hiệu toán đồng nhất với bài), bố cục 3 cột không
  đường cắt, đổi nhãn sang "anchor decoder" / "proposal decoder". Thêm **panel dữ liệu thật** từ
  một đoạn validation (`pipeline/paper/data/real_example.npz`): p_B, p_C, p_1/p_2, anchor, proposal
  được nhận/bị loại, ground truth. Panel này đồng thời minh họa định nghĩa anchor constraint (R2).
- Hình 3: tách đường chồng nhau ở tIoU 0,1 (marker khác nhau), thêm thanh lỗi CI từ A1.

**D2. Tài liệu tham khảo (22 → ≥ 32)**
- Đổi `\bibliographystyle{plain}` → `unsrt` để số tăng theo thứ tự xuất hiện (cách hiểu chuẩn của
  "chronological order inside the main body"; hiện tại `plain` đánh số theo alphabet).
- Ứng viên (phải kiểm DOI/metadata trước khi thêm; dịch vụ reference-lookup không kết nối được trong
  phiên này):
  - Bài ABC/IJABC: các bài challenge ABC2025/ABC2026 về radar/UWB/hoạt động; bài dataset LIARA UWB của
    nhóm Bouchard/Maître; các bài IJABC về phát hiện ngã hoặc nhận dạng hoạt động liên tục. Tìm trên
    trang IJABC (doi 10.60401/ijabc.*) — R3 ưu tiên nhóm này.
  - Thống kê / selection: Efron & Tibshirani (bootstrap, 1993); Dietterich (1998) kiểm định so sánh
    classifier; Cawley & Talbot (2010, JMLR) overfitting trong model selection; Bouthillier et al.
    (2021) phương sai trong benchmark ML.
  - Shortcut: Geirhos et al. (2020, Nature Machine Intelligence).
  - Định vị event / fusion: Bodla et al. Soft-NMS (2017); Solovyev et al. Weighted Boxes Fusion (2021);
    BMN (Lin et al., 2019); ActionFormer (Zhang et al., 2022); ActivityNet (Caba Heilbron et al., 2015)
    cho tIoU; Ward et al. (2011, ACM TIST) đánh giá event-level cho nhận dạng hoạt động.
  - Phát hiện ngã/radar: Igual et al. (2013); Mubashir et al. (2013); Gurbuz & Amin (2019, IEEE SPM).
- Mỗi tài liệu mới phải gắn vào một câu có nội dung thật (không "cite cho đủ số").

---

## 5. Kế hoạch sửa văn bản theo từng phần

- **Tiêu đề:** giữ nguyên.
- **Abstract:** viết lại (bản nháp §6): offline/non-causal ngay câu 2; số 3 chữ số; CI; FA/h 1,95→3,42;
  F1@0.5 không tăng; claim chỉ là "consistent direction, not statistically resolved on 67 falls".
- **Introduction:** đoạn đóng góp viết lại thành 3 đóng góp đo được: (i) nhánh context có ablation và
  control cùng dung lượng; (ii) định nghĩa hình thức anchor-preserving acceptance và so với fusion
  thông thường; (iii) giao thức báo cáo trung thực cho tập dev nhỏ (CI, selection-adjusted, shortcut checks).
- **Related Work:** thêm đoạn về temporal action localization/fusion (NMS, WBF), đoạn về đánh giá
  thống kê và shortcut, các bài ABC. Thêm câu dẫn dưới `\section`.
- **Method:**
  - Định nghĩa hình thức: tập anchor 𝒜, tập proposal 𝒬; fusion F(𝒜, 𝒬) = 𝒜 ∪ {Q ∈ 𝒬 : Q ∩ (𝒜 ∪ accepted) = ∅ ∧ g(Q) = 1};
    ba tính chất: (P1) biên anchor không đổi, (P2) thứ tự anchor bảo toàn, (P3) dưới greedy matcher, TP của
    anchor không bị proposal chiếm (có chứng minh ngắn). Nêu rõ smoothing/NMS vi phạm P1 hoặc P2 ra sao.
  - Lý giải I/Q: CNN chạy trên trục 368 = [I | Q]; với stride 4·4·2 và adaptive pooling 4 vị trí, 4 vị trí cuối
    xấp xỉ I-gần, I-xa, Q-gần, Q-xa; chỉ một cửa sổ chập cắt qua ranh giới I/Q ở mỗi tầng; giữ thiết kế để
    tái lập weights đã nộp; so sánh thực nghiệm ở B4.
  - Đặt tên "anchor decoder (E35)" và "proposal decoder (D08)" ở lần đầu; trong bảng dùng tên chữ.
- **Results:** thêm (a) CI vào Bảng 1; (b) bảng paired Δ; (c) bảng ablation (B1–B4 + A5); (d) bảng theo stream
  (phụ lục nếu thiếu chỗ); (e) start/end median + mean; (f) giải thích one-strong; (g) heatmap gate (A7).
- **Discussion (mở rộng ~1,5 trang):** 5 tiểu mục: context (kèm ablation, epoch, capacity); chấp nhận event và
  đánh đổi FA/h; định vị biên và F1@0.5; Chute04 và bất đồng giữa các member; shortcut và bối cảnh thu dữ liệu;
  complexity vs blend (khuyến nghị: nếu cần FA/h thấp nhất, blend đơn giản hơn là lựa chọn hợp lý).
- **Scope/Limitations:** test độc lập, selection bias, look-ahead, runtime, 2 seed (hoặc 5 sau B3).
- **Conclusion (mở rộng 2 đoạn):** điều đã chứng minh, điều chưa; hướng tiếp: context nhân quả, nhiều context
  member đa dạng hơn cho các ca bất đồng, tinh chỉnh biên proposal, đánh giá trên thu thập độc lập.

---

## 6. Bản nháp abstract mới (tiếng Anh, sẽ chỉnh sau khi có số WP-B)

> Continuous ultra-wideband (UWB) radar fall localization requires both temporal recognition and
> false-alarm control. We study an offline, non-causal CNN–TCN ensemble in which two of six networks
> receive 129 label-free descriptors of motion, profile change and cross-radar agreement over 1–4 s past
> and future horizons, and an anchor-preserving fusion rule that adds context proposals only when they
> overlap no retained interval and are supported by both context networks. On the official validation
> split (67 falls), which was also used for model and policy selection, the selected configuration reaches
> a mean event F1 of 0.832 (95% block-bootstrap CI 0.760–0.896), compared with 0.818 for the base ensemble
> and 0.824 for a simpler probability blend; the paired differences are not statistically resolved.
> The gain comes from tIoU 0.1 and 0.3: F1 at tIoU 0.5 does not improve, and false alarms rise from 1.95 to
> 3.42 per hour relative to the blend. Relative to ungated addition of the same proposals, the support rule
> removes 10 of 13 added false positives at the cost of 5 recovered falls. Matched-seed and capacity-matched
> controls, descriptor-group ablations and shortcut checks indicate that … [điền sau WP-B].

---

## 7. Thư trả lời reviewer (cấu trúc)

- Mở đầu: cảm ơn, tóm tắt 5 thay đổi lớn (CI + claim làm mềm; ablation; shortcut checks; định nghĩa và so sánh
  anchor fusion; hình vẽ lại + 3x tài liệu + Discussion mở rộng).
- Từng reviewer, từng ý: trích ý → trả lời → vị trí thay đổi (trang/dòng, màu chữ cho phần sửa).
- R3 về "AI generated images": trả lời lịch sự rằng hình được tạo bằng script từ mô tả kiến trúc (đường dẫn script
  trong supplement), nhưng thừa nhận các lỗi cụ thể đã liệt kê và đã vẽ lại. Không tranh luận.
- R2: đưa CI và kết luận trung thực lên đầu; nhấn mạnh phần so sánh với fusion thông thường và định nghĩa hình thức;
  nếu có điểm hidden test thì nêu.

---

## 8. Lịch trình đề xuất

| Giai đoạn | Việc | Thời gian |
|---|---|---|
| 0 | Sửa chữ thuần (mục 9–11, 20, 22 trong bảng §3), đổi bib style | 0,5 ngày |
| 1 | WP-A1…A9, xuất bảng/hình bằng script | 1,5–2 ngày |
| 2 | WP-B (chạy nền trên GPU song song với giai đoạn 1 và 3) | 2–4 ngày (10–25 giờ GPU) |
| 3 | Vẽ lại hình (D1), tài liệu (D2), viết lại Method/Results/Discussion/Conclusion | 2 ngày |
| 4 | Thư trả lời, build PDF, kiểm số liệu (number-audit), ẩn danh, cập nhật supplement | 1 ngày |

Tổng ≈ 6–8 ngày làm việc nếu chạy WP-B đầy đủ; ≈ 4 ngày với bản tối thiểu.

## 9. Rủi ro và nguyên tắc

- Nếu ablation B1 cho thấy control cùng dung lượng ngang context → phải viết lại claim về context; không giấu.
- Nếu B2a (bỏ U) làm sụp hiệu năng → dấu hiệu shortcut, phải thảo luận nghiêm túc.
- Không chỉnh lại hệ đã nộp test; mọi run mới là thí nghiệm phân tích, báo cáo cả kết quả xấu.
- Giữ trang trong giới hạn IJABC 10–15 trang (hiện 10 trang → còn khoảng 4–5 trang).
- Mọi số mới sinh bằng script → JSON → macro LaTeX, tránh chép tay.

## 10. Thông tin cần từ bạn

1. Hạn nộp bản sửa (quyết định chạy WP-B đầy đủ hay tối thiểu).
2. Đã có điểm hidden test của ban tổ chức chưa (WP-C)?
3. Có tải được xác suất 2 control model từ Drive không (bootstrap paired cho Bảng 2)?
