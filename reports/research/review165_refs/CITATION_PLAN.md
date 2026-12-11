# Paper 165 — kế hoạch trích dẫn (WP-D2)

Phiên `p165-refs`, 2026-12-11. Chỉ sửa `paper/abc2027_ieee/references.bib`; `main.tex` do phiên text viết lại,
nên file này cho biết **mỗi khóa mới cần được cite ở câu nào** và đề xuất câu tiếng Anh dùng nó có nội dung.

## 0. Tóm tắt

- `references.bib`: 24 mục cũ (đều được cite trong main.tex; kế hoạch ghi "22" là đếm cũ) + **22 mục mới đã kiểm**
  = 46 mục. BibTeX chỉ in mục được `\cite`, nên mục không dùng không xuất hiện trong PDF.
- Để đạt yêu cầu R3 (≥ 30) cần cite ít nhất 6 khóa mới; kế hoạch WP-D2 đặt mốc ≥ 32. Đề xuất cite **16 khóa "chính"**
  (→ 40 tài liệu), 6 khóa còn lại là "tùy chọn" (dùng nếu có câu phù hợp).
- **Phải đổi** dòng 258 của main.tex: `\bibliographystyle{plain}` → `\bibliographystyle{unsrt}` (số tăng theo thứ tự
  xuất hiện; `plain` sắp theo alphabet). Đã thử biên dịch toàn bộ bib với `unsrt` + `\nocite{*}`: 46 `\bibitem`,
  BibTeX 0 cảnh báo (MiKTeX 25.12).
- Bài ABC/IJABC mới (R3 ưu tiên): `tanaka2024abc`, `zhao2025ijabc`, `kadono2025ijabc`, `khandaker2026ijabc`,
  `dao2026abc`, `hossain2025ijabc` (cùng với `badhon2026abc` đã có → 7 bài ABC/IJABC).

## 1. Kiểm tra các mục cũ

Đã kiểm 24 mục cũ với OpenAlex/arXiv (công cụ reference-lookup) và Crossref/J-STAGE (tập, số, trang, tác giả):

| Khóa | Kết quả | Ghi chú |
|---|---|---|
| 21 mục có DOI/arXiv | khớp | Tiêu đề, tác giả, tập/số/trang khớp Crossref. Năm trong bib là năm bản in; OpenAlex ghi năm online sớm hơn cho `maitre2021` (2020), `li2020bilstm` (2019), `hybrid2025` (online 26/12/2024, in 2/2025, tập 55 số 3, art. 222): không phải lỗi. |
| `adamw` | khớp | arXiv 2017, bản ICLR 2019: giữ 2019. |
| `yu2016dilated` | khớp | arXiv 2015, ICLR 2016: giữ 2016. |
| `badhon2026abc` | khớp (J-STAGE) | Không có trong OpenAlex/Crossref (DOI IJABC đăng ký ở JaLC). Kiểm bằng doi.org → J-STAGE: tác giả, IJABC 2026(2):1–17, DOI 10.60401/ijabc.154. Tóm tắt xác nhận dữ liệu từ "ABC 2026 Activity and Location Recognition Challenge", nên câu "in the ABC2026 challenge" trong main.tex là đúng. |
| `deepensembles2017` | **đã sửa** | Đã bỏ `pages={6402--6413}`: trang NeurIPS chính thức và OpenAlex không có số trang, nên không kiểm được. Giữ NeurIPS tập 30, 2017. |
| `challenge` | URL hoạt động | Google Sites trả HTTP 200 (11/12/2026). |
| `readme` | không kiểm từ bên ngoài được | Tài liệu do ban tổ chức cung cấp; giữ nguyên. |

## 2. Các mục mới: nơi cite và câu đề xuất

Câu trích từ main.tex hiện tại (bản nộp, commit `cd48e96`) làm điểm neo. Nếu phiên text đã viết lại đoạn đó, đặt
câu đề xuất ở đoạn có cùng chức năng. Với `unsrt`, số thứ tự sẽ theo vị trí này.

### 2.1 Introduction, đoạn 1 (động cơ, cảm biến, quyền riêng tư)

Neo: *"Radar provides contactless motion sensing without recording visual images, motivating its use for in-home
fall monitoring~\cite{amin2016,ma2020room}. Current fall-detection research spans wearable and unobtrusive sensing,
as summarized by Hrub\'y et al.~\cite{hruby2026review}."*

- **`igual2013`** (chính): thêm vào sau câu Hrubý:
  > "Earlier reviews identified performance under real-life conditions, privacy, and the scarcity of recorded
  > real-life falls as open challenges for fall-detection systems~\cite{igual2013}."

  (Tóm tắt Igual et al. nêu đúng các thách thức: performance under real-life conditions, usability, user acceptance,
  power, real-time operation, sensing limitations, privacy, record of real-life falls.)
- **`gurbuz2019`** (chính): cite cùng `amin2016` hoặc thêm câu:
  > "Deep learning has been applied to radar-based indoor monitoring to classify daily activities, detect falls, and
  > assess gait, with performance depending strongly on the input representation and training data~\cite{gurbuz2019}."
- `mubashir2013` (tùy chọn): cite cùng `igual2013` nếu nói về phân loại wearable / ambient / vision:
  > "... which earlier surveys grouped into wearable, ambient, and vision-based approaches~\cite{mubashir2013,igual2013}."

### 2.2 Introduction, đoạn 2 (đánh giá liên tục, tIoU, báo động giả)

Neo: *"Its primary score averages event F1 over temporal intersection-over-union (tIoU) thresholds 0.1, 0.3, and 0.5,
coupling recognition with temporal overlap."*

- **`heilbron2015activitynet`** (chính):
  > "... thresholds 0.1, 0.3, and 0.5, following the overlap criterion of untrimmed-video activity detection
  > benchmarks~\cite{heilbron2015activitynet}, which couples recognition with temporal overlap."
- **`ward2011`** (chính): sau câu "A system can recognize a plausible fall motion yet fail this evaluation...":
  > "Event-level evaluation of continuous activity recognition exposes errors that frame-level scores hide, such as
  > fragmented, merged, and temporally offset events~\cite{ward2011}."
- **`tanaka2024abc`** (chính, ABC): ở câu nói về báo động giả trong theo dõi liên tục (đoạn 2 Introduction, hoặc
  đoạn dùng FA/h trong Evaluation Protocol):
  > "Within the ABC community, Tanaka et al.~\cite{tanaka2024abc} evaluated ambient-sensor fall detection on
  > years-long simulated home data and reported false alarms per hour of observation alongside sensitivity, because
  > long ADL periods dominate the false-alarm budget of a continuous monitor."

  (Bài báo: 9 năm dữ liệu mô phỏng, 26 lần ngã, cảm biến chuyển động trần, sensitivity 0,92 với 1 báo động giả /
  216,60 giờ. Không nói đó là radar.)

### 2.3 Related Works §2.1 (biểu diễn radar), đoạn 2 (LIARA)

Neo: *"... while Ma\^itre et al.~\cite{maitre2021} investigated a three-radar CNN--LSTM, including
leave-one-subject-out evaluation."*

- **`maitre2021adl`** (chính, bài dataset LIARA): thêm ngay sau:
  > "The same group recognized 15 activities of daily living in a real apartment from three UWB radars with deep
  > models and a voting scheme~\cite{maitre2021adl}, establishing the multi-radar apartment setting from which the
  > challenge's fall and ADL recordings originate."

  ⚠ Mệnh đề cuối ("from which ... originate") chỉ giữ nếu README/challenge xác nhận dữ liệu ADL của challenge đến từ
  bộ LIARA này (main.tex §Scope nói "original LIARA source recordings"). Nếu không chắc, cắt sau "voting
  scheme~\cite{maitre2021adl}."

### 2.4 Related Works §2.2 (nhận dạng liên tục), đoạn mới về temporal action localization

Kế hoạch §5 yêu cầu "thêm đoạn về temporal action localization/fusion (NMS, WBF)". Đề xuất đặt sau đoạn Yang & Ye
(trước §2.3), hoặc mở đầu §2.4:

- **`lin2019bmn`**, **`zhang2022actionformer`**, **`zhao2025ijabc`** (cả ba chính; `zhao2025ijabc` là IJABC):
  > "In video understanding, temporal action localization separates proposal generation from proposal scoring:
  > BMN predicts boundary probabilities and a dense boundary-matching confidence map~\cite{lin2019bmn}, while
  > ActionFormer localizes action moments with a single-stage transformer~\cite{zhang2022actionformer}. Zhao et
  > al.~\cite{zhao2025ijabc} adapted ActionFormer to wearable inertial signals, where boundary outputs accompany
  > activity labels, showing that boundary-aware localization transfers from video to sensor streams."
- **`bodla2017softnms`**, **`solovyev2021wbf`** (chính; phục vụ trực tiếp WP-A5 so sánh fusion thông thường):
  > "Overlapping detections are commonly resolved by non-maximum suppression or by Soft-NMS, which decays the scores
  > of overlapping candidates instead of discarding them~\cite{bodla2017softnms}; weighted boxes fusion instead
  > averages the coordinates of overlapping detections from several models, weighted by confidence~\cite{solovyev2021wbf}.
  > Both rules modify the boundaries or scores of existing detections. The proposed rule does neither: anchor
  > intervals and their ranking are kept unchanged, and a complementary proposal is accepted only if it overlaps no
  > retained interval."

  (Lưu ý: BMN và ActionFormer đều dùng Soft-NMS khi hậu xử lý; có thể nói thêm nếu cần.)

### 2.5 Related Works §2.3 (temporal convolution, ngữ cảnh), đoạn 2

Neo: *"Within the ABC community, Badhon et al.~\cite{badhon2026abc} applied temporal convolutional modeling to
BLE-based location recognition in the ABC2026 challenge."*

- **`dao2026abc`** (chính, ABC): thêm ngay sau Badhon:
  > "In the same challenge, Dao et al.~\cite{dao2026abc} refined frame-level random-forest probabilities with
  > hidden-Markov Viterbi decoding, a probabilistic counterpart of the threshold-and-merge decoders used here, and
  > split data by inactivity gaps to keep evaluation segments temporally independent."

### 2.6 Related Works §2.4 (ensemble và chấp nhận event)

Neo: *"A complementary detector may recover falls missed by a conservative blend while also contributing false
alarms. Consequently, the usefulness of its proposals depends on their acceptance policy, even when all original
detections are retained."*

- **`khandaker2026ijabc`** (chính, IJABC): trước câu "Consequently...":
  > "In the ABC2026 localization challenge, Khandaker et al.~\cite{khandaker2026ijabc} combined ensemble voting with
  > minority boosting to recover under-represented rooms while preserving full prediction coverage, an analogous
  > recover-what-the-majority-misses objective at the class level rather than the event level."
- **`kadono2025ijabc`** (chính, IJABC): sau câu "Frame-level averaging and event-level selection control different
  aspects of detection.":
  > "Kadono et al.~\cite{kadono2025ijabc} showed that erroneous outputs of probabilistic activity-recognition models
  > must be handled explicitly when they feed a downstream decision such as outlier detection in work processes;
  > event acceptance plays this role here."

### 2.7 Evaluation Protocol (§3.7) và Results: CI, kiểm định paired

Phiên analysis (WP-A1) thêm block-bootstrap CI và McNemar. Đặt cite khi mô tả phương pháp đó:

- **`efron1993`**, **`kunsch1989`** (cả hai chính):
  > "Confidence intervals are obtained by bootstrap resampling~\cite{efron1993}. Because frames within a stream are
  > serially dependent, we resample contiguous blocks of 60, 120, and 300~s (moving-block bootstrap~\cite{kunsch1989})
  > and report percentile intervals for each tIoU-specific F1 and for FA/h."
  (Kích thước block lấy từ kế hoạch A1; khớp với số liệu phiên analysis báo cáo.)
- **`dietterich1998`** (chính):
  > "Paired comparisons between two systems use an exact McNemar test on the falls that exactly one of them detects at
  > tIoU 0.3, which has low type-I error when comparing two classifiers on a single test set~\cite{dietterich1998}."

### 2.8 Discussion §Scope and Reproducibility

Neo: *"The official validation split ... was reused for checkpoint, decoder, ensemble, and fusion selection,
including error-driven design. The reported result is consequently a selected development estimate ..."*

- **`cawley2010`** (chính):
  > "Selecting among many configurations on the same 67 falls optimistically biases the selected score~\cite{cawley2010};
  > the selection-adjusted bootstrap estimate quantifies this bias for the fusion step only."
  (Ước lượng selection-adjusted là A3 trong kế hoạch; nếu A3 không vào bài, bỏ mệnh đề sau dấu chấm phẩy.)

Neo: *"Two seeds and no descriptor-group or capacity-matched ablation limit attribution of the branch's benefit."*

- **`bouthillier2021`** (chính):
  > "Seed, data-sampling, and hyperparameter-selection variance can be comparable to the differences reported between
  > learning pipelines~\cite{bouthillier2021}; two seeds therefore indicate a consistent direction rather than an
  > estimate of the seed distribution."

Neo: *"Staged acquisition and the different fall/ADL recording contexts may also influence the signal
descriptors~\cite{readme}."* (và §Data: *"The challenge streams concatenate recorded falls and ADL segments with a
0.2~s crossfade at joins."*)

- **`geirhos2020`** (chính):
  > "Such acquisition differences are a potential source of shortcut learning, in which a model exploits cues that
  > separate the classes in the benchmark but not in deployment~\cite{geirhos2020}; the join and recording-context
  > checks in Section~X test this possibility."
  (Section X = mục kiểm tra shortcut mà phiên analysis/text thêm; nếu không có kiểm tra, giữ phần trước dấu chấm phẩy.)

- `hossain2025ijabc` (tùy chọn, IJABC), cạnh câu về độ không chắc của nhãn ±0,5–1 s (§Temporal Boundaries):
  > "Label misalignment between sensor streams and annotations is a recurring difficulty in ABC challenge
  > datasets~\cite{hossain2025ijabc}."

## 3. Thứ tự xuất hiện dự kiến (unsrt)

Nếu đặt đúng vị trí trên, thứ tự các khóa mới trong danh mục sẽ là: igual2013, gurbuz2019 (Intro 1) →
heilbron2015activitynet, ward2011, tanaka2024abc (Intro 2) → maitre2021adl (§2.1) → lin2019bmn, zhang2022actionformer,
zhao2025ijabc, bodla2017softnms, solovyev2021wbf (§2.2) → dao2026abc (§2.3) → kadono2025ijabc, khandaker2026ijabc
(§2.4) → efron1993, kunsch1989, dietterich1998 (§3.7) → cawley2010, bouthillier2021, geirhos2020 (Discussion).
16 khóa chính + 24 cũ = **40** tài liệu.

## 4. Nguồn kiểm chứng từng mục mới

Ngày kiểm: 2026-12-11. "RL" = công cụ research-desk reference-lookup (`verify_bibtex`, OpenAlex/arXiv): cả 18 mục
có DOI/arXiv trả `verified`. Chi tiết tập/số/trang lấy từ nguồn ghi ở cột cuối.

| Khóa | DOI / định danh | Loại | Nguồn kiểm tập/số/trang/tác giả |
|---|---|---|---|
| tanaka2024abc | 10.1109/ABC61795.2024.10651854 | ABC 2024 | Crossref (IEEE), pp. 1–8; RL verified; tóm tắt từ OpenAlex |
| zhao2025ijabc | 10.60401/ijabc.53 | IJABC 2025(1):1–36 | J-STAGE (meta citation_*), doi.org → J-STAGE |
| kadono2025ijabc | 10.60401/ijabc.47 | IJABC 2025(1):1–28 | J-STAGE |
| khandaker2026ijabc | 10.60401/ijabc.160 | IJABC 2026(2):1–17 | J-STAGE |
| dao2026abc | 10.1109/ABC68169.2026.11567074 | ABC 2026 | Crossref (IEEE), pp. 1–11; RL verified |
| hossain2025ijabc | 10.60401/ijabc.103 | IJABC 2025(2):1–18 | J-STAGE |
| maitre2021adl | 10.1016/j.eswa.2020.113994 | ESWA 164, 113994 | Crossref; RL verified; tóm tắt từ Semantic Scholar (3 UWB radar, 15 hoạt động, căn hộ thật) |
| igual2013 | 10.1186/1475-925X-12-66 | BMEO 12:66 | Crossref; RL verified |
| mubashir2013 | 10.1016/j.neucom.2011.09.037 | Neurocomputing 100:144–152 | Crossref; RL verified (OpenAlex năm online 2012) |
| gurbuz2019 | 10.1109/MSP.2018.2890128 | IEEE SPM 36(4):16–28 | Crossref; RL verified |
| ward2011 | 10.1145/1889681.1889687 | ACM TIST 2(1):1–23 | Crossref, OpenAlex biblio; RL verified |
| heilbron2015activitynet | 10.1109/CVPR.2015.7298698 | CVPR 2015, 961–970 | Crossref; RL verified |
| lin2019bmn | 10.1109/ICCV.2019.00399 | ICCV 2019, 3888–3897 | Crossref; RL verified |
| zhang2022actionformer | 10.1007/978-3-031-19772-7_29 | ECCV 2022, LNCS, 492–510 | Crossref; RL verified |
| bodla2017softnms | 10.1109/ICCV.2017.593 | ICCV 2017, 5562–5570 | Crossref; RL verified |
| solovyev2021wbf | 10.1016/j.imavis.2021.104117 | IVC 107, 104117 | Crossref; RL verified |
| efron1993 | 10.1201/9780429246593 | Sách, Chapman & Hall/CRC | Crossref, RL verified (OpenAlex/Crossref ghi 1994 cho DOI bản CRC; năm xuất bản lần đầu thường ghi là 1993) |
| kunsch1989 | 10.1214/aos/1176347265 | Ann. Stat. 17(3):1217–1241 | Crossref; RL verified |
| dietterich1998 | 10.1162/089976698300017197 | Neural Comput. 10(7):1895–1923 | Crossref; RL verified; tóm tắt xác nhận McNemar có sai số loại I thấp |
| cawley2010 | (không DOI) jmlr.org/papers/v11/cawley10a | JMLR 11(70):2079–2107 | Trang JMLR (meta citation_*); RL verified theo tiêu đề |
| bouthillier2021 | arXiv 2103.03098 | Proc. MLSys 3:747–769 | Trang proceedings.mlsys.org (meta citation_*: 16 tác giả, tên "Nazanin Mohammadi Sepahvand"); arXiv; RL verified |
| geirhos2020 | 10.1038/s42256-020-00257-z | Nat. Mach. Intell. 2(11):665–673 | Crossref; RL verified |

Các bài IJABC không có trong OpenAlex/Crossref (DOI đăng ký ở JaLC), nên chỉ kiểm được qua doi.org → J-STAGE.

## 5. Ứng viên đã xem nhưng không thêm

- Các bài challenge BLE/định vị khác ở ABC 2026 (Pham et al., Tripathee et al., Phan et al.; IJABC 155/161/162/163/164):
  cùng challenge với `badhon2026abc`, không thêm gì cho bài radar ngoài các mục đã chọn.
- Ouyang, Chen & Epps (ABC 2024, đặc trưng event cho phát hiện chuyển tác vụ): liên quan yếu.
- Bouchard et al. 2020 (Procedia CS 170:10–17, 10.1016/j.procs.2020.03.004, LIARA UWB ADL): đã kiểm, trùng vai trò
  với `maitre2021adl`; có thể thêm nếu cần thêm một bài LIARA.
- Maekawa et al. 2024 (OpenPack, IJABC 10.60401/ijabc.17), Ngo et al. 2024 (tóm tắt Nurse Care challenge,
  10.60401/ijabc.31): đã kiểm, nhưng không có câu tự nhiên trong bài này.
