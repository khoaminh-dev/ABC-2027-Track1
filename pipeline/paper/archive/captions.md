# Figures for the Methods section

These figures describe the implemented shared-encoder CNN–TCN, not a proposed future architecture. They are prepared at 7.2 inches wide for a two-column figure placement. SVG is the editable vector master; PNG is exported at 600 dpi. Final width, font size, caption style, file format and colour requirements must still be checked against the target journal. There is no single mandatory block-shape standard for all neural-network papers.

## Figure 1 — Overall method

**Suggested English caption.** Overview of the multi-radar fall-localization pipeline. (a) Continuous CIR streams from three radars sampled at 50 Hz are transformed into exponential-moving-average residuals and first-order frame differences. Each radar–channel feature is scaled by its training-set RMS and transformed using the inverse hyperbolic sine. The resulting features are divided into 400-frame windows with a 200-frame central prediction region. (b) A weight-shared range encoder processes each radar separately. Radar features are concatenated in a fixed physical-radar order, projected to 96 channels, and processed by five residual temporal blocks with dilation factors 1, 2, 4, 8 and 16. A framewise head produces 400 logits. (c) Sigmoid probabilities from valid central regions are stitched without averaging overlapping contexts. Hysteresis thresholding, gap merging and minimum-duration filtering produce fall intervals and interval-mean confidence scores. The probability trace is schematic, not an experimental prediction. Batch dimensions are omitted for clarity.

**Chú thích tiếng Việt.** Tổng quan phương pháp định vị té ngã từ ba radar. (a) CIR liên tục được biến đổi thành hai kênh residual sau loại nền EMA và sai phân frame; chuẩn hóa bằng RMS chỉ fit trên train, rồi chia thành cửa sổ 400 frame. (b) Encoder dùng chung trọng số cho từng radar; đặc trưng được ghép theo thứ tự radar cố định, chiếu về 96 kênh và đưa qua năm khối temporal residual. (c) Chỉ giữ 200 frame trung tâm của mỗi cửa sổ, ghép thành xác suất toàn stream rồi giải mã thành các đoạn té. Đường xác suất chỉ minh họa cơ chế, không biểu diễn kết quả mô hình.

**Details for the accompanying Methods text.**

- Radar order: 29171, 29444, 30722. The radar axis is not permuted.
- EMA background time constant: 3 s; initial background equals the first frame. The first frame difference is zero. Temporal states carry across I/O chunks and reset only at stream boundaries.
- Input is `[B,3,2,400,368]`; logits are `[B,400]`. The middle 200 frames are used for training loss and inference output. Invalid padding labels are excluded from the loss.
- Let `s[r,c]` be the RMS over all training frames and range bins for radar `r` and feature channel `c`. The model input is `asinh(F[r,c,t,k]/s[r,c])`.
- Loss is weighted binary cross-entropy on valid central frames only; ignored events expanded by ±2 s are masked, with evaluable positives taking priority on overlaps.
- At inference, central regions advance by 200 frames. The final core is truncated to the stream length, so every real frame is assigned exactly once.
- For an ensemble, the entire network path is run for each selected checkpoint. Full-stream probabilities are combined as `p_mix(t)=Σ_i w_i p_i(t)`, `Σ_i w_i=1`, **before** applying the decoder in panel (c). Figure 1 depicts a single-model path; ensemble construction is a separate model-selection procedure, not an additional layer inside the CNN–TCN.
- Decoder order is important: find contiguous low-threshold runs → reject runs without a high-threshold crossing → merge retained intervals → filter duration. Event confidence is the mean probability over the final interval, including any merged gap.
- The model is noncausal. A 400-frame input does not imply that each logit accesses all 400 feature frames: the convolutional receptive field is 129 feature frames. EMA features additionally carry past raw-signal history.

## Figure 2 — Shared encoder and temporal block

Panel (a) uses a compact perspective-plane CNN illustration. Translucent blue planes represent the input and convolution feature maps; each immediately attached thin orange slab denotes a separate GELU operation, and the terminal green stack denotes adaptive-average-pooling output. GELU preserves its input shape, so the dimension beneath each Conv2D–GELU pair applies to both outputs. Vertical plane height represents range, the constant oblique vector represents time (400 frames at every stage), and horizontal stack depth represents channels. Plane counts and dimensions are schematic, not to scale; numeric tensor labels are authoritative. The pale tapered envelope is a visual guide, not a layer. Kernel/stride/padding specifications beneath each Conv2D–GELU pair apply only to the convolution, in `(time, range)` order. The input is the two-channel preprocessed tensor of one radar, not raw CIR. There are no pooling or dropout operations between the three Conv2D–GELU stages.

The expanded encoder is also exported separately as `fig02a_encoder_expanded.svg` and `fig02a_encoder_expanded.png` for readable standalone use. The residual block remains an explicit computational graph so its identity addition is unambiguous. These are visualization changes only; the implemented network and training notebook are unchanged.

**Suggested English caption.** Components of the localization network. (a) The shared range encoder comprises three Conv2D–GELU stages followed by adaptive average pooling over the range axis. Kernel sizes, strides and padding are specified in `(time, range)` order; tensor labels follow `(channels, time, range)`. (b) Radar, channel and pooled-range axes are flattened in a fixed order to obtain 384 features per frame, then projected to 96 features. (c) Each temporal residual block applies two independently parameterized LayerNorm–dilated Conv1D–GELU–Dropout sublayers and an identity shortcut. Temporal convolutions use kernel size 3 and symmetric padding equal to dilation `d`. Layer normalization acts along the channel dimension at each time step; dropout is disabled during inference. (d) Five blocks with dilations 1, 2, 4, 8 and 16 precede a framewise head. Sampling diagrams illustrate a single convolution, not the complete stacked receptive field. The complete convolutional receptive field is 129 feature frames; EMA features additionally retain past raw-signal history. The network contains 327,213 trainable parameters. Batch dimensions are omitted.

**Chú thích tiếng Việt.** Chi tiết kiến trúc CNN–TCN. (a) Ba lớp Conv2D–GELU giảm chiều range nhưng giữ nguyên chiều thời gian; adaptive average pooling đưa chiều range về bốn bin. (b) Ghép 128 đặc trưng từ mỗi radar thành 384 đặc trưng cho mỗi frame, rồi chiếu về 96. (c) Mỗi residual block gồm hai bộ LayerNorm–Conv1D giãn cách–GELU–Dropout và nhánh cộng identity. Hai bộ này có tham số riêng; dropout chỉ hoạt động khi train. (d) Chuỗi năm block dùng dilation 1, 2, 4, 8 và 16, sau đó head tạo xác suất theo frame. Các chấm minh họa vị trí lấy mẫu của một phép tích chập, không phải toàn bộ vùng nhìn của mạng. Vùng nhìn tích chập là 129 feature frame; EMA còn mang lịch sử tín hiệu thô trước đó.

## Drawing conventions

| Visual element | Meaning |
|---|---|
| Stacked planes | A tensor/feature map; stack depth is schematic, not a channel-count scale. Exact dimensions are given in labels. |
| Rectangle | A defined computation/module, not a decision node. |
| Solid arrow | Forward data dependency. |
| Dashed connector between radar encoders | Parameter sharing, not an extra input or trainable connection. |
| Circled `+` | Elementwise residual addition; both operands have the same shape. |
| Concatenation block | Concatenation in fixed radar order, not averaging or attention. |
| Temporal-block labels 1,2,4,8,16 | Dilation factors, not channel counts or pooling factors. |
| Horizontal interval bars | Predicted start/end intervals on a continuous stream; not ground-truth labels. |

In the probability plot, dashed horizontal lines denote low/high thresholds. Their role is local to that plot and is distinct from the dashed parameter-sharing connector in the network panel. All modules remain identifiable in grayscale through their labels and topology.

## Experimental settings belong in a table, not in the architecture diagram

| Item | Current study |
|---|---|
| Train / validation | 13 / 5 streams; 186 / 67 evaluable falls |
| Training windows per epoch | 2,048; 50% event-centered + 50% uniform |
| Batch size | 8 |
| Optimizer | AdamW; LR 3e−4; weight decay 1e−4 |
| Schedule | 2 warmup epochs; cosine decay to 3e−5 |
| Gradient clipping | L2 norm 5 |
| Epoch budget | At most 30/run; early stopping checked from epoch 10 |
| Seeds | 2027, 3407 |
| Positive BCE weights | 1, 1.5, 2 |
| Dropout rates | 0.15, 0.30 |
| Training runs | 12 |
| Checkpoint selection | Best epoch under four predefined decoders using official validation ordering |
| Final decoder search | 276 settings per candidate |
| Ensemble candidates | 35 from the four highest-ranked single models |
| Final candidates | 12 single models + 35 ensembles |
| Selection metric | Mean event F1 at tIoU 0.1, 0.3, 0.5 |

The validation set is reused for checkpoint and hyperparameter/ensemble selection. Report these scores as development results; do not describe them as independent test or cross-validation results. The historic 0.75058 result is not a measured result of the newly running sweep. Storage paths, runtime recovery, `last.pt` and checksum operations belong in reproducibility documentation, not the main method figure.

## Verification and source

`render_figures.py` extracts the actual model classes from `notebooks/experiments/01_cnn_tcn_sweep.ipynb`, performs a CPU forward pass with a synthetic zero input, checks every depicted stage's output shape and verifies the parameter count. This does not load a trained checkpoint, run training or change the notebook. `verification.json` records the code hash and verified shapes. Figure captions remain outside the images so they can be styled by the publication template.
