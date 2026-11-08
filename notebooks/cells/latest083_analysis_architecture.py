ARCHITECTURE = pd.DataFrame([
    ["Input", "[B, 3, 2, 400, 368]", "3 radar; 2 kênh; 8 s; 184 complex bins"],
    ["Tách từng radar", "3 × [B, 2, 400, 368]", "shared encoder, cùng trọng số"],
    ["Conv2D k=(3,9), s=(1,4)", "3 × [B, 12, 400, 92]", "nén trục signal, giữ time"],
    ["Conv2D k=(3,7), s=(1,4)", "3 × [B, 24, 400, 23]", "nén trục signal, giữ time"],
    ["Conv2D k=(1,5), s=(1,2)", "3 × [B, 32, 400, 12]", "nén trục signal, giữ time"],
    ["Adaptive pool signal", "3 × [B, 32, 400, 4]", "4 mô tả theo signal/radar/frame"],
    ["Concat radar", "[B, 384, 400]", "3 × 32 × 4 = 384"],
    ["Pointwise Conv1D", "[B, 96, 400]", "hợp nhất đặc trưng radar"],
    ["5 residual TCN", "[B, 96, 400]", "dilation 1,2,4,8,16"],
    ["LayerNorm + head", "[B, 400]", "logit fall từng frame"],
    ["Core retain/loss", "[B, 200]", "chỉ frame 100:300"],
], columns=["block", "tensor_shape", "meaning"])

CONTEXT_ARCHITECTURE = pd.DataFrame([
    ["Context descriptor", "[B, 129, 400]", "33 tức thời + horizon 1/2/4 s trước và sau"],
    ["Pointwise Conv1D + GELU", "[B, 32, 400]", "mã hóa descriptor"],
    ["2 residual TCN", "[B, 32, 400]", "dilation 1,2"],
    ["Projection", "[B, 96, 400]", "cùng width với base"],
    ["Add với learned gain", "[B, 96, 400]", "gain khởi tạo 0.1"],
], columns=["block", "tensor_shape", "meaning"])

spec = importlib.util.spec_from_file_location("a83_inference", BUNDLE / "inference.py")
inference_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference_module)
loaded_bundle = inference_module.ctx_load_bundle(BUNDLE, device="cpu")
parameter_rows = []
for index, (network, weight) in enumerate(loaded_bundle["networks"]):
    family = "context" if network.use_context else "old"
    parameter_rows.append({
        "member": index,
        "family": family,
        "ensemble_weight": float(weight),
        "parameters": int(sum(parameter.numel() for parameter in network.parameters())),
        "trainable_parameters": int(sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)),
        "use_context": bool(network.use_context),
    })
PARAMETERS = pd.DataFrame(parameter_rows)
if PARAMETERS.family.value_counts().to_dict() != {"old": 4, "context": 2}:
    raise AssertionError("Thành phần ensemble không phải 4 old + 2 context")
total_parameters = int(PARAMETERS.parameters.sum())
if total_parameters != 2_003_408:
    raise AssertionError(f"Tổng tham số khác pipeline đã kiểm tra: {total_parameters}")

ARCHITECTURE.to_csv(AUDIT_DIR / "baseline_tensor_shapes.csv", index=False)
CONTEXT_ARCHITECTURE.to_csv(AUDIT_DIR / "context_tensor_shapes.csv", index=False)
PARAMETERS.to_csv(AUDIT_DIR / "ensemble_parameter_counts.csv", index=False)

fig, ax = plt.subplots(figsize=(15, 5.5), constrained_layout=True)
ax.axis("off")
blocks = [
    ("Input\n3×2×400×368", "#EAF3FB"),
    ("Shared CNN\nper radar", "#DDEAF7"),
    ("Concat\n384×400", "#E7F8F7"),
    ("1×1 Conv\n96×400", "#D9F2EF"),
    ("TCN ×5\n96×400", "#FFF0C9"),
    ("Head\n400 logits", "#FDECEC"),
    ("Core\n200 frames", "#EAF6EF"),
]
xs = np.linspace(.04, .86, len(blocks))
for index, ((label, color), x) in enumerate(zip(blocks, xs)):
    ax.add_patch(plt.Rectangle((x, .48), .11, .23, transform=ax.transAxes, facecolor=color, edgecolor="#34495E", lw=1.2))
    ax.text(x + .055, .595, label, ha="center", va="center", transform=ax.transAxes, fontsize=11)
    if index < len(blocks) - 1:
        ax.annotate("", xy=(xs[index + 1], .595), xytext=(x + .11, .595), xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->", color="#607D8B", lw=1.5))
ax.text(.30, .24, "Context models thêm [B,129,400] → context encoder → [B,96,400] → cộng vào fused feature",
        transform=ax.transAxes, fontsize=12, color="#D55E00", ha="left")
ax.text(.30, .12, "4 base members × 327,213 + 2 context members × 347,278 = 2,003,408 parameters",
        transform=ax.transAxes, fontsize=12, color="#0B1F33", ha="left", fontweight="bold")
architecture_figure = AUDIT_DIR / "figures" / "04_baseline_architecture_shapes.png"
fig.savefig(architecture_figure, dpi=180, bbox_inches="tight")
plt.show()

print("=== BASELINE CNN–TCN: BIẾN ĐỔI TENSOR ===")
display(ARCHITECTURE)
print("=== NHÁNH CONTEXT TRONG NOTEBOOK 0.83204 ===")
display(CONTEXT_ARCHITECTURE)
print("=== THAM SỐ THỰC ĐỌC TỪ 6 CHECKPOINT ===")
display(PARAMETERS)
print("Tổng tham số:", f"{total_parameters:,}")
print("Hình:", architecture_figure)
del loaded_bundle
