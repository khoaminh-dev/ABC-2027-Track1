from pathlib import Path
import json

def clean_select_permutation_checkpoint(project, policy, signature, fit_config, decoders, initial_hash):
    if policy is None:
        return None
    if str(policy) != "auto":
        candidate = Path(policy)
        if candidate.name != "last.pt" or not candidate.is_file() or not candidate.parent.name.startswith("radar_permutation15_"):
            raise ValueError("PERMUTATION_RESUME phải là last.pt của run radar_permutation15.")
        return candidate
    search_root = Path(project) / "training_reports"
    candidates = sorted(set(search_root.glob("*/radar_permutation15_*/last.pt")) |
                        set(search_root.glob("radar_permutation15_*/last.pt")))
    compatible = []
    for candidate in candidates:
        manifest_path = candidate.parent / "manifest.json"
        if not manifest_path.is_file():
            print("Không tự chọn run thiếu manifest:", candidate.parent)
            continue
        try:
            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            print(f"Không tự chọn manifest không đọc được: {manifest_path} ({type(error).__name__})")
            continue
        if (metadata.get("signature") == signature and metadata.get("fit_config") == fit_config
                and metadata.get("decoders") == decoders and metadata.get("initial_model_sha256") == initial_hash):
            compatible.append(candidate)
    if not compatible:
        print("Chưa có last.pt permutation tương thích; tạo một run mới.")
        return None
    compatible.sort(key=lambda p: (p.parent.name, str(p)))
    chosen = compatible[-1]
    if len(compatible) > 1:
        print(f"Có {len(compatible)} run tương thích; chọn run tạo gần nhất, không chọn theo điểm validation.")
    print("Tiếp tục/đọc lại run:", chosen)
    return chosen
