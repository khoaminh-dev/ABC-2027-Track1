import base64
import copy
import json
from pathlib import Path
import re
import struct
import sys

from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/training/2026-10-21"
TEMP = Path("C:/Users/admin/AppData/Local/Temp")
FIGURES = [
    ("4c834b8b-8772-4ffb-b854-e0a4be87d5b3", "tiny_overfit_learning_curves_original.png"),
    ("456fc580-564a-43e3-af3c-0a87aeb9c842", "tiny_overfit_windows_original.png"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    path = ROOT / "notebooks/02_Training_Colab.ipynb"
    old = path.read_text(encoding="utf-8")
    notebook = json.loads(old)
    before = copy.deepcopy(notebook)
    index = next(i for i, c in enumerate(notebook["cells"]) if c.get("id") == "training-tiny-overfit")
    cell = notebook["cells"][index]
    text_path = ARCHIVE / "tiny_overfit_colab_output.txt"
    raw = text_path.read_text(encoding="utf-8")
    outputs = [{"output_type": "stream", "name": "stdout", "text": raw.splitlines(True)}]
    images = []
    for identifier, filename in FIGURES:
        source = TEMP / f"codex-clipboard-{identifier}.png"
        target = ARCHIVE / filename
        data = preserved_copy(source, target)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", data[16:24])
        encoded = base64.b64encode(data).decode("ascii")
        outputs.append({"output_type": "display_data", "data": {
            "image/png": [encoded[i:i + 1000] for i in range(0, len(encoded), 1000)],
            "text/plain": [f"Original user-supplied Colab figure: {filename}"]},
            "metadata": {"image/png": {"width": width, "height": height}}})
        images.append({"source_attachment": str(source), "archive_path": target.relative_to(ROOT).as_posix(),
                       "sha256": sha(data), "bytes": len(data), "width": width, "height": height})
    assert not cell["outputs"] or cell["outputs"] == outputs, "Existing evidence differs; preserve it."
    cell["outputs"] = outputs
    cell.setdefault("metadata", {})["abc2027_evidence"] = {
        "source": "user_pasted_colab_output_and_original_pngs",
        "recorded_date": "2026-10-21", "timezone": "Asia/Saigon",
        "execution_count": "not_provided", "execution_time": None,
        "text_path": text_path.relative_to(ROOT).as_posix(), "text_sha256": sha(text_path.read_bytes()),
        "analysis_path": "reports/training/2026-10-21/tiny_overfit_colab_analysis.md",
        "original_checkpoint_or_npz_received": False, "images": images,
        "source_code_sha256": sha("".join(cell["source"]).encode("utf-8")),
    }
    decoder = json.JSONDecoder()
    start_array = old.index("[", re.search(r'"cells"\s*:', old).end())
    pos = start_array + 1
    for _ in range(index + 1):
        while old[pos].isspace() or old[pos] == ",":
            pos += 1
        start = pos
        _, pos = decoder.raw_decode(old, pos)
    serialized = "\n".join("  " + line for line in json.dumps(cell, ensure_ascii=False, indent=1).splitlines()).lstrip()
    updated = old[:start] + serialized + old[pos:]
    assert json.loads(updated) == notebook
    for a, b in zip(before["cells"], notebook["cells"]):
        assert a == b if a["id"] != cell["id"] else a["source"] == b["source"]
    apply_text_changes([(path, old, updated)])
    if "--emit-patch" in sys.argv:
        return
    assert json.loads(path.read_text(encoding="utf-8")) == notebook
    for output, info in zip(outputs[1:], images):
        assert sha(base64.b64decode("".join(output["data"]["image/png"]))) == info["sha256"]
    print("Verified: user text and both original PNGs archived/embedded; model source and earlier cells unchanged.")


if __name__ == "__main__":
    main()
