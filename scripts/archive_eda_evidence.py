"""Import supplied Colab evidence into the local notebook without executing cells."""

import base64
import hashlib
import json
from pathlib import Path
import shutil
import struct


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports" / "eda" / "2026-10-21"
NOTEBOOK = ROOT / "notebooks/analysis/01_eda.ipynb"
IMAGE_SOURCE = Path(
    "C:/Users/admin/AppData/Local/Temp/"
    "codex-clipboard-c8eb4bb1-ede8-4031-a3c9-72f87eefec28.png"
)
IMAGE_DEST = ARCHIVE / "cell02_plots_original.png"
ARCHIVE_ID = "2026-10-21-user-colab-cells01-02"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    notebook_bytes = NOTEBOOK.read_bytes()
    notebook = json.loads(notebook_bytes)
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"][:2]
    assert [cell["id"] for cell in code_cells] == [
        "eda-01-environment", "eda-02-label-overview"
    ], "Unexpected notebook state: preserve and inspect before importing."
    original_sources = {cell["id"]: cell["source"] for cell in code_cells}
    for cell in code_cells:
        provenance = cell.get("metadata", {}).get("abc2027_provenance", {})
        if cell.get("outputs") and provenance.get("archive_id") != ARCHIVE_ID:
            raise RuntimeError("Existing outputs have another provenance; refusing overwrite.")

    image_bytes = IMAGE_SOURCE.read_bytes()
    assert image_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Expected original PNG attachment."
    width, height = struct.unpack(">II", image_bytes[16:24])
    if IMAGE_DEST.exists():
        assert IMAGE_DEST.read_bytes() == image_bytes, "Archived image differs."
    else:
        shutil.copy2(IMAGE_SOURCE, IMAGE_DEST)

    backup = ARCHIVE / "notebook_before_output_import.ipynb"
    if not backup.exists():
        shutil.copy2(NOTEBOOK, backup)

    source_hashes = {}
    for number, cell in enumerate(code_cells, 1):
        text_path = ARCHIVE / f"cell{number:02d}_colab_output.txt"
        raw = text_path.read_text(encoding="utf-8")
        cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": raw.splitlines(True)}]
        cell["execution_count"] = None
        source_hashes[cell["id"]] = sha256_bytes("".join(cell["source"]).encode("utf-8"))
        cell.setdefault("metadata", {})["abc2027_provenance"] = {
            "capture_kind": "user_provided_colab_capture",
            "archive_id": ARCHIVE_ID,
            "recorded_date": "2026-10-21",
            "timezone": "Asia/Saigon",
            "execution_time": None,
            "execution_count_known": False,
            "text_source": str(text_path.relative_to(ROOT)).replace("\\", "/"),
            "text_sha256": sha256_bytes(text_path.read_bytes()),
            "table_format": "user-pasted text, normalized whitespace and repeated row indexes",
            "source_code_sha256_at_import": source_hashes[cell["id"]],
        }
        if number == 2:
            cell["outputs"].append({
                "output_type": "display_data",
                "data": {
                    "image/png": base64.b64encode(image_bytes).decode("ascii"),
                    "text/plain": ["Original plot attachment supplied by the user after Colab Cell 2."],
                },
                "metadata": {"image/png": {"width": width, "height": height}},
            })
            cell["metadata"]["abc2027_provenance"]["image_source"] = str(IMAGE_DEST.relative_to(ROOT)).replace("\\", "/")
            cell["metadata"]["abc2027_provenance"]["image_sha256"] = sha256_bytes(image_bytes)

    notebook["cells"] = [cell for cell in notebook["cells"] if cell.get("id") != "eda-02-observations"]
    assert {cell["id"]: cell["source"] for cell in notebook["cells"]
            if cell["id"] in original_sources} == original_sources
    files = [
        "cell01_colab_output.txt", "cell02_colab_output.txt", "cell02_plots_original.png",
        "setup_initial_missing_streams.txt", "setup_zip_extraction_output.txt",
        "cell02_analysis.md", "README.md", "notebook_before_output_import.ipynb",
    ]
    manifest = {
        "archive_id": ARCHIVE_ID,
        "recorded_date": "2026-10-21",
        "timezone": "Asia/Saigon",
        "provenance": "Human-supplied Colab output and original PNG attachment; not an agent-run Colab session.",
        "notebook_sources_sha256": source_hashes,
        "original_attachment_name": IMAGE_SOURCE.name,
        "original_attachment_sha256": sha256_bytes(image_bytes),
        "image_pixels": {"width": width, "height": height},
        "files": {name: {"sha256": sha256_bytes((ARCHIVE / name).read_bytes()),
                         "bytes": (ARCHIVE / name).stat().st_size} for name in files},
    }
    notebook.setdefault("metadata", {})["abc2027_evidence_archive"] = {
        "archive_id": ARCHIVE_ID,
        "path": "../reports/eda/2026-10-21/archive_manifest.json",
        "outputs_imported_from_user": True,
    }
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (ARCHIVE / "archive_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    saved = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    embedded = saved["cells"][1]["outputs"][1]["data"]["image/png"]
    assert base64.b64decode(embedded) == image_bytes == IMAGE_DEST.read_bytes()
    assert sum(cell["cell_type"] == "code" for cell in saved["cells"]) >= 2
    assert all(cell.get("id") != "eda-02-observations" for cell in saved["cells"])
    print("Archived supplied outputs, original PNG and analysis; notebook updated without executing cells.")
    print(f"Original image preserved: {width}x{height}, SHA-256 {sha256_bytes(image_bytes)}")
    print(f"Notebook: {NOTEBOOK}")


if __name__ == "__main__":
    main()
