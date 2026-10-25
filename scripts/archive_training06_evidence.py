import base64
import copy
import csv
import io
import json
from pathlib import Path
import re
import struct
import sys

from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/training/2026-10-21"
TEXT_SOURCE = Path("C:/Users/admin/.codex/attachments/0f36553a-0ec8-427f-94a4-b358c65a6a63/Pasted text.txt")
IMAGE_SOURCE = Path("C:/Users/admin/AppData/Local/Temp/codex-clipboard-28a15d13-c8f0-4d2e-a2d7-48923a8d296c.png")


def table_csv(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    text_path = ARCHIVE / "baseline_fit_colab_output.txt"
    raw_bytes = preserved_copy(TEXT_SOURCE, text_path)
    raw = raw_bytes.decode("utf-8-sig")
    image_path = ARCHIVE / "baseline_fit_training_curves_original.png"
    image_bytes = preserved_copy(IMAGE_SOURCE, image_path)
    assert image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", image_bytes[16:24])
    losses = {int(epoch): float(loss) for epoch, loss in re.findall(r"Epoch (\d+)/30 \| train 256/256 \| loss=([0-9.]+)", raw)}
    pattern = r"Epoch (\d+) \| mean F1=([0-9.]+) \| F1@0.5=([0-9.]+) \| FA/h=([0-9.]+) \| best=([0-9.]+) \(epoch (\d+)\) \| ([0-9.]+) s( \*)?"
    history = [{"epoch": int(m[0]), "train_loss_displayed": losses[int(m[0])],
                "mean_event_f1_displayed": float(m[1]), "f1_at_0_5_displayed": float(m[2]),
                "false_alarms_per_hour_at_0_3_displayed": float(m[3]), "running_best_f1_displayed": float(m[4]),
                "running_best_epoch": int(m[5]), "epoch_seconds_before_checkpoint_displayed": float(m[6]),
                "new_best": bool(m[7])} for m in re.findall(pattern, raw)]
    assert [r["epoch"] for r in history] == list(range(1, 21))
    header_line = next(line for line in raw.splitlines() if line.startswith("best_epoch\tsource\t"))
    data_line = raw.split(header_line, 1)[1].strip().splitlines()[0]
    fields, values = header_line.split("\t"), data_line.split("\t")
    assert values[0] == "0" and len(values) == len(fields) + 1
    best_row = dict(zip(fields, values[1:]))
    assert int(best_row["best_epoch"]) == 12 and float(best_row["mean_event_f1"]) == 0.72
    assert int(best_row["tp@0.3"]) + int(best_row["fn@0.3"]) == 67
    assert int(best_row["tp@0.3"]) == 55 and int(best_row["fp@0.3"]) == 28
    nb_path = ROOT / "notebooks/02_Training_Colab.ipynb"
    old = nb_path.read_text(encoding="utf-8")
    nb = json.loads(old)
    before = copy.deepcopy(nb)
    index = next(i for i, cell in enumerate(nb["cells"]) if cell.get("id") == "training-baseline-fit")
    cell = nb["cells"][index]
    encoded = base64.b64encode(image_bytes).decode("ascii")
    outputs = [
        {"output_type": "stream", "name": "stdout", "text": raw.splitlines(True)},
        {"output_type": "display_data", "data": {"image/png": [encoded[i:i + 1000] for i in range(0, len(encoded), 1000)],
                                                  "text/plain": ["Original user-supplied Colab baseline training curves."]},
         "metadata": {"image/png": {"width": width, "height": height}}},
    ]
    assert not cell["outputs"] or cell["outputs"] == outputs, "Existing output differs; preserve it."
    cell["outputs"] = outputs
    provenance = {
        "source": "user_colab_text_attachment_and_original_png", "recorded_date": "2026-10-21", "timezone": "Asia/Saigon",
        "execution_count": "not_provided", "execution_time": None,
        "text_source_attachment": str(TEXT_SOURCE), "text_path": text_path.relative_to(ROOT).as_posix(),
        "text_sha256": sha(raw_bytes), "image_source_attachment": str(IMAGE_SOURCE),
        "image_path": image_path.relative_to(ROOT).as_posix(), "image_sha256": sha(image_bytes),
        "image_dimensions": [width, height], "source_code_sha256": sha("".join(cell["source"]).encode("utf-8")),
        "reported_run_directory": re.search(r"^Training run: (.+)$", raw, re.MULTILINE).group(1).strip(),
        "original_checkpoint_npz_prediction_csv_received": False,
        "derived_csv_precision": "displayed rounded values; not the original history.csv",
    }
    cell.setdefault("metadata", {})["abc2027_evidence"] = provenance
    decoder = json.JSONDecoder()
    array_start = old.index("[", re.search(r'"cells"\s*:', old).end())
    pos = array_start + 1
    for _ in range(index + 1):
        while old[pos].isspace() or old[pos] == ",":
            pos += 1
        start = pos
        _, pos = decoder.raw_decode(old, pos)
    serialized = "\n".join("  " + line for line in json.dumps(cell, ensure_ascii=False, indent=1).splitlines()).lstrip()
    updated = old[:start] + serialized + old[pos:]
    assert json.loads(updated) == nb
    for a, b in zip(before["cells"], nb["cells"]):
        assert a == b if a["id"] != cell["id"] else a["source"] == b["source"]
    changes = [(nb_path, old, updated)]
    derived = {
        "baseline_fit_displayed_history.csv": table_csv(history),
        "baseline_fit_displayed_best_metrics.csv": table_csv([best_row]),
        "baseline_fit_capture_manifest.json": json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
    }
    patch_additions = []
    for filename, text in derived.items():
        path = ARCHIVE / filename
        if path.exists():
            assert path.read_text(encoding="utf-8") == text.replace("\r\n", "\n")
        else:
            if "--verify-only" in sys.argv:
                raise AssertionError(f"Missing derived archive {path}")
            patch_additions.append(f"*** Add File: {path.as_posix()}\n" + "".join("+" + line + "\n" for line in text.replace("\r\n", "\n").splitlines()))
    if patch_additions:
        assert "--emit-patch" in sys.argv
        saved_stdout = io.StringIO()
        from contextlib import redirect_stdout
        with redirect_stdout(saved_stdout):
            apply_text_changes(changes)
        patch = saved_stdout.getvalue()
        assert patch.endswith("*** End Patch\n")
        print(patch[:-len("*** End Patch\n")] + "".join(patch_additions) + "*** End Patch\n", end="")
    else:
        apply_text_changes(changes)
    if "--emit-patch" in sys.argv:
        return
    assert json.loads(nb_path.read_text(encoding="utf-8")) == nb
    assert sha(base64.b64decode("".join(outputs[1]["data"]["image/png"]))) == sha(image_bytes)
    print("Verified: original text and PNG archived/embedded; 20 displayed epoch rows and best metrics preserved; code and earlier cells unchanged.")
    print("Sum displayed epoch times before checkpoint:", round(sum(r["epoch_seconds_before_checkpoint_displayed"] for r in history), 1), "seconds")


if __name__ == "__main__":
    main()
