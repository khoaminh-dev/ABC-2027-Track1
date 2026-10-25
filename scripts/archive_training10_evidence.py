import base64
import copy
import csv
import io
import json
import math
from pathlib import Path
import re
import struct
import sys
from contextlib import redirect_stdout
from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy
from archive_training07_evidence import as_csv

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/training/2026-10-21"
TEXT = Path("C:/Users/admin/.codex/attachments/895b726d-81b8-4ca5-9f10-727d0eca4ecc/Pasted text.txt")
IMAGE = Path("C:/Users/admin/AppData/Local/Temp/codex-clipboard-f46e4be9-8dc6-4a17-a103-bf0126824975.png")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    text_path = ARCHIVE / "temporal_context_colab_output.txt"
    image_path = ARCHIVE / "temporal_context_colab_original.png"
    text_data = preserved_copy(TEXT, text_path)
    image_data = preserved_copy(IMAGE, image_path)
    raw = text_data.decode("utf-8-sig").replace("\r\n", "\n")
    lines, tables = raw.splitlines(), []
    for i, line in enumerate(lines):
        if line.startswith("model\t"):
            j = i + 1
            while j < len(lines) and lines[j] and lines[j].split("\t")[0].isdigit():
                j += 1
            rows = list(csv.DictReader(["row_index\t" + line, *lines[i+1:j]], delimiter="\t"))
            assert all(None not in r and None not in r.values() for r in rows)
            tables.append(rows)
    setup, comparison, recall, streams = tables
    assert [len(t) for t in tables] == [2, 4, 16, 10]
    for r in comparison:
        assert int(r["tp"]) + int(r["fn"]) == 67
        assert abs(2*int(r["tp"])/(2*int(r["tp"])+int(r["fp"])+int(r["fn"])) - float(r["f1@0.3"])) < 0.000006
        assert abs(sum(float(r[f"f1@{t}"]) for t in ["0.1", "0.3", "0.5"])/3 - float(r["mean_event_f1"])) < 0.00001
        type_rows = [x for x in recall if x["model"] == r["model"] and x["candidate"] == r["candidate"]]
        assert sum(int(x["tp"]) for x in type_rows) == int(r["tp"])
        assert sum(int(x["fn"]) for x in type_rows) == int(r["fn"])
        if r["candidate"] == "D08":
            sr = [x for x in streams if x["model"] == r["model"]]
            assert all(sum(int(x[k]) for x in sr) == int(r[k]) for k in ["tp", "fp", "fn"])
    epochs = []
    for match in re.finditer(r"^Epoch (\d+) \| mean F1=([\d.]+) \| F1@0.5=([\d.]+) \| FA/h=([\d.]+) \| best=([\d.]+) \(epoch (\d+)\) \| ([\d.]+) s( \*)?$", raw, re.MULTILINE):
        epoch, f1, f105, fa, best, bepoch, seconds, marker = match.groups()
        loss = re.search(rf"^Epoch {epoch}/30 \| train 256/256 \| loss=([\d.]+)$", raw, re.MULTILINE)
        assert loss
        epochs.append(dict(epoch=int(epoch), train_loss=float(loss[1]), mean_event_f1=float(f1), f1_at_0_5=float(f105),
                           false_alarms_per_hour=float(fa), best_f1=float(best), best_epoch=int(bepoch),
                           epoch_seconds_before_checkpoint=float(seconds), new_best=bool(marker)))
    assert len(epochs) == 23 and epochs[-1]["best_epoch"] == 15
    assert max(epochs, key=lambda r: r["mean_event_f1"])["epoch"] == 15
    assert "Baseline epoch 12 | dilation x2 epoch 15 | completed 23 | early_stopping" in raw
    assert image_data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", image_data[16:24])
    encoded = base64.b64encode(image_data).decode("ascii")
    outputs = [dict(output_type="stream", name="stdout", text=raw.splitlines(True)),
               dict(output_type="display_data", data={"image/png": [encoded[i:i+1000] for i in range(0,len(encoded),1000)],
                    "text/plain": ["Original user-supplied temporal-context comparison plot."]},
                    metadata={"image/png": {"width":width, "height":height}})]
    path = ROOT / "notebooks/02_Training_Colab.ipynb"
    old = path.read_text(encoding="utf-8")
    nb = json.loads(old)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb["cells"] if c.get("id") == "training-temporal-context")
    assert "".join(cell["source"]) == (ROOT / "notebooks/cells/training10_temporal_context.py").read_text(encoding="utf-8")
    assert not cell["outputs"] or cell["outputs"] == outputs
    cell["outputs"] = outputs
    provenance = dict(source="user_supplied_pasted_text_file_and_png", recorded_date="2026-10-21", execution_count=None,
                      original_text_path=str(TEXT), archived_text_path=text_path.relative_to(ROOT).as_posix(), text_sha256=sha(text_data),
                      original_image_path=str(IMAGE), archived_image_path=image_path.relative_to(ROOT).as_posix(), image_sha256=sha(image_data),
                      original_files_preserved_byte_for_byte=True, width=width, height=height,
                      derived_csv_note="Parsed displayed rounded values, added row_index heading; not original Colab CSV/JSON/checkpoints.",
                      source_code_sha256=sha("".join(cell["source"]).encode("utf-8")),
                      new_training_or_inference=False, baseline_replaced=False)
    cell.setdefault("metadata", {})["abc2027_evidence"] = provenance
    assert len(nb["cells"]) == len(before["cells"]) == 10
    assert nb["cells"][:9] == before["cells"][:9]
    assert all(a["source"] == b["source"] for a,b in zip(before["cells"],nb["cells"]))
    derived = {f"temporal_context_displayed_{name}.csv":as_csv(table) for name,table in zip(["setup","comparison","recall","streams","epochs"], [*tables,epochs])}
    derived["temporal_context_capture_manifest.json"] = json.dumps(provenance, ensure_ascii=False, indent=2)+"\n"
    additions = []
    for name, content in derived.items():
        dest = ARCHIVE / name
        if dest.exists():
            assert dest.read_text(encoding="utf-8") == content
        else:
            assert "--verify-only" not in sys.argv
            additions.append(f"*** Add File: {dest.as_posix()}\n" + "".join("+"+line+"\n" for line in content.splitlines()))
    capture = io.StringIO()
    with redirect_stdout(capture):
        apply_text_changes([(path, old, json.dumps(nb,ensure_ascii=False,indent=1)+"\n")])
    patch = capture.getvalue()
    if additions:
        assert patch.endswith("*** End Patch\n")
        patch = patch[:-len("*** End Patch\n")] + "".join(additions) + "*** End Patch\n"
    if "--patch-info" in sys.argv:
        print(json.dumps(dict(chars=len(patch),chunks=math.ceil(len(patch)/50000))))
    elif "--chunk" in sys.argv:
        n = int(sys.argv[sys.argv.index("--chunk")+1])
        print(patch[n*50000:(n+1)*50000],end="")
    elif "--emit-patch" in sys.argv:
        print(patch,end="")
    else:
        assert not patch
        print("PASS: original text/image bytes archived; 4 tables and 23 epochs checked; notebook output embedded; prior nine cells and all sources preserved.")
        print(json.dumps({"logged_epoch_seconds_before_checkpoint":sum(r["epoch_seconds_before_checkpoint"] for r in epochs),"epochs":23,"best_epoch":15}))


if __name__ == "__main__":
    main()
