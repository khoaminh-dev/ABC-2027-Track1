import copy
import csv
import json
from pathlib import Path
import sys
from archive_cell03_images import apply_text_changes, sha
from archive_training07_evidence import as_csv

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/"reports/training/2026-10-22"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    source=ARCHIVE/"ensemble_colab_output.txt"
    raw=source.read_text(encoding="utf-8")
    tables=[]
    for part in raw.split("==="):
        lines=part.strip().splitlines()
        start=next((i for i,line in enumerate(lines) if line.startswith(("row_index\t","group\t","transition\t"))),None)
        if start is not None:
            tables.append(list(csv.DictReader(lines[start:],delimiter="\t")))
    metrics,overlap,transitions,recall,streams,changed=tables
    assert [len(x) for x in tables]==[3,4,4,24,15,7]
    assert all(None not in r and None not in r.values() for t in tables for r in t)
    for row in metrics:
        assert abs(sum(float(row[f"f1@{t}"]) for t in ["0.1","0.3","0.5"])/3-float(row["mean_event_f1"]))<1e-5
        assert int(row["tp"])+int(row["fn"])==67
        for key in ["tp","fp","fn"]:
            assert sum(int(r[key]) for r in streams if r["candidate"]==row["candidate"])==int(row[key])
        assert sum(int(r["tp"]) for r in recall if r["candidate"]==row["candidate"] and r["tiou"]=="0.3")==int(row["tp"])
    for theta in ["0.3","0.5"]:
        o={r["group"]:int(r[theta]) for r in overlap}
        tr={r["transition"]:int(r[theta]) for r in transitions}
        assert sum(o.values())==sum(tr.values())==67
        for model,total in [("baseline",o["both_single_models"]+o["baseline_only"]),
                            ("dilation_x2",o["both_single_models"]+o["dilation_x2_only"]),
                            ("ensemble_50_50",tr["kept_TP"]+tr["gained_TP"])]:
            assert sum(int(r["tp"]) for r in recall if r["candidate"]==model and r["tiou"]==theta)==total
        assert tr["kept_TP"]+tr["lost_TP"]==o["both_single_models"]+o["baseline_only"]
        for status in ["gained_TP","lost_TP"]:
            assert sum(r["tiou"]==theta and r["transition"]==status for r in changed)==tr[status]
    path=ROOT/"notebooks/02_Training_Colab.ipynb"
    old=path.read_text(encoding="utf-8")
    nb=json.loads(old)
    before=copy.deepcopy(nb)
    cell=next(c for c in nb["cells"] if c.get("id")=="training-fixed-ensemble")
    assert "".join(cell["source"])==(ROOT/"notebooks/cells/training11_fixed_ensemble.py").read_text(encoding="utf-8")
    outputs=[dict(output_type="stream",name="stdout",text=raw.splitlines(True))]
    assert not cell["outputs"] or cell["outputs"]==outputs
    cell["outputs"]=outputs
    provenance=dict(recorded_date="2026-10-22",source="user_message_tables",text_path=source.relative_to(ROOT).as_posix(),
                    text_sha256=sha(source.read_bytes()),capture_note="Transcribed displayed values; whitespace normalized and row_index headings added; not original CSV/JSON bytes.",
                    images_received=0,plot_capture_missing=True,execution_count=None,new_training_or_inference=False,
                    baseline_replaced=False,source_code_sha256=sha("".join(cell["source"]).encode("utf-8")))
    cell.setdefault("metadata",{})["abc2027_evidence"]=provenance
    assert len(nb["cells"])==len(before["cells"])==12
    for a,b in zip(before["cells"],nb["cells"]):
        if b.get("id")!="training-fixed-ensemble":
            assert a==b
        assert a["source"]==b["source"]
    changes=[(path,old,json.dumps(nb,ensure_ascii=False,indent=1)+"\n")]
    additions=[]
    for name,table in zip(["metrics","overlap","transitions","recall","streams","changed_events"],tables):
        additions.append((ARCHIVE/f"ensemble_displayed_{name}.csv",as_csv(table)))
    additions.append((ARCHIVE/"ensemble_capture_manifest.json",json.dumps(provenance,ensure_ascii=False,indent=2)+"\n"))
    for dest,content in additions:
        if dest.exists():
            assert dest.read_text(encoding="utf-8")==content
        else:
            changes.append((dest,"",content))
    if "--verify-only" in sys.argv:
        assert all(a==b for _,a,b in changes)
        print("PASS: six tables cross-checked; cell 11 text archived; every other cell/source preserved. No user figure received.")
    else:
        import io
        from contextlib import redirect_stdout
        capture=io.StringIO()
        with redirect_stdout(capture):
            apply_text_changes([x for x in changes if x[0].exists()])
        patch=capture.getvalue()
        pending=[x for x in changes if not x[0].exists()]
        if pending:
            assert patch.endswith("*** End Patch\n")
            patch=patch[:-len("*** End Patch\n")]+"".join(f"*** Add File: {p.as_posix()}\n"+"".join("+"+line+"\n" for line in after.splitlines()) for p,_,after in pending)+"*** End Patch\n"
        print(patch,end="")


if __name__=="__main__":
    main()
