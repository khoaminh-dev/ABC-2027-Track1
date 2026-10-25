import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/"notebooks/cells/training12_save_session.py").read_text(encoding="utf-8")


def main():
    with tempfile.TemporaryDirectory(prefix="abc2027_save12_") as tmp:
        root=Path(tmp)
        project=root/"drive/MyDrive/ABC2027"
        run=project/"training_reports/run1"
        run.mkdir(parents=True)
        (run/"test.json").write_text('{"ok": true}')
        (run/"unused.pending").write_text("not completed")
        cache=root/"cache"
        cache.mkdir()
        np.save(cache/"x.npy",np.zeros((10,3,2,4),np.float32))
        np.save(cache/"y.npy",np.zeros(10,np.int8))
        google=types.ModuleType("google")
        colab=types.ModuleType("google.colab")
        colab.drive=types.SimpleNamespace(mount=lambda path:None)
        colab._message=types.SimpleNamespace(blocking_request=lambda *a,**kw:{"ipynb":{"nbformat":4,"nbformat_minor":5,"metadata":{},"cells":[]}})
        google.colab=colab
        sys.modules["google"]=google
        sys.modules["google.colab"]=colab
        tree=ast.parse(source)
        tree.body=[n for n in tree.body if not(isinstance(n,ast.ImportFrom) and n.module=="IPython.display")]
        class Paths(ast.NodeTransformer):
            def visit_Constant(self,node):
                if node.value=="/content/drive/MyDrive/ABC2027":
                    return ast.copy_location(ast.Constant(str(project)),node)
                if node.value=="/content/drive/MyDrive":
                    return ast.copy_location(ast.Constant(str(project.parent)),node)
                return node
        tree=Paths().visit(tree)
        executable=compile(tree,"<backup synthetic Drive>","exec")
        network=torch.nn.Linear(2,1)
        ns=dict(RUN_DIR=run,CACHE_DIR=cache,cache_index=pd.DataFrame([{"feature_path":str(cache/"x.npy"),"target_path":str(cache/"y.npy")}]),
                MODEL_CONFIG={"toy":True},TRAIN_RMS=np.ones((3,2)),model=network,
                context10_table=pd.DataFrame({"a":[1]}),
                get_ipython=lambda:types.SimpleNamespace(history_manager=types.SimpleNamespace(input_hist_raw=["","print('test')"])))
        with redirect_stdout(io.StringIO()):
            exec(executable,ns)
        folder=ns["SAVE12_DIR"]
        manifest=json.loads((folder/"backup_manifest.json").read_text(encoding="utf-8"))
        assert manifest["cache_saved"] and manifest["full_notebook_snapshot_saved"]
        assert manifest["status"]=="completed_with_warnings"
        assert len(manifest["warnings"])==1
        for row in manifest["files"]:
            assert hashlib.sha256((folder/row["path"]).read_bytes()).hexdigest()==row["sha256"]
        new_index=pd.read_csv(folder/"cache_index_drive.csv")
        assert Path(new_index.iloc[0].feature_path).is_file()
        np.testing.assert_array_equal(np.load(new_index.iloc[0].feature_path),np.load(cache/"x.npy"))
        saved=torch.load(folder/"model_runtime.pt",weights_only=True)
        for k,v in network.state_dict().items():
            torch.testing.assert_close(saved["model_state"][k],v)
        def fail(*a,**kw):
            raise TimeoutError("synthetic frontend timeout")
        colab._message.blocking_request=fail
        with redirect_stdout(io.StringIO()):
            exec(executable,ns)
        fallback=json.loads((ns["SAVE12_DIR"]/"backup_manifest.json").read_text(encoding="utf-8"))
        assert not fallback["full_notebook_snapshot_saved"]
        assert (ns["SAVE12_DIR"]/"executed_code_history.ipynb").is_file()
        assert len(fallback["warnings"])==2
        dest=folder/"artifacts/00_run1/test.json"
        try:
            ns["save12_copy"](run/"test.json",dest)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Overwrite not rejected")
    print("PASS: full cell on synthetic Drive; verified copies, cache paths, configs, model state, tables, notebook/history and manifests")
    print("PASS: pending files skipped with warning; notebook frontend failure falls back honestly; existing destination not overwritten")
    print("Not tested: live Colab frontend, Drive quota/throughput, 12 GiB cache transfer")


if __name__=="__main__":
    main()
