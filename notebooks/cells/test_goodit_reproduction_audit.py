import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types

import torch

ROOT = Path(__file__).resolve().parents[2]
source = (ROOT / 'notebooks/cells/goodit01_reproduction_audit.py').read_text(encoding='utf-8')
compile(source, 'goodit_audit', 'exec')
nb = json.loads((ROOT / 'notebooks/04_GoodIT_Reproduction_Colab.ipynb').read_text(encoding='utf-8'))
assert ''.join(nb['cells'][1]['source']) == source
assert len([c for c in nb['cells'] if c['cell_type'] == 'code']) == 1

class HeaderOnlyFile:
    def __init__(self, path, mode):
        assert Path(path).is_file() and mode == 'r'
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def __getitem__(self, key):
        assert key == 'cir'
        return types.SimpleNamespace(shape=(3, 1000, 368))

old_modules = {k: sys.modules.get(k) for k in ['h5py', 'IPython', 'IPython.display']}
h5 = types.ModuleType('h5py')
h5.File = HeaderOnlyFile
display_module = types.ModuleType('IPython.display')
display_module.display = lambda *args, **kwargs: None
ipython = types.ModuleType('IPython')
ipython.display = display_module
sys.modules.update({'h5py': h5, 'IPython': ipython, 'IPython.display': display_module})
torch.set_num_threads(2)
try:
    with tempfile.TemporaryDirectory(prefix='abc_goodit_audit_') as temp:
        data = Path(temp) / 'data'
        for split in ['train', 'val']:
            folder = data / 'streams' / split
            folder.mkdir(parents=True)
            (folder / 'stream_00.h5').touch()
        for name in ['README.md', 'streams_events.csv', 'streams_composition.csv', 'src/abc2027/evaluate.py']:
            target = data / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('synthetic fixture', encoding='utf-8')
        before = torch.get_rng_state().clone()
        env = {'GOODIT_DATA_ROOT': data}
        exec(compile(source, 'goodit_audit', 'exec'), env)
        assert torch.equal(before, torch.get_rng_state())
        audit = json.loads((env['GOODIT_AUDIT_DIR'] / 'audit.json').read_text(encoding='utf-8'))
        assert audit['smoke_test']['optimizer_steps'] == 0
        assert audit['smoke_test']['forward_backward_pass']
        assert audit['smoke_test']['output_logits'] == [1, 2]
        assert env['goodit_trace'][-1] == dict(layer='Conv6', channels=128, time=12, range=3)
        assert env['goodit_shapes']['paper_bin_count_matches'].eq(False).all()
        network = env['GoodITFigureCNN']()
        try:
            network(torch.zeros(1, 3, 750, 368))
        except ValueError:
            pass
        else:
            raise AssertionError('Silent 368-bin adaptation')
        print('PASS: synthetic forward/backward, shape trace, no optimizer, strict 184 bins, RNG preserved, audit outputs; HDF5 header IO mocked, not real CIR execution.')
finally:
    for k, value in old_modules.items():
        if value is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = value
