import ast
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'notebooks/cells/training03_model_smoke.py').read_text(encoding='utf-8')


def main():
    torch.set_num_threads(2)
    compile(SOURCE, '<training cell 3>', 'exec')
    assert not any(line.lstrip().startswith('#') for line in SOURCE.splitlines())
    notebook = json.loads((ROOT / 'notebooks/02_Training_Colab.ipynb').read_text(encoding='utf-8'))
    assert len(notebook['cells']) >= 3
    assert ''.join(notebook['cells'][2]['source']).rstrip() == SOURCE.rstrip()
    assert notebook['cells'][1]['outputs']
    with tempfile.TemporaryDirectory(prefix='abc2027_training03_verify_') as folder:
        temp_dir = Path(folder)
        rng = np.random.default_rng(2027)
        rows, gt = [], []
        for sid, n in [('train_00', 600), ('train_01', 750), ('val_00', 515), ('val_01', 237)]:
            features = rng.normal(0., .0002, size=(n, 3, 2, 368)).astype(np.float32)
            labels = np.zeros(n, dtype=np.int8)
            labels[150:400] = -1
            for start, end in [(5, 55), (n - 55, n - 5)]:
                labels[start:end] = 1
                gt.append(dict(stream_id=sid, t_start=start / 50, t_end=end / 50, ignore=False))
            np.save(temp_dir / f'{sid}_features.npy', features)
            np.save(temp_dir / f'{sid}_targets.npy', labels)
            rows.append(dict(
                split=sid.split('_')[0], stream_id=sid, frames=n,
                feature_path=str(temp_dir / f'{sid}_features.npy'),
                target_path=str(temp_dir / f'{sid}_targets.npy'),
            ))
        ns = dict(
            np=np, pd=pd, torch=torch, Path=Path, math=math, json=json,
            cache_index=pd.DataFrame(rows), gt_records=gt, TRAIN_RMS=np.full((3, 2), 1e-4),
            RUN_DIR=temp_dir, DEVICE=torch.device('cpu'), SEED=2027, RATE_HZ=50.,
            display=lambda value: None,
        )
        with redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, '<training cell 3 synthetic CPU smoke>', 'exec'), ns)
        report = ns['smoke_report']
        assert report['optimizer_steps'] == 0
        assert report['gradient_norm'] > 0 and np.isfinite(report['gradient_norm'])
        assert report['x_shape'] == [8, 3, 2, 400, 368]
        assert report['logits_shape'] == [8, 400] and report['y_shape'] == [8, 200]
        assert report['batch']['event_windows'] == report['batch']['uniform_windows'] == 4
        model = ns['model']
        assert all(parameter.grad is None for parameter in model.parameters())
        dataset = ns['train_ds']
        assert {row['split'] for row in dataset.rows} == {'train'}
        assert all(event['stream_id'].startswith('train_') for event in dataset.events)
        first = dataset[0]
        repeat = dataset[0]
        torch.testing.assert_close(first['x'], repeat['x'])
        assert first['core_start'] == repeat['core_start']
        for i in range(24):
            sample = dataset[i]
            if i % 2 == 0:
                assert (sample['y'] == 1).any()
            else:
                assert (sample['y'] >= 0).any()
        starts = [dataset[i]['core_start'] for i in range(0, 48, 2)]
        assert 0 in starts
        assert any(start == dataset.by_id[dataset[i]['stream_id']]['frames'] - 200 for i, start in zip(range(0, 48, 2), starts))
        dataset.set_epoch(1)
        assert any(dataset[i]['core_start'] != starts[i // 2] for i in range(0, 48, 2))
        val = ns['val_ds']
        for row in val.rows:
            coverage = np.zeros(row['frames'], dtype=np.int32)
            for i, (sid, start, length) in enumerate(val.grid):
                if sid != row['stream_id']:
                    continue
                sample = val[i]
                coverage[start:start + length] += 1
                assert sample['x'].shape == (3, 2, 400, 368)
                if length < 200:
                    assert (sample['y'][length:] == -1).all()
            np.testing.assert_array_equal(coverage, np.ones_like(coverage))
        grid_before = list(val.grid)
        empty_labels_val = ns['StreamWindowDataset'](ns['cache_index'], [], 'val', ns['TRAIN_RMS'])
        assert empty_labels_val.grid == grid_before
        first_val = val[0]
        assert (first_val['x'][:, :, :100] == 0).all()
        for i, (sid, start, length) in enumerate(val.grid):
            if sid == 'val_00' and start == 200:
                sample = val[i]
                raw = val.features[sid][100:500]
                expected = np.arcsinh(raw / val.scales[None, :, :, None]).transpose(1, 2, 0, 3)
                np.testing.assert_allclose(sample['x'].numpy(), expected, rtol=1e-6)
        logits = torch.zeros(2, 400, requires_grad=True)
        target = torch.zeros(2, 200, dtype=torch.long)
        target[:, 20:50] = -1
        loss = ns['masked_core_bce'](logits, target)
        loss.backward()
        assert (logits.grad[:, :100] == 0).all() and (logits.grad[:, 300:] == 0).all()
        assert (logits.grad[:, 120:150] == 0).all()
        with torch.no_grad():
            logits[:, 120:150] = 1000
        torch.testing.assert_close(ns['masked_core_bce'](logits, target), loss.detach())
        blank_loss = ns['masked_core_bce'](torch.zeros(2, 400, requires_grad=True), torch.full((2, 200), -1))
        assert blank_loss.item() == 0
        blank_loss.backward()
        model.eval()
        x = first['x'].unsqueeze(0)
        altered = x.clone()
        altered[:, :, :, :20] += 100
        altered[:, :, :, 380:] -= 100
        with torch.no_grad():
            pred = model(x)
            pred_altered = model(altered)
        torch.testing.assert_close(pred[:, 100:300], pred_altered[:, 100:300], atol=1e-6, rtol=1e-6)
        assert (temp_dir / 'model_config.json').is_file()
        assert (temp_dir / 'gpu_smoke_test.json').is_file()
        for obj in [dataset, val, empty_labels_val]:
            for mapping in list(obj.features.values()) + list(obj.targets.values()):
                mapping._mmap.close()
        report_text = json.dumps(report, indent=2)
    print('PASS: syntax, no-comments, notebook source parity and archived previous output')
    print('PASS: full synthetic CPU forward/backward; finite loss/gradients; no optimizer step')
    print('PASS: deterministic epoch-aware train sampling, four event/four uniform per batch, edge events retained')
    print('PASS: validation covers every frame once, grid independent of labels, padding and axis order')
    print('PASS: ignored/context frames have zero loss gradient; masked-only loss is safe')
    print('PASS: perturbations outside temporal receptive field do not affect scored core')
    print(report_text)
    print('Not tested: user cache on Colab, GPU compatibility, convergence or event F1')


if __name__ == '__main__':
    main()
