"""Synthetic artifact/official-matching/plot checks; never edit executed notebooks."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tmp/training08_testdeps'))
import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from build_ensemble_audit import sources, DESTINATION


def rejects(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError('Expected error')


def main():
    code = sources()
    notebook = json.loads(DESTINATION.read_text(encoding='utf-8'))
    assert [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'] == code
    for cell in code:
        ast.parse(cell)
    protected = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'notebooks').rglob('*.ipynb') if p != DESTINATION}
    spec = importlib.util.spec_from_file_location('official', ROOT / 'data/src/abc2027/evaluate.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    with tempfile.TemporaryDirectory(prefix='abc_ensemble_audit_') as tmp:
        root = Path(tmp)
        data, study, out = root / 'data', root / 'study', root / 'audit'
        bundle = study / 'selected_pipeline'
        bundle.mkdir(parents=True); out.mkdir()
        (data / 'src/abc2027').mkdir(parents=True)
        shutil.copyfile(ROOT / 'data/src/abc2027/evaluate.py', data / 'src/abc2027/evaluate.py')
        ns = dict(Path=Path, datetime=datetime, timezone=timezone, hashlib=hashlib, importlib=importlib, json=json,
                  math=math, h5py=h5py, np=np, pd=pd, torch=torch, plt=plt, lfilter=lfilter,
                  display=lambda x: None, DATA_ROOT=data, STUDY_DIR=study, BUNDLE_DIR=bundle, AUDIT_DIR=out,
                  VERIFY_VAL_RAW_HASHES=True, PLOT_SIGNAL=True, MAX_CASE_FIGURES=3,
                  PRED_COLUMNS=['stream_id', 't_start', 't_end', 'score'], official_evaluator=evaluator)
        tree = ast.parse(code[0])
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[]), 'helpers', 'exec'), ns)
        rows, counts, raw_hashes = [], {}, {}
        for s in range(2):
            sid, n = f'val_{s:02d}', 700
            counts[sid] = n
            folder = data / 'streams/val'; folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'stream_{s:02d}.h5'
            with h5py.File(path, 'w') as h:
                h['cir'] = np.random.default_rng(s).normal(0, .01, (3, n, 368)).astype(np.float32)
                h['t'] = np.arange(n) / 50
                h['radar_serials'] = [29171, 29444, 30722]
            raw_hashes[sid] = ns['audit_sha'](path)
            for j, (a, b, low) in enumerate([(2., 3., False), (6., 7., False), (10., 11., True)]):
                rows.append(dict(stream_id=sid, event_id=f'{sid}_g{j}', t_start=a, t_end=b,
                                 fall_type='Chute04' if j == 0 else 'Chute01', dataset='synthetic',
                                 ignore=False, quality='low' if low else 'normal', needs_review=False))
        pd.DataFrame(rows).to_csv(data / 'streams_events.csv', index=False)
        (data / 'streams_composition.csv').write_text('synthetic audit only\n', encoding='utf-8')
        source_hashes = {n: ns['audit_sha'](data / n) for n in ['streams_events.csv', 'streams_composition.csv', 'src/abc2027/evaluate.py']}
        ns['audit_json']({'source_sha256': source_hashes, 'raw_sha256': raw_hashes}, study / 'study.json')
        rms = np.ones((3, 2)).tolist()
        members, probabilities = [], []
        for i in range(6):
            context = i >= 4
            p = {sid: np.full(n, .01, np.float32) for sid, n in counts.items()}
            for sid in p:
                p[sid][100:150] = .95 if not context or sid == 'val_01' else .10
                p[sid][300:350] = .95 if context else .01
                p[sid][0:40] = .01 if context else .95
                p[sid][500:550] = .95
            state = {'synthetic_weight': torch.tensor([float(i)])}
            digest = hashlib.sha256()
            for name, tensor in state.items():
                digest.update(name.encode()); digest.update(tensor.numpy().tobytes())
            checkpoint = {'model_state': state, 'model_sha256': digest.hexdigest(), 'model_config': {'use_context': context},
                          'train_rms': rms, 'epoch': 12+i, 'context_scaler': {'mean': [0.], 'std': [1.]},
                          'probabilities': {sid: torch.from_numpy(v) for sid, v in p.items()}}
            path = bundle / f'member_{i:02d}.pt'; torch.save(checkpoint, path)
            members.append({'checkpoint': path.name, 'weight': .125 if context else .1875,
                            'model_sha256': digest.hexdigest(), 'sha256': ns['audit_sha'](path)})
            probabilities.append(p)
        decoder_e35 = dict(high_threshold=.8, low_threshold=.3, merge_gap_s=.4, min_duration_s=.2, score='mean_probability_over_final_interval')
        decoder_d08 = dict(high_threshold=.35, low_threshold=.2, merge_gap_s=.2, min_duration_s=.6, score='mean_probability_over_final_interval')
        fam = {'old_ensemble35': ns['audit_average'](probabilities[:4], [.25]*4),
               'context_mean': ns['audit_average'](probabilities[4:], [.5]*2),
               'old_plus_context_0.25': ns['audit_average'](probabilities, [.1875]*4+[.125]*2)}
        gt = evaluator.load_ground_truth(data / 'streams_events.csv', ignore_flagged=True)
        durations = {sid: n/50 for sid, n in counts.items()}
        metrics = []
        for family, p in fam.items():
            for label, decoder in [('D08', decoder_d08), ('E35', decoder_e35)]:
                predictions = [e for sid, values in sorted(p.items()) for e in ns['decode_probabilities'](values, sid, 50, decoder)]
                report = ns['write_and_score_events'](predictions, gt, durations, root / 'scratch.csv')
                metrics.append({'candidate': family, 'decoder': label, **ns['metric_row']('synthetic', report)})
                if family == 'old_plus_context_0.25' and label == 'E35':
                    selected_report = report
                    shutil.copyfile(root / 'scratch.csv', bundle / 'validation_predictions.csv')
        pd.DataFrame(metrics).to_csv(study / 'development_leaderboard.csv', index=False)
        np.savez_compressed(bundle / 'validation_probabilities.npz', **fam['old_plus_context_0.25'])
        pipeline = {'version': 'context_state_bundle_v1', 'candidate': 'old_plus_context_0.25__E35', 'members': members,
                    'evaluator_sha256': source_hashes['src/abc2027/evaluate.py'], 'train_rms': rms,
                    'context_scaler': {'mean': [0.], 'std': [1.]}, 'decoder': decoder_e35, 'report': selected_report,
                    'preprocess': {'ema_tau_s': 3.}}
        ns['audit_json'](pipeline, bundle / 'pipeline.json')
        ns['audit_json']({'sha256': {p.name: ns['audit_sha'](p) for p in bundle.iterdir()}}, bundle / 'artifact_manifest.json')
        source_before = {p: ns['audit_sha'](p) for p in list(data.rglob('*'))+list(study.rglob('*')) if p.is_file()}
        with redirect_stdout(io.StringIO()):
            for source in code[1:]:
                exec(source, ns)
        assert len(ns['METRICS']) == 6 and len(ns['GT_AUDIT']) == 6*2*4
        assert len(ns['TRANSITIONS']) == 5*2*4
        assert {'gained_TP', 'lost_TP', 'kept_TP', 'still_FN'}.issubset(set(ns['TRANSITIONS']['transition']))
        assert ns['PRED_AUDIT']['status'].eq('IGNORED').any() and ns['PRED_AUDIT']['status'].eq('FP').any()
        assert (out / 'README.md').is_file() and len(list(out.glob('case_*.png'))) == 3
        assert all(ns['audit_sha'](p) == digest for p, digest in source_before.items())
        # Explicit evaluable-first precedence and duplicate/competition handling.
        test_gt = [dict(stream_id='val_00', t_start=2., t_end=3., ignore=False),
                   dict(stream_id='val_00', t_start=2., t_end=3., ignore=True)]
        test_pred = [dict(stream_id='val_00', t_start=2., t_end=3., score=.9, t_alarm=None),
                     dict(stream_id='val_00', t_start=2., t_end=3., score=.8, t_alarm=None)]
        meta = {('val_00', 2., 3.): {'event_id': 'overlap', 'fall_type': 'Chute04'}}
        p = {'val_00': probabilities[0]['val_00']}
        g, pred = ns['audit_event_tables']('test', p, test_pred, test_gt, {'val_00': 14.}, decoder_d08, meta, [p], [1.])
        assert g['tp'].eq(1).all() and pred['status'].eq('TP').sum() == 2 and pred['status'].eq('IGNORED').sum() == 2
        g, pred = ns['audit_event_tables']('test', p, test_pred, test_gt[:1], {'val_00': 14.}, decoder_d08, meta, [p], [1.])
        assert pred['reason'].eq('competition_or_duplicate').sum() == 2
        # Empty predictions retain valid table schemas for all-FN models.
        g, pred = ns['audit_event_tables']('empty', p, [], test_gt, {'val_00': 14.}, decoder_d08, meta, [p], [1.])
        assert g['tp'].eq(0).all() and pred.empty and {'tiou', 'status', 'candidate'}.issubset(pred.columns)
        preview = ROOT / 'tmp/ensemble_audit_preview.png'
        preview.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sorted(out.glob('case_*.png'))[0], preview)
        (bundle / 'member_00.pt').write_bytes(b'corrupt')
        with redirect_stdout(io.StringIO()):
            rejects(lambda: exec(code[1], ns), IOError)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in protected.items())
    print('PASS: notebook/source parity, all existing notebooks and source artifacts unchanged')
    print('PASS: 6-member reconstruction, probability/CSV/leaderboard/evaluator parity, checksum rejection')
    print('PASS: official TP/FP/FN and evaluable-first ignore; transitions, duplicate FP, all-FN case')
    print('PASS: same-GT boundary report, type/stream diagnostics, real-signal processing code and large figures on synthetic fixture')
    print('NOT RUN: actual Drive artifacts or real-data findings; run the new notebook in Colab')


if __name__ == '__main__':
    main()
