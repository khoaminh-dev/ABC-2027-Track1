"""Portable CLI for the frozen 0.8320413436692506 development system."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True  # Do not alter the immutable historical bundle.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(root):
    count = 0
    parents = [root, root / 'base_models'] if (root / 'base_models').is_dir() else [root]
    for parent in parents:
        manifest = json.loads((parent / 'artifact_manifest.json').read_text(encoding='utf-8'))
        for name, digest in manifest['sha256'].items():
            p = (parent / name).resolve()
            if not p.is_relative_to(parent.resolve()) or not p.is_file() or sha(p) != digest:
                raise ValueError(f'Missing/changed sealed artifact: {name}')
            count += 1
    print(f'PASS: {count} manifest entries; checkpoint files unchanged.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'validate', 'predict'])
    p.add_argument('--bundle', type=Path, default=ROOT / 'checkpoints/best_083204')
    p.add_argument('--data-root', type=Path)
    p.add_argument('--streams', type=Path, help='Official test directory containing stream_00.h5..stream_04.h5')
    p.add_argument('--output', type=Path, default=ROOT / 'results/validation')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--bundle-kind', choices=['historical', 'trained'], default='historical')
    args = p.parse_args()
    verify(args.bundle)
    if args.command == 'verify':
        return
    import inference as lib
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: install the documented CUDA wheel or use --device cpu (slow).')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.bundle_kind == 'historical':
        bundle, rule, evaluator = lib.sub_load(args.bundle, args.device)
    else:
        import importlib.util
        bundle = lib.ctx_load_bundle(args.bundle, args.device)
        pipeline = bundle['pipeline']
        if pipeline['event_fusion']['candidate'] != lib.SUB_CANDIDATE:
            raise ValueError('Unsupported retrained fusion policy')
        if len(bundle['networks']) != 6 or sum(m.use_context for m,_ in bundle['networks']) != 2:
            raise ValueError('Expected four base plus two context networks')
        rule = {'report': pipeline['report']}
        spec = importlib.util.spec_from_file_location('retrained_official', args.bundle / 'evaluate.py')
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
    contract = {'source_manifest_sha256': sha(args.bundle / 'artifact_manifest.json'),
                'implementation_sha256': sha(ROOT / 'src/inference.py'),
                'runtime': {'python': platform.python_version(), 'torch': str(torch.__version__),
                            'numpy': lib.np.__version__, 'scipy': __import__('scipy').__version__,
                            'h5py': lib.h5py.__version__, 'cuda': torch.version.cuda,
                            'cudnn': torch.backends.cudnn.version(), 'device': args.device,
                            'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
                            'batch_size': 8, 'tf32': False}}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'validate':
        if not args.data_root:
            p.error('--data-root is required for validation')
        folder = args.data_root / 'streams/val'
        if sha(args.data_root / 'src/abc2027/evaluate.py') != sha(args.bundle / 'evaluate.py'):
            raise ValueError('Dataset evaluator differs from the sealed reference version.')
    else:
        if not args.streams or args.streams.name != 'test':
            p.error('--streams must point to the official test directory')
        folder = args.streams
    paths = sorted(folder.glob('stream_*.h5'))
    if [f.name for f in paths] != [f'stream_{i:02d}.h5' for i in range(5)]:
        raise ValueError('Exactly five official streams required.')
    start = time.monotonic()
    lib.sub_json(contract, args.output / 'runtime_contract.json')
    members, durations, coverage = lib.sub_predict_resume(bundle, paths, args.output / 'members', contract)
    if args.command == 'validate':
        lib.sub_verify_validation(bundle, rule, args.bundle, members, durations, args.output, evaluator, args.data_root)
    predictions, decisions = lib.sub_fuse(bundle, members)
    frame = lib.pd.DataFrame(predictions, columns=['stream_id','t_start','t_end','score'])
    frame['t_alarm'] = frame['t_start']
    out = args.output / ('test_submission.csv' if args.command == 'predict' else 'validation_5columns.csv')
    pending = out.with_suffix('.pending.csv')
    frame.to_csv(pending, index=False)
    evaluator.validate_predictions(pending, durations)
    if out.exists() and sha(out) != sha(pending):
        raise FileExistsError('Use a new output folder; refusing to overwrite different predictions.')
    pending.replace(out)
    lib.pd.DataFrame(decisions).to_csv(args.output / 'proposal_decisions.csv', index=False)
    lib.pd.DataFrame(coverage).to_csv(args.output / 'coverage.csv', index=False)
    lib.sub_json({'status':'PASS','command':args.command,'elapsed_seconds':time.monotonic()-start,
                  'csv_sha256':sha(out),'events':len(frame),'optimizer_steps':0,
                  'test_score':None,'alarm_semantics':'offline t_alarm=t_start'}, args.output / 'completion.json')
    print(f'PASS: {out}; {len(frame)} events. No automatic submission.')


if __name__ == '__main__':
    main()
