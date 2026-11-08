"""Execute the fixed six-member recipe without Colab or historical weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--run-tag', default='supplementary_repeat_01')
    parser.add_argument('--check-only', action='store_true', help='Compile recipe and validate required input paths; no training')
    args = parser.parse_args()
    paths = sorted((ROOT / 'training_steps').glob('*.py'))
    if len(paths) != 11:
        raise ValueError('Incomplete training recipe')
    for path in paths:
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
    required = ['README.md','sample_submission.csv','streams_events.csv','streams_composition.csv','src/abc2027/evaluate.py']
    required += [f'streams/{split}/stream_{i:02d}.h5' for split,n in [('train',13),('val',5)] for i in range(n)]
    for name in required:
        if not (args.data_root / name).is_file():
            raise FileNotFoundError(args.data_root / name)
    if args.check_only:
        print('PASS: 11 stages compile and required official inputs exist. No training performed.')
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Full scratch training requires CUDA; see README.')
    # Keep the original recipe numerical settings; never force an old score.
    torch.set_num_threads(2)
    output = args.output.resolve()
    cache = (args.cache or output / 'scratch_cache').resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(''.join(path.read_text(encoding='utf-8') for path in paths).encode()).hexdigest()
    ns = {'__name__':'__main__','PORTABLE_DATA_ROOT':args.data_root.resolve(),
          'PORTABLE_OUTPUT_ROOT':output, 'PORTABLE_CACHE_ROOT':cache,'PORTABLE_RUN_TAG':args.run_tag}
    # Full self-contained reproduction snapshot including actual run paths.
    prefix = ('from pathlib import Path\n'
              f'PORTABLE_DATA_ROOT=Path({str(args.data_root.resolve())!r})\n'
              f'PORTABLE_OUTPUT_ROOT=Path({str(output)!r})\n'
              f'PORTABLE_CACHE_ROOT=Path({str(cache)!r})\n'
              f'PORTABLE_RUN_TAG={args.run_tag!r}\n'
              'PORTABLE_OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)\nPORTABLE_CACHE_ROOT.mkdir(parents=True,exist_ok=True)\n')
    parts = [path.read_text(encoding='utf-8') for path in paths]
    parts[0] += f'\nRETRAIN_IMPLEMENTATION_SHA256 = CTX_IMPLEMENTATION_SHA256 = LATEST_IMPLEMENTATION_SHA256 = {digest!r}\n'
    body = '\n\n'.join(parts)
    reproduction = (prefix + '\nLATEST_REPRODUCTION_SOURCE = RETRAIN_REPRODUCTION_SOURCE = Path(__file__).read_text(encoding="utf-8")\n'
                    + body)
    ns.update(LATEST_REPRODUCTION_SOURCE=reproduction, RETRAIN_REPRODUCTION_SOURCE=reproduction)
    (output / 'portable_recipe.json').write_text(json.dumps({'sha256':digest,'tag':args.run_tag,'steps':[p.name for p in paths]},indent=2))
    for i,path in enumerate(paths,1):
        print(f'=== Stage {i}/11: {path.stem} ===', flush=True)
        exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), ns)
        if i == 1:
            for key in ['RETRAIN_IMPLEMENTATION_SHA256','CTX_IMPLEMENTATION_SHA256','LATEST_IMPLEMENTATION_SHA256']:
                ns[key] = digest
    print('Training complete. Use the actual report from the newly exported selected_pipeline; no guaranteed exact historic F1.')


if __name__ == '__main__':
    main()
