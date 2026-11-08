"""Build a portable, allowlisted supplementary tree without editing historical notebooks."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

from build_submission083 import library
from build_latest_083204_train import sources

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'supplementary'


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def main():
    DEST.mkdir(exist_ok=True)
    # Generated scientific inference is the tested submission library, not rewritten math.
    code = library()
    ast.parse(code)
    save(DEST / 'src/inference.py', code)
    original = sources()
    bootstrap_names = {'LATEST_CODE_BUNDLE', 'LATEST_BOOTSTRAP', 'LATEST_REPRODUCTION_SOURCE',
                       'RETRAIN_CODE_BUNDLE', 'RETRAIN_BOOTSTRAP', 'RETRAIN_REPRODUCTION_SOURCE'}
    tree = ast.parse(original[0])
    lines = original[0].splitlines(True)
    ranges = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in bootstrap_names for t in n.targets):
            ranges.extend(range(n.lineno - 1, n.end_lineno))
    setup = ''.join(line for i, line in enumerate(lines) if i not in set(ranges))
    drive = 'from google.colab import drive\n\nif not Path("/content/drive/MyDrive").is_dir():\n    drive.mount("/content/drive")\n'
    assert setup.count(drive) == 1
    setup = setup.replace(drive, '')
    setup = setup.replace('DATA_ROOT = Path("/content/drive/MyDrive/ABC2027/data_abc")', 'DATA_ROOT = PORTABLE_DATA_ROOT')
    setup = setup.replace('RETRAIN_TAG = "latest_083204_v1"', 'RETRAIN_TAG = PORTABLE_RUN_TAG')
    original[0] = setup
    names = ['setup', 'signal_cache', 'backbone', 'evaluation', 'train_base', 'export_base',
             'context_features_cache', 'context_model', 'context_training_definitions', 'train_context', 'export_fusion']
    source_map = []
    for i, (name, text) in enumerate(zip(names, original), 1):
        text = text.replace('DATA_ROOT.parent', 'PORTABLE_OUTPUT_ROOT')
        text = text.replace('"historical_recipe_reference": .8320395738203957', '"historical_recipe_reference": .8320413436692506')
        text = text.replace('Path("/content") / ("abc2027_ignored_"', 'PORTABLE_CACHE_ROOT / ("abc2027_ignored_"')
        # Generated legacy restore notebooks are conveniences only; remove their Colab dependency.
        text = text.replace('from google.colab import drive\nif not Path("/content/drive/MyDrive").is_dir():\n    drive.mount("/content/drive")\n', '')
        text = text.replace('from google.colab import drive\nif not Path("/content/drive/MyDrive").is_dir(): drive.mount("/content/drive")\n', '')
        ast.parse(text)
        relative = f'training_steps/{i:02d}_{name}.py'
        save(DEST / relative, text)
        source_map.append({'step': relative, 'sha256': hashlib.sha256(text.encode()).hexdigest()})
    save(DEST / 'reference/training_source_map.json', json.dumps(source_map, indent=2))
    bundle = ROOT / 'artifacts/best_083204/selected_event_pipeline'
    target = DEST / 'checkpoints/best_083204'
    # A legacy manifest seals one .pyc: keep the immutable bundle verbatim.
    shutil.copytree(bundle, target, dirs_exist_ok=True)
    for filename in ['evaluate.py']:
        dest = DEST / 'third_party/abc2027' / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / filename, dest)
    shutil.copy2(ROOT / 'data/LICENSE', DEST / 'third_party/abc2027/LICENSE')
    policy = json.loads((bundle / 'selected_policy.json').read_text())
    pipe = json.loads((bundle / 'base_models/pipeline.json').read_text())
    save(DEST / 'reference/validation_report.json', json.dumps(policy['report'], indent=2))
    save(DEST / 'configs/inference.json', json.dumps({
        'bundle': 'checkpoints/best_083204', 'batch_size': 8, 'rate_hz': 50,
        'policy': policy['policy'], 'members': pipe['members'],
        'preprocess': pipe['preprocess'], 'context_spec': pipe['context_spec'],
        'reference_mean_f1': policy['report']['ranking_score']['f1_mean'],
        'alarm_convention': 't_alarm=t_start; offline, not measured online latency'}, indent=2))
    # Notebook wrappers invoke the same CLI: no duplicated algorithm or hidden state.
    for filename, command, title in [
        ('01_reproduce.ipynb', ['validate', '--data-root', 'DATA_ROOT', '--output', 'results/validation'], 'Reproduce the saved six-model development result'),
        ('02_train_from_scratch.ipynb', ['train', '--data-root', 'DATA_ROOT', '--output', 'results/training'], 'Train six models from scratch; actual scores may differ')]:
        script = 'train.py' if command[0] == 'train' else 'run.py'
        args = command[1:] if script == 'train.py' else command
        pyargs = repr(args).replace("'DATA_ROOT'", 'str(DATA_ROOT)')
        source = ('from pathlib import Path\nimport subprocess, sys\n'
                  'PACKAGE = Path.cwd()\nif not (PACKAGE / "run.py").exists(): PACKAGE = PACKAGE.parent\n'
                  'DATA_ROOT = Path("/path/to/official/data")  # EDIT THIS\n'
                  f'subprocess.run([sys.executable, str(PACKAGE / "{script}"), *{pyargs}], cwd=PACKAGE, check=True)\n')
        nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'name':'python3','language':'python','display_name':'Python 3'}},
              'cells': [{'cell_type':'markdown','id':'intro','metadata':{},'source':[f'# {title}\nInstall dependencies from README first. Run from the extracted package; edit DATA_ROOT.\n']},
                        {'cell_type':'code','id':'run','metadata':{},'execution_count':None,'outputs':[],'source':source.splitlines(True)}]}
        save(DEST / 'notebooks' / filename, json.dumps(nb, indent=1))
    print('Built portable inference, 11 readable training stages, notebooks and immutable checkpoint bundle.')


if __name__ == '__main__':
    main()
