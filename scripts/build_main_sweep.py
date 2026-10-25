"""Mechanically assemble self-contained Colab cells, preserving cells 1–2."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'notebooks/experiments/01_cnn_tcn_sweep.ipynb'
original = NB.read_bytes()
nb = json.loads(original)
preserved = nb['cells'][:2]
backup = ROOT / 'reports/training/main_before_sweep.ipynb'
if not backup.exists():
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(NB, backup)

def read(name):
    return (ROOT / 'notebooks/cells' / name).read_text(encoding='utf-8')

cache = read('training02_prepare_cache.py')
model = read('training03_model_smoke.py')
evaluation = read('training04_evaluation_pipeline.py').split('model_hash_before =')[0]
evaluation += '\ncontract_tests.to_csv(EVAL4_DIR / "contract_tests.csv", index=False)\n'
engine = read('training06_baseline_fit.py').split('if BASELINE_RESUME_FROM is None:')[0]
engine = engine.replace('BASELINE_RESUME_FROM = globals().get("BASELINE_RESUME_FROM", None)', '')
engine = engine.replace('loss = masked_core_bce(network(x), y)', '''logits = network(x)[:, CONTEXT:CONTEXT + CORE_FRAMES]
                valid = y >= 0
                element_loss = F.binary_cross_entropy_with_logits(
                    logits.float(), y.clamp_min(0).float(), reduction="none",
                    pos_weight=torch.tensor(config["positive_weight"], device=DEVICE),
                )
                loss = (element_loss * valid).sum() / valid.sum().clamp_min(1)''')
engine = engine.replace('del x, y, loss, gradient_norm', 'del x, y, loss, gradient_norm, logits, valid, element_loss')
engine = engine.replace('if batch_index % config["progress_every_batches"] == 0 or batch_index == len(train_batches):', 'if config.get("verbose_batches", False) and batch_index % config["progress_every_batches"] == 0:')
engine = engine.replace('            print(f"Epoch {epoch:02d} | validation toàn bộ stream...", flush=True)\n', '')
engine = engine.replace('"initial_model_sha256": initial_hash, "parameters":', '"initial_model_sha256": initial_hash, "study_runtime": STUDY_RUNTIME, "parameters":')
engine = engine.replace('"minimum_epochs": 10,', '"minimum_epochs": 10,\n    "positive_weight": 1.0,')

runner = read('main_sweep_train.py')
search = read('main_sweep_search.py')
code_sources = [cache, model, evaluation, engine + '\n' + runner, search]
code_hash = hashlib.sha256('\n'.join(code_sources).encode()).hexdigest()
prefix = f'SWEEP_IMPLEMENTATION_SHA256 = "{code_hash}"\n'
code_sources[3] = prefix + code_sources[3]
for source in code_sources:
    ast.parse(source)
nb['cells'] = preserved + [
    {'cell_type': 'code', 'execution_count': None, 'id': f'fresh-sweep-{i}',
     'metadata': {}, 'outputs': [], 'source': source.splitlines(keepends=True)}
    for i, source in enumerate(code_sources, 3)
]
NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
check = json.loads(NB.read_text(encoding='utf-8'))
assert check['cells'][:2] == preserved
print(f'PASS: {len(check["cells"])} cells; first two preserved; backup={backup}')
