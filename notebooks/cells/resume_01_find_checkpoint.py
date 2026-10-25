from pathlib import Path

project = Path('/content/drive/MyDrive/ABC2027')
previous_baseline = project / 'training_reports/20261021T102934_656346Z/baseline_20261021T121809_411669Z'
expected_files = ['best.pt', 'best_val_probabilities.npz']

print('=== BASELINE ĐÃ GHI NHẬN TỪ LẦN TRAIN TRƯỚC ===')
print(previous_baseline)
for name in expected_files:
    path = previous_baseline / name
    print('OK' if path.is_file() else 'MISSING', name)

print('\n=== CHECKPOINT TRONG TRAINING_REPORTS ===')
root = project / 'training_reports'
checkpoints = sorted(root.rglob('best.pt')) if root.is_dir() else []
for path in checkpoints:
    print(f'{path.stat().st_size / 2**20:.2f} MiB | {path}')
if not checkpoints:
    print('Không tìm thấy best.pt trong training_reports.')

print('\n=== BACKUP CÓ MANIFEST ===')
root = project / 'session_backups'
manifests = sorted(root.glob('*/backup_manifest.json')) if root.is_dir() else []
for path in manifests:
    print(path)
if not manifests:
    print('Không tìm thấy backup_manifest.json.')
