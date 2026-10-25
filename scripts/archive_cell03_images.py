"""Archive the five human-supplied Cell 3 PNGs and embed them without execution.

Authored text changes, including notebook JSON, are applied via apply_patch.
Binary images are copied byte-for-byte. Existing unrelated notebook data is kept.
"""
import base64
import copy
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/eda/2026-10-21'
TEMP = Path('C:/Users/admin/AppData/Local/Temp')
SAMPLES = [
    ('bdc67414-9e18-4e7b-8b2e-7c65ec44496b', 'train_01_0055'),
    ('7c5279c0-0618-4cf9-9394-733ddbeb1a72', 'train_00_0021'),
    ('23cf64d3-a4eb-4575-a5b4-d97bc4dccd6c', 'train_01_0124'),
    ('a2ff5e7d-a15d-4981-bcdb-e66bd122790d', 'train_05_0105'),
    ('dd9b1f32-0993-46ff-84e7-31b3dcf233e0', 'train_03_0091'),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def apply_text_changes(changes):
    if '--verify-only' in sys.argv:
        assert all(before == after for _, before, after in changes), 'Archive update still required.'
        return
    patch = ['*** Begin Patch\n']
    for path, before, after in changes:
        if before == after:
            continue
        patch.append(f'*** Update File: {path.as_posix()}\n')
        diff = ''.join(list(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), n=3))[2:])
        patch.append(re.sub(r'^@@[^\n]*\n', '@@\n', diff, flags=re.MULTILINE))
    patch.append('*** End Patch\n')
    if len(patch) == 2:
        return
    if '--emit-patch' not in sys.argv:
        raise RuntimeError('Use --emit-patch and submit stdout to the apply_patch tool.')
    print(''.join(patch), end='')


def main():
    image_count = int(sys.argv[sys.argv.index('--image') + 1]) if '--image' in sys.argv else 5
    assert 1 <= image_count <= 5
    nb_path = ROOT / 'notebooks/analysis/01_eda.ipynb'
    manifest_path = ARCHIVE / 'archive_manifest.json'
    old_nb = nb_path.read_text(encoding='utf-8')
    old_manifest = manifest_path.read_text(encoding='utf-8')
    nb = json.loads(old_nb)
    before = copy.deepcopy(nb)
    manifest = json.loads(old_manifest)
    cell = next(c for c in nb['cells'] if c.get('id') == 'eda-03-signal-examples')
    provenance = cell['metadata']['abc2027_provenance']
    assert provenance['archive_id'] == '2026-10-21-user-colab-cell03'
    assert cell['outputs'][0]['output_type'] == 'stream'
    assert ''.join(cell['outputs'][0]['text']) == (ARCHIVE / 'cell03_colab_output.txt').read_text(encoding='utf-8')
    outputs, images = [], []
    for number, (identifier, sample) in enumerate(SAMPLES[:image_count], 1):
        source = TEMP / f'codex-clipboard-{identifier}.png'
        data = source.read_bytes()
        assert data[:8] == b'\x89PNG\r\n\x1a\n'
        width, height = struct.unpack('>II', data[16:24])
        dest = ARCHIVE / f'cell03_{number:02d}_{sample}.png'
        if dest.exists():
            assert dest.read_bytes() == data, f'Differing archive file: {dest}'
        else:
            shutil.copy2(source, dest)
        encoded = base64.b64encode(data).decode('ascii')
        outputs.append(dict(output_type='display_data', data={
            'image/png': [encoded[i:i + 1000] for i in range(0, len(encoded), 1000)],
            'text/plain': [f'User-supplied Cell 3 figure {number}: {sample}.']},
            metadata={'image/png': {'width': width, 'height': height}}))
        images.append(dict(source_attachment=source.name, archive_path=dest.relative_to(ROOT).as_posix(),
                           sha256=sha(data), bytes=len(data), width=width, height=height,
                           sample_id=sample, provenance='user-supplied PNG attachment; byte-for-byte copy'))
        manifest['files'][dest.name] = dict(sha256=sha(data), bytes=len(data))
    if len(cell['outputs']) > 1:
        assert cell['outputs'][1:] == outputs[:len(cell['outputs']) - 1], 'Existing image outputs differ; refusing overwrite.'
    cell['outputs'] = cell['outputs'][:1] + outputs
    provenance.update(figures_received=True, figure_count=image_count, images=images,
                      trailing_completion_message_received=False)
    # Keep capture_complete=False: no trailing status output or raw CSV/settings received.
    manifest['additional_captures']['eda-03-signal-examples'] = copy.deepcopy(provenance)
    manifest['notebook_presentation']['latest_capture'] = f'Cell 3 tables and {image_count} PNG attachments embedded; trailing status not received'
    for name in ['README.md', 'cell03_analysis.md']:
        data = (ARCHIVE / name).read_bytes()
        manifest['files'][name] = dict(sha256=sha(data), bytes=len(data))
    apply_text_changes([
        (nb_path, old_nb, json.dumps(nb, ensure_ascii=False, indent=1) + '\n'),
        (manifest_path, old_manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'),
    ])
    if '--emit-patch' in sys.argv:
        return
    saved = json.loads(nb_path.read_text(encoding='utf-8'))
    assert saved == nb
    for original, updated in zip(before['cells'], saved['cells']):
        if original.get('id') != cell['id']:
            assert original == updated
        else:
            assert original['source'] == updated['source']
            assert original['outputs'][0] == updated['outputs'][0]
            assert original['execution_count'] == updated['execution_count']
    for item, output in zip(images, cell['outputs'][1:]):
        assert sha(base64.b64decode(''.join(output['data']['image/png']))) == item['sha256']
    for name, info in manifest['files'].items():
        assert sha((ARCHIVE / name).read_bytes()) == info['sha256'], name
    print('Verified: five original PNGs archived and embedded; prior cells/text/source unchanged; archive hashes valid.')


if __name__ == '__main__':
    main()
