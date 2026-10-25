"""Preserve the user's Cell 5 attachments and emit a notebook/manifest patch."""
import base64
import copy
import json
from pathlib import Path
import struct
import sys

from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/eda/2026-10-21'
TEXT_SOURCE = Path('C:/Users/admin/.codex/attachments/fc8e965c-c99b-4d61-9ab0-9ed58771b45e/Pasted text.txt')
IMAGE_SOURCE = Path('C:/Users/admin/AppData/Local/Temp/codex-clipboard-72bb9d24-7bdc-4022-87f3-c6197bcc8285.png')


def main():
    text_path = ARCHIVE / 'cell05_colab_output.txt'
    image_path = ARCHIVE / 'cell05_plot_original.png'
    text_bytes = preserved_copy(TEXT_SOURCE, text_path)
    image_bytes = preserved_copy(IMAGE_SOURCE, image_path)
    raw = text_bytes.decode('utf-8')
    assert image_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    width, height = struct.unpack('>II', image_bytes[16:24])
    split_at = raw.index('=== GIỚI HẠN VÀ LƯU TRỮ ===')
    encoded = base64.b64encode(image_bytes).decode('ascii')
    outputs = [dict(output_type='stream', name='stdout', text=raw[:split_at].splitlines(True)),
        dict(output_type='display_data', data={
            'image/png': [encoded[i:i+1000] for i in range(0, len(encoded), 1000)],
            'text/plain': ['Original user-supplied Cell 5 repeat/junction plot.']},
            metadata={'image/png': {'width': width, 'height': height}}),
        dict(output_type='stream', name='stdout', text=raw[split_at:].splitlines(True))]
    nb_path = ROOT / 'notebooks/analysis/01_eda.ipynb'
    manifest_path = ARCHIVE / 'archive_manifest.json'
    old_nb = nb_path.read_text(encoding='utf-8')
    old_manifest = manifest_path.read_text(encoding='utf-8')
    nb = json.loads(old_nb)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb['cells'] if c.get('id') == 'eda-05-repeats-and-junctions')
    assert not cell['outputs'] or cell['outputs'] == outputs, 'Cell 5 already has differing output.'
    cell.update(outputs=outputs, execution_count=None)
    provenance = dict(capture_kind='user_provided_colab_capture',
        archive_id='2026-10-21-user-colab-cell05', recorded_date='2026-10-21', timezone='Asia/Saigon',
        execution_time=None, execution_count_known=False, capture_complete=True,
        raw_csv_settings_received=False, text_source=text_path.relative_to(ROOT).as_posix(),
        text_sha256=sha(text_bytes), original_text_attachment=str(TEXT_SOURCE),
        table_format='Original pasted text attachment; displayed rounding; no original HTML',
        image_source=image_path.relative_to(ROOT).as_posix(), image_sha256=sha(image_bytes),
        original_image_attachment=IMAGE_SOURCE.name, image_pixels=dict(width=width, height=height),
        reported_colab_save_path='/content/drive/MyDrive/ABC2027/eda_reports/cell05_20261021_141952_689158',
        source_code_sha256_at_import=sha(''.join(cell['source']).encode('utf-8')),
        output_reconstruction='Original pasted text split before final status; PNG embedded there; not agent-run Colab.')
    cell.setdefault('metadata', {})['abc2027_provenance'] = provenance
    manifest = json.loads(old_manifest)
    manifest['additional_captures'][cell['id']] = provenance
    manifest['notebook_sources_sha256'][cell['id']] = provenance['source_code_sha256_at_import']
    manifest['notebook_presentation']['latest_capture'] = 'Cell 5 complete pasted text and PNG; original CSV/settings/ipynb not received'
    for name in ['cell05_colab_output.txt', 'cell05_plot_original.png', 'cell05_analysis.md', 'README.md']:
        data = (ARCHIVE / name).read_bytes()
        manifest['files'][name] = dict(sha256=sha(data), bytes=len(data))
    apply_text_changes([
        (nb_path, old_nb, json.dumps(nb, ensure_ascii=False, indent=1) + '\n'),
        (manifest_path, old_manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')])
    if '--emit-patch' in sys.argv:
        return
    saved = json.loads(nb_path.read_text(encoding='utf-8'))
    assert saved == nb
    for old, new in zip(before['cells'], saved['cells']):
        if old['id'] != cell['id']:
            assert old == new
        else:
            assert old['source'] == new['source']
    assert base64.b64decode(''.join(cell['outputs'][1]['data']['image/png'])) == image_bytes
    assert ''.join(cell['outputs'][0]['text']) + ''.join(cell['outputs'][2]['text']) == raw
    for name, info in manifest['files'].items():
        assert sha((ARCHIVE / name).read_bytes()) == info['sha256'], name
    for c in saved['cells']:
        if c['id'] in manifest['notebook_sources_sha256']:
            assert sha(''.join(c['source']).encode('utf-8')) == manifest['notebook_sources_sha256'][c['id']]
    print('Verified: Cell 5 original text/image archived and embedded; source and evidence hashes valid.')


if __name__ == '__main__':
    main()
