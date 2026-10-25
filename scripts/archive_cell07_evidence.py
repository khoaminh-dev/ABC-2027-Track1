"""Preserve supplied Cell 7 text and both original PNGs, received in two turns."""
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
TEXT_SOURCE = Path('C:/Users/admin/.codex/attachments/a5f3f34a-af5d-4dfc-8722-c1b593fc1233/Pasted text.txt')
IMAGE_SOURCE = Path('C:/Users/admin/AppData/Local/Temp/codex-clipboard-76cbbbc2-6787-4d51-9bb2-9211192898cd.png')
SECOND_IMAGE_SOURCE = Path('C:/Users/admin/AppData/Local/Temp/codex-clipboard-fd30f429-0bde-4d18-8e1c-57e5e1e83512.png')


def main():
    text_path = ARCHIVE / 'cell07_colab_output.txt'
    image_path = ARCHIVE / 'cell07_window_distributions_original.png'
    text_bytes = preserved_copy(TEXT_SOURCE, text_path)
    image_bytes = preserved_copy(IMAGE_SOURCE, image_path)
    raw = text_bytes.decode('utf-8')
    assert image_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    width, height = struct.unpack('>II', image_bytes[16:24])
    encoded = base64.b64encode(image_bytes).decode('ascii')
    outputs = [dict(output_type='stream', name='stdout', text=raw.splitlines(True)),
        dict(output_type='display_data', data={
            'image/png': [encoded[i:i+1000] for i in range(0, len(encoded), 1000)],
            'text/plain': ['Original user-supplied Cell 7 window distribution figure (1 of 2 expected).']},
            metadata={'image/png': {'width': width, 'height': height}})]
    second_path = ARCHIVE / 'cell07_fall_position_distributions_original.png'
    second_bytes = preserved_copy(SECOND_IMAGE_SOURCE, second_path)
    assert second_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    second_width, second_height = struct.unpack('>II', second_bytes[16:24])
    second_encoded = base64.b64encode(second_bytes).decode('ascii')
    outputs.append(dict(output_type='display_data', data={
        'image/png': [second_encoded[i:i+1000] for i in range(0, len(second_encoded), 1000)],
        'text/plain': ['Original user-supplied Cell 7 fall-position figure (2 of 2; supplied in follow-up).']},
        metadata={'image/png': {'width': second_width, 'height': second_height}}))
    nb_path = ROOT / 'notebooks/analysis/01_eda.ipynb'
    manifest_path = ARCHIVE / 'archive_manifest.json'
    old_nb = nb_path.read_text(encoding='utf-8')
    old_manifest = manifest_path.read_text(encoding='utf-8')
    nb, manifest = json.loads(old_nb), json.loads(old_manifest)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb['cells'] if c.get('id') == 'eda-07-fall-adl-distributions')
    assert not cell['outputs'] or cell['outputs'] == outputs[:len(cell['outputs'])], 'Existing capture differs; preserve it.'
    cell.update(outputs=outputs, execution_count=None)
    provenance = dict(capture_kind='user_provided_colab_capture',
        archive_id='2026-10-21-user-colab-cell07', recorded_date='2026-10-21', timezone='Asia/Saigon',
        execution_time=None, execution_count_known=False, capture_complete=True,
        text_tables_received=True, expected_figure_count=2, received_figure_count=2,
        initially_received_figure_count=1, second_figure_received_in_followup=True,
        missing_capture='Original CSV/settings/ipynb not received; supplied text and both figures captured.',
        raw_csv_settings_received=False, text_source=text_path.relative_to(ROOT).as_posix(),
        text_sha256=sha(text_bytes), original_text_attachment=str(TEXT_SOURCE),
        table_format='Original pasted text attachment; supplied rounding; no HTML',
        image_source=image_path.relative_to(ROOT).as_posix(), image_sha256=sha(image_bytes),
        original_image_attachment=IMAGE_SOURCE.name, image_pixels=dict(width=width, height=height),
        supplementary_image=dict(source_attachment=SECOND_IMAGE_SOURCE.name,
            archive_path=second_path.relative_to(ROOT).as_posix(), sha256=sha(second_bytes),
            bytes=len(second_bytes), width=second_width, height=second_height,
            provenance='Original user-supplied PNG; byte-for-byte copy; follow-up attachment'),
        reported_colab_save_path=None,
        source_code_sha256_at_import=sha(''.join(cell['source']).encode('utf-8')),
        output_reconstruction='Supplied text and both original PNGs, received in two turns; no local test output substituted.')
    cell.setdefault('metadata', {})['abc2027_provenance'] = provenance
    manifest['additional_captures'][cell['id']] = provenance
    manifest['notebook_sources_sha256'][cell['id']] = provenance['source_code_sha256_at_import']
    manifest['notebook_presentation']['next_code_cell'] = None
    manifest['notebook_presentation']['latest_capture'] = 'Cell 7 pasted text and both original PNGs; original CSV/settings/ipynb not received'
    for name in ['cell07_colab_output.txt', 'cell07_window_distributions_original.png',
                 'cell07_fall_position_distributions_original.png', 'cell07_analysis.md', 'README.md']:
        data = (ARCHIVE / name).read_bytes()
        manifest['files'][name] = dict(sha256=sha(data), bytes=len(data))
    apply_text_changes([
        (nb_path, old_nb, json.dumps(nb, ensure_ascii=False, indent=1) + '\n'),
        (manifest_path, old_manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')])
    if '--emit-patch' in sys.argv:
        return
    assert json.loads(nb_path.read_text(encoding='utf-8')) == nb
    for old, new in zip(before['cells'], nb['cells']):
        assert old == new if old['id'] != cell['id'] else old['source'] == new['source']
    assert ''.join(outputs[0]['text']) == raw
    assert base64.b64decode(''.join(outputs[1]['data']['image/png'])) == image_bytes
    assert base64.b64decode(''.join(outputs[2]['data']['image/png'])) == second_bytes
    for name, info in manifest['files'].items():
        assert sha((ARCHIVE / name).read_bytes()) == info['sha256'], name
    for c in nb['cells']:
        if c['id'] in manifest['notebook_sources_sha256']:
            assert sha(''.join(c['source']).encode('utf-8')) == manifest['notebook_sources_sha256'][c['id']]
    print('Verified: Cell 7 supplied text and both original PNGs archived/embedded; first capture preserved; all evidence/source hashes valid.')


if __name__ == '__main__':
    main()
