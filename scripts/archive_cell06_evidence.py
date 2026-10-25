"""Archive human-supplied Cell 6 capture; emit authored edits as apply_patch."""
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
TEMP = Path('C:/Users/admin/AppData/Local/Temp')
IMAGES = [
    ('76f6fca3-f55a-4f6b-9974-076ed405dcd8', '01_long_repeat'),
    ('59982fb1-a26a-4763-885f-b869b9889c98', '02_junction_29171'),
    ('916faa5d-283b-4d15-9656-4eff5b1be7f6', '03_junction_30722'),
]


def main():
    count = int(sys.argv[sys.argv.index('--image') + 1]) if '--image' in sys.argv else 3
    assert 1 <= count <= 3
    nb_path = ROOT / 'notebooks/analysis/01_eda.ipynb'
    manifest_path = ARCHIVE / 'archive_manifest.json'
    old_nb = nb_path.read_text(encoding='utf-8')
    old_manifest = manifest_path.read_text(encoding='utf-8')
    nb, manifest = json.loads(old_nb), json.loads(old_manifest)
    before = copy.deepcopy(nb)
    cell = next(c for c in nb['cells'] if c.get('id') == 'eda-06-inspect-artifacts')
    text_path = ARCHIVE / 'cell06_colab_output.txt'
    raw_bytes = text_path.read_bytes()
    raw = raw_bytes.decode('utf-8')
    split_at = raw.index('Tím: run được chọn;')
    plots, images = [], []
    for identifier, case in IMAGES[:count]:
        source = TEMP / f'codex-clipboard-{identifier}.png'
        dest = ARCHIVE / f'cell06_{case}.png'
        data = preserved_copy(source, dest)
        assert data[:8] == b'\x89PNG\r\n\x1a\n'
        width, height = struct.unpack('>II', data[16:24])
        encoded = base64.b64encode(data).decode('ascii')
        plots.append(dict(output_type='display_data', data={
            'image/png': [encoded[i:i+1000] for i in range(0, len(encoded), 1000)],
            'text/plain': [f'Original user-supplied Cell 6 figure: {case}.']},
            metadata={'image/png': {'width': width, 'height': height}}))
        images.append(dict(source_attachment=source.name, case_id=case,
            archive_path=dest.relative_to(ROOT).as_posix(), sha256=sha(data),
            bytes=len(data), width=width, height=height,
            provenance='user-supplied PNG attachment; byte-for-byte copy'))
        manifest['files'][dest.name] = dict(sha256=sha(data), bytes=len(data))
    if cell['outputs']:
        old_plots = [o for o in cell['outputs'] if o['output_type'] == 'display_data']
        assert old_plots == plots[:len(old_plots)], 'Refusing differing existing figures.'
        assert ''.join(o['text'][i] for o in cell['outputs'] if o['output_type'] == 'stream'
                       for i in range(len(o['text']))) == raw
    cell.update(outputs=[dict(output_type='stream', name='stdout', text=raw[:split_at].splitlines(True))]
        + plots + [dict(output_type='stream', name='stdout', text=raw[split_at:].splitlines(True))],
        execution_count=None)
    provenance = dict(capture_kind='user_provided_colab_capture',
        archive_id='2026-10-21-user-colab-cell06', recorded_date='2026-10-21', timezone='Asia/Saigon',
        execution_time=None, execution_count_known=False, capture_complete=(count == 3),
        raw_csv_settings_received=False, text_source=text_path.relative_to(ROOT).as_posix(),
        text_sha256=sha(raw_bytes), text_origin='inline user message; no text attachment',
        table_format='Normalized whitespace/tab-separated tables; supplied rounding/truncated selection strings preserved; no HTML',
        figure_count=count, images=images, attachment_received_case_order=['03', '01', '02'],
        reported_colab_save_path='/content/drive/MyDrive/ABC2027/eda_reports/cell06_20261021_144445_442560',
        source_code_sha256_at_import=sha(''.join(cell['source']).encode('utf-8')),
        output_reconstruction='Pasted tables as text, original PNGs in case order, then supplied final status; not agent-run Colab.')
    cell.setdefault('metadata', {})['abc2027_provenance'] = provenance
    manifest['additional_captures'][cell['id']] = provenance
    manifest['notebook_sources_sha256'][cell['id']] = provenance['source_code_sha256_at_import']
    manifest['notebook_presentation']['next_code_cell'] = None
    manifest['notebook_presentation']['latest_capture'] = f'Cell 6 inline text and {count}/3 PNGs; no original CSV/settings/ipynb received'
    for name in ['cell06_colab_output.txt', 'cell06_analysis.md', 'README.md']:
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
        assert old == new if old['id'] != cell['id'] else old['source'] == new['source']
    for plot, info in zip(plots, images):
        assert sha(base64.b64decode(''.join(plot['data']['image/png']))) == info['sha256']
    for name, info in manifest['files'].items():
        assert sha((ARCHIVE / name).read_bytes()) == info['sha256'], name
    for c in saved['cells']:
        if c['id'] in manifest['notebook_sources_sha256']:
            assert sha(''.join(c['source']).encode('utf-8')) == manifest['notebook_sources_sha256'][c['id']]
    print(f'Verified: Cell 6 supplied text + {count} original PNGs, all archive/source hashes valid.')


if __name__ == '__main__':
    main()
