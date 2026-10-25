"""Archive the supplied Cell 8 tables/PNGs without altering earlier Colab captures."""
import base64
import copy
import json
from pathlib import Path
import re
import struct
import sys

from archive_cell03_images import apply_text_changes, sha
from archive_cell04_evidence import preserved_copy

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/eda/2026-10-21'
TEMP = Path('C:/Users/admin/AppData/Local/Temp')
FIGURES = [
    ('70d4bd46-901e-4838-878e-f7689b85ff06', 'imbalance_overview'),
    ('528c17c1-9076-4b53-8095-300856140154', 'fall_timeline'),
]


def main():
    nb_path = ROOT / 'notebooks/analysis/01_eda.ipynb'
    manifest_path = ARCHIVE / 'archive_manifest.json'
    old_nb = nb_path.read_text(encoding='utf-8')
    old_manifest = manifest_path.read_text(encoding='utf-8')
    nb, manifest = json.loads(old_nb), json.loads(old_manifest)
    before = copy.deepcopy(nb)
    index = next(i for i,c in enumerate(nb['cells']) if c.get('id') == 'eda-08-class-imbalance')
    cell = nb['cells'][index]
    raw_bytes = (ARCHIVE / 'cell08_colab_output.txt').read_bytes()
    raw = raw_bytes.decode('utf-8')
    outputs = [dict(output_type='stream',name='stdout',text=raw.splitlines(True))]
    images = []
    for identifier, name in FIGURES:
        source = TEMP / f'codex-clipboard-{identifier}.png'
        dest = ARCHIVE / f'cell08_{name}_original.png'
        data = preserved_copy(source,dest)
        assert data[:8] == b'\x89PNG\r\n\x1a\n'
        width,height = struct.unpack('>II',data[16:24])
        encoded = base64.b64encode(data).decode('ascii')
        outputs.append(dict(output_type='display_data',data={
            'image/png':[encoded[i:i+1000] for i in range(0,len(encoded),1000)],
            'text/plain':[f'Original user-supplied Cell 8 figure: {name}.']},
            metadata={'image/png':dict(width=width,height=height)}))
        images.append(dict(source_attachment=source.name,archive_path=dest.relative_to(ROOT).as_posix(),
            sha256=sha(data),bytes=len(data),width=width,height=height,
            provenance='Original user-supplied PNG attachment; byte-for-byte copy, not local preview'))
        manifest['files'][dest.name] = dict(sha256=sha(data),bytes=len(data))
    assert not cell['outputs'] or cell['outputs'] == outputs, 'Existing Cell 8 output differs; preserve it.'
    assert cell['execution_count'] is None, 'Execution count must be preserved if known.'
    cell['outputs'] = outputs
    source_hash = sha(''.join(cell['source']).encode('utf-8'))
    provenance = dict(capture_kind='user_provided_colab_capture',
        archive_id='2026-10-21-user-colab-cell08',recorded_date='2026-10-21',timezone='Asia/Saigon',
        execution_time=None,execution_count_known=False,capture_complete=True,
        text_origin='Inline user message; no text attachment; normalized tabs and repeated split indices',
        text_source='reports/eda/2026-10-21/cell08_colab_output.txt',text_sha256=sha(raw_bytes),
        table_format='Pasted displayed values, supplied rounding, no original HTML',
        raw_csv_settings_received=False,received_figure_count=2,images=images,
        reported_colab_save_path=None,source_code_sha256_at_import=source_hash,
        output_reconstruction='Three supplied tables as text, followed by both original PNGs; no local preview substituted.')
    cell.setdefault('metadata',{})['abc2027_provenance'] = provenance
    manifest['additional_captures'][cell['id']] = provenance
    manifest['notebook_sources_sha256'][cell['id']] = source_hash
    manifest['notebook_presentation']['latest_capture'] = 'Cell 8 supplied tables and both original PNGs; CSV/settings/ipynb not received'
    manifest['notebook_presentation']['next_code_cell'] = None
    for name in ['cell08_colab_output.txt','cell08_analysis.md','README.md']:
        data = (ARCHIVE/name).read_bytes()
        manifest['files'][name] = dict(sha256=sha(data),bytes=len(data))
    decoder = json.JSONDecoder()
    array_start = old_nb.index('[',re.search(r'"cells"\s*:',old_nb).end())
    indent = re.search(r'\n( +)\{',old_nb[array_start:]).group(1)
    pos = array_start + 1
    for i in range(index+1):
        while old_nb[pos].isspace() or old_nb[pos] == ',':
            pos += 1
        start = pos
        _,pos = decoder.raw_decode(old_nb,pos)
    serialized = '\n'.join(indent+line for line in json.dumps(cell,ensure_ascii=False,indent=2).splitlines()).lstrip()
    updated = old_nb[:start]+serialized+old_nb[pos:]
    assert json.loads(updated) == nb
    for a,b in zip(before['cells'],nb['cells']):
        assert a == b if a['id'] != cell['id'] else a['source'] == b['source']
    apply_text_changes([(nb_path,old_nb,updated),
        (manifest_path,old_manifest,json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')])
    if '--emit-patch' in sys.argv:
        return
    assert json.loads(nb_path.read_text(encoding='utf-8')) == nb
    for output,info in zip(outputs[1:],images):
        assert sha(base64.b64decode(''.join(output['data']['image/png']))) == info['sha256']
    for name,info in manifest['files'].items():
        assert sha((ARCHIVE/name).read_bytes()) == info['sha256'],name
    print('Verified: Cell 8 supplied tables and original PNGs archived/embedded; all existing cells, source and evidence preserved.')


if __name__ == '__main__':
    main()
