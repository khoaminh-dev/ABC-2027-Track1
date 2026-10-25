"""Emit a source-only cleanup patch, preserving all recorded Colab output."""
import ast
import copy
from io import StringIO
import json
from pathlib import Path
import sys
import tokenize

from archive_cell03_images import apply_text_changes, sha

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/eda/2026-10-21'
NB = ROOT / 'notebooks/analysis/01_eda.ipynb'
MANIFEST = ARCHIVE / 'archive_manifest.json'
BACKUP = ARCHIVE / 'notebook_sources_before_comment_cleanup.json'
SOURCES = dict(zip([
    'eda-03-signal-examples', 'eda-04-stream-integrity', 'eda-05-repeats-and-junctions',
    'eda-06-inspect-artifacts', 'eda-07-fall-adl-distributions'], [
    'cell03_signal_examples.py', 'cell04_stream_integrity.py', 'cell05_repeats_and_junctions.py',
    'cell06_inspect_artifacts.py', 'cell07_fall_adl_distributions.py']))


def remove_print(node):
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name) and node.value.func.id == 'print'):
        return False
    args = node.value.args
    if not args:
        return False
    if isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
        text = args[0].value.strip()
        if text.startswith('==='):
            return text in ['=== PHẠM VI VÀ GIỚI HẠN ===', '=== GIỚI HẠN VÀ LƯU TRỮ ===']
        if text.startswith('Chưa thấy NVIDIA GPU.'):
            return False
        return len(args) == 1 or text.startswith(('Đã lưu', 'Đã quét đủ', 'Dừng tại đây'))
    if isinstance(args[0], ast.JoinedStr):
        prefix = ''.join(v.value for v in args[0].values[:1] if isinstance(v, ast.Constant))
        return prefix.startswith(('Sẽ đọc toàn bộ CIR', 'Đọc '))
    return False


class RemoveNarration(ast.NodeTransformer):
    def __init__(self):
        self.removed = []

    def visit_Expr(self, node):
        if remove_print(node):
            self.removed.append((node.lineno, node.end_lineno))
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        self.generic_visit(node)
        if not node.body:
            assert not node.orelse and not any(isinstance(n, ast.Call) for n in ast.walk(node.test))
            self.removed.append((node.lineno, node.end_lineno))
            return None
        return node


def clean(source):
    transform = RemoveNarration()
    expected = transform.visit(ast.parse(source))
    removed = {i for a, b in transform.removed for i in range(a, b + 1)}
    lines = source.splitlines(True)
    comments = {}
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            comments[token.start[0]] = token.start[1]
    result = []
    for number, line in enumerate(lines, 1):
        if number in removed:
            continue
        if number in comments:
            line = line[:comments[number]].rstrip() + '\n'
        if not line.strip():
            if result and result[-1].strip():
                result.append('\n')
        else:
            result.append(line)
    cleaned = ''.join(result).strip() + '\n'
    assert ast.dump(ast.parse(cleaned), include_attributes=False) == ast.dump(expected, include_attributes=False)
    assert not any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(StringIO(cleaned).readline))
    compile(cleaned, '<cleaned EDA cell>', 'exec')
    return cleaned


def main():
    old_nb, old_manifest = NB.read_text(encoding='utf-8'), MANIFEST.read_text(encoding='utf-8')
    nb, manifest = json.loads(old_nb), json.loads(old_manifest)
    before = copy.deepcopy(nb)
    changes = []
    backup = json.loads(BACKUP.read_text(encoding='utf-8')) if BACKUP.exists() else dict(
        recorded_date='2026-10-21', timezone='Asia/Saigon', reason='Source before user-requested comment/narration cleanup',
        cells={c['id']: ''.join(c['source']) for c in nb['cells']})
    assert len(nb['cells']) == 7 and len(backup['cells']) == 7
    for cell in nb['cells']:
        source = ''.join(cell['source'])
        cleaned = clean(source)
        assert cleaned == clean(backup['cells'][cell['id']])
        cell['source'] = cleaned.splitlines(True)
        if cell['id'] in SOURCES:
            path = ROOT / 'notebooks/cells' / SOURCES[cell['id']]
            old = path.read_text(encoding='utf-8')
            assert old in (source, cleaned)
            changes.append((path, old, cleaned))
        current_hash = sha(cleaned.encode('utf-8'))
        prov = cell['metadata']['abc2027_provenance']
        assert prov['source_code_sha256_at_import'] == sha(backup['cells'][cell['id']].encode('utf-8'))
        prov['source_revision_after_capture'] = dict(recorded_date='2026-10-21',
            reason='User requested removal of code comments and narrative prints; computation unchanged',
            current_source_sha256=current_hash, recorded_outputs_preserved=True,
            original_source_archive=BACKUP.relative_to(ROOT).as_posix())
        manifest['notebook_sources_sha256'][cell['id']] = current_hash
        if cell['id'] in manifest['additional_captures']:
            manifest['additional_captures'][cell['id']] = copy.deepcopy(prov)
    backup_text = json.dumps(backup, ensure_ascii=False, indent=2) + '\n'
    changes.append((BACKUP, BACKUP.read_text(encoding='utf-8') if BACKUP.exists() else None, backup_text))
    # The common patch emitter supports updates only; encode new backup separately.
    if changes[-1][1] is None:
        assert '--emit-patch' in sys.argv
        new_backup = changes.pop()
    else:
        new_backup = None
    manifest['source_cleanup'] = dict(recorded_date='2026-10-21', cells=7,
        comments_removed=True, narrative_prints_removed=True, recorded_outputs_preserved=True,
        original_source_archive=BACKUP.relative_to(ROOT).as_posix(),
        verification='All computation AST nodes preserved except removed narrative print statements and their empty guards')
    manifest['files'][BACKUP.name] = dict(sha256=sha(backup_text.encode('utf-8')), bytes=len(backup_text.encode('utf-8')))
    for old_cell, cell in zip(before['cells'], nb['cells']):
        assert old_cell['outputs'] == cell['outputs']
        assert old_cell['execution_count'] == cell['execution_count']
    changes += [(NB, old_nb, json.dumps(nb, ensure_ascii=False, indent=1) + '\n'),
                (MANIFEST, old_manifest, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')]
    if new_backup is not None:
        import contextlib
        buffer = StringIO()
        with contextlib.redirect_stdout(buffer):
            apply_text_changes(changes)
        patch = buffer.getvalue()
        addition = f'*** Add File: {BACKUP.as_posix()}\n' + ''.join('+' + line for line in backup_text.splitlines(True))
        print(patch.replace('*** End Patch\n', addition + '*** End Patch\n'), end='')
    else:
        apply_text_changes(changes)
    if '--verify-only' in sys.argv:
        for name, info in manifest['files'].items():
            assert sha((ARCHIVE / name).read_bytes()) == info['sha256'], name
        print('Verified: all 7 cells comment-free; only narrative prints removed; computation AST and recorded outputs preserved.')


if __name__ == '__main__':
    main()
