"""Verify the sealed supplementary file manifest without ML dependencies."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
count = 0
for line in (root / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
    digest, name = line.split('  ', 1)
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing/unsafe package entry: {name}')
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != digest:
        raise ValueError(f'Checksum mismatch: {name}')
    count += 1
print(f'PASS: {count} packaged files match MANIFEST.sha256')
