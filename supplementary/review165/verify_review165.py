"""Verify the revision addendum against REVIEW165_MANIFEST.sha256 (standard library only)."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
count = 0
for line in (root / 'REVIEW165_MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
    digest, name = line.split('  ', 1)
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing/unsafe entry: {name}')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(f'Checksum mismatch: {name}')
    count += 1
print(f'PASS: {count} addendum files match REVIEW165_MANIFEST.sha256')
