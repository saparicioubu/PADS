"""Compare numerical files with the reference-environment SHA-256 manifest."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent / 'data'
fail = []
for entry in (root / 'SHA256SUMS').read_text().splitlines():
    expected, name = entry.split('  ', 1)
    target = root / name
    if not target.is_file() or sha256(target.read_bytes()).hexdigest() != expected:
        fail.append(name)
if fail:
    print('Files differing from the reference environment:', ', '.join(fail))
    print('Check numerical regression tests and platform-dependent floating-point differences.')
    raise SystemExit(1)
print('All 35 numerical files match the reference checksums.')
