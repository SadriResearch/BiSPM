from pathlib import Path
import hashlib, json
root = Path(__file__).resolve().parent
for manifest in ['SHA256.json', 'DRAFT_SHA256.json']:
    hashes = json.loads((root / manifest).read_text())
    for name, expected in hashes.items():
        if manifest == 'DRAFT_SHA256.json' and name == 'README.md':
            name = 'original/README.md'
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise SystemExit('Mismatch: ' + name)
    print(manifest, len(hashes), 'files verified')
