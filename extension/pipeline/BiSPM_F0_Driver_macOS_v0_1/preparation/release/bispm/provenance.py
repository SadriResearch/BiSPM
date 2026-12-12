import hashlib,json,platform,sys
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify(root):
    root=Path(root);manifest=json.loads((root/'PACKAGE_MANIFEST.json').read_text())
    for name,h in manifest['sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or sha(p)!=h:raise RuntimeError('Package integrity failure: '+name)
    return manifest

def require_release(root):
    verify(root)
    raise RuntimeError('NOT AUTHORIZED: no scientific generation, validity run or Stage B fit in this implementation release. See SOURCE_RECONCILIATION.json.')

def environment():
    import numpy,scipy,sklearn,joblib,threadpoolctl
    return dict(python=sys.version,platform=platform.platform(),numpy=numpy.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,threadpoolctl=threadpoolctl.__version__)
