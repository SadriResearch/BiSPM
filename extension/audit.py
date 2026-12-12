"""Replay two descriptive analyses from byte-verified saved outputs."""
from pathlib import Path
import hashlib,json,math,subprocess,sys,tempfile,zipfile
here=Path(__file__).resolve().parent
root=here.parent
def digest(data):return hashlib.sha256(data).hexdigest()
def compare(a,b,key=''):
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        for k in a:compare(a[k],b[k],key+'/'+k)
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,key+'/'+str(i))
    elif isinstance(a,float) and isinstance(b,float) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12):return
    elif a!=b:raise ValueError('Different result: '+key)
with tempfile.TemporaryDirectory() as t:
    work=Path(t);data=work/'data'
    original=(here/'RECOVERY_COMPLETE.json').read_bytes()
    manifest=json.loads(original)['files_sha256']
    subset={k:v for k,v in manifest.items() if k.startswith(('heterogeneous/','homogeneous/'))}
    if len(subset)!=20:raise ValueError('Expected 20 mode records')
    with zipfile.ZipFile(here/'records.zip') as z:
        for k,v in subset.items():
            if len(Path(k).parts)!=2 or '..' in Path(k).parts:raise ValueError(k)
            b=z.read(k) if k in z.namelist() else (root/'source'/k).read_bytes()
            if digest(b)!=v:raise ValueError(k)
            f=data/k;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b)
    # Only a temporary analysis manifest; retain the original unchanged.
    (data/'RECOVERY_COMPLETE.json').write_text(json.dumps({'files_sha256':subset}))
    for name in ['postgate','regions']:
        subprocess.run([sys.executable,str(root/name/'analyze.py'),'--results',str(data),'--out',str(work/name)],check=True,stdout=subprocess.DEVNULL)
        expected,actual=[json.loads((p/name/'ANALYSIS.json').read_bytes()) for p in [root,work]]
        for obj in [expected,actual]:obj.pop('environment',None)
        if 'source_completion_sha256' in expected:
            if expected.pop('source_completion_sha256')!=digest(original) or actual.pop('source_completion_sha256')!=digest((data/'RECOVERY_COMPLETE.json').read_bytes()):raise ValueError('Manifest provenance')
        compare(expected,actual)
        print(name,'analysis matched')
