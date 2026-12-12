from pathlib import Path
import zipfile,json,hashlib
root=Path(__file__).resolve().parent
checks=max(root.glob('checks_*'));review=max(root.glob('review_*'))
manifest=json.loads((root/'MANIFEST.json').read_text())
files={n:root/n for n in manifest};files['MANIFEST.json']=root/'MANIFEST.json'
for parent in [checks,review]:
 for p in parent.iterdir():
  if p.is_file():files[parent.name+'/'+p.name]=p
hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()}
with zipfile.ZipFile(review/'review_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
 for n,p in files.items():z.write(p,n)
 z.writestr('EVIDENCE_SHA256.json',json.dumps(hashes,indent=2)+'\n')
print('Upload:',review/'review_evidence.zip')
print('Review only. No scientific restart authorized or performed.')
