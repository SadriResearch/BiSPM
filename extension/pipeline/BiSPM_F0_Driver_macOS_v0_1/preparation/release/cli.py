import argparse,json,subprocess,sys
from pathlib import Path
from bispm.provenance import verify,require_release
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description='Implementation-only release; scientific runs blocked.')
p.add_argument('command',nargs='?',default='check',choices=['check','generate','validity','fit','freeze'])
a=p.parse_args()
if a.command=='check':
    verify(ROOT)
    raise SystemExit(subprocess.call([sys.executable,str(ROOT/'run_software_checks.py')],cwd=ROOT))
require_release(ROOT)
