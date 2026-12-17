"""Start new training using the configured local datasets (CUDA required)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent
def main():
    roots=json.loads((ROOT/'configs/datasets.json').read_text(encoding='utf-8'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=list(roots))
    p.add_argument('--seed',type=int,help='Optional seed for LoveDA/Vaihingen only')
    a=p.parse_args()
    if a.seed is not None and a.dataset not in ('Fake-LoveDA','Fake-Vaihingen'):
        p.error('HRCUS uses its original seed selection; RS-TOR uses fixed seed 20261124')
    root=Path(roots[a.dataset])
    if not root.is_absolute(): root=ROOT/root
    if not root.is_dir(): p.error(f'Dataset missing: {root}')
    out=ROOT/'runs'/(a.dataset+'_train_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if a.dataset in ('Fake-LoveDA','Fake-Vaihingen'):
        cmd=[sys.executable,str(ROOT/'scripts/train_scratch_cascade.py'),str(out),'--dataset',a.dataset]
        if a.dataset=='Fake-LoveDA': cmd+=['--loveda-root',str(root)]
        if a.seed is not None: cmd+=['--seed',str(a.seed)]
    elif a.dataset=='HRCUS_fake':
        cmd=[sys.executable,str(ROOT/'scripts/train_hrcus_cascade.py'),str(out),str(root)]
    else:
        cmd=[sys.executable,str(ROOT/'scripts/train_rstor_fixed50.py')]
    subprocess.run(cmd,cwd=ROOT,check=True)

if __name__=='__main__': main()
