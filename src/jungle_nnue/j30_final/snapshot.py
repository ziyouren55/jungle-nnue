"""Construct a private, self-contained source revision. Does not stage or commit the user tree."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parents[3]
run=root/'artifacts/runs/rl-j30-final/20261223-v1'
dest=run/'frozen'
dest.mkdir(exist_ok=False)
def git(*args):
    return subprocess.check_output(['git','-C',str(dest),*args],text=True).strip()

for name in ('src/jungle_nnue','engine/native','engine/experimental',
             'docs/external-reviews/attachments/2026-12-20-c23',
             'docs/external-reviews/attachments/2026-12-23-j30-int'):
    shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.so'))
for n in ('j30-int','j30-stack'):
    name=f'docs/external-reviews/2026-12-23-ai-review-{n}.zip'
    shutil.copyfile(root/name,dest/name)
for n in ('rl-j28','rl-c24','rl-j30-night','rl-j30-paths','rl-j30-int','rl-j30-stack',
          'rl-j30-cycle','rl-j30-recheck','rl-j30-nodes','rl-j30-audit'):
    p=dest/'artifacts/runs'/n
    p.parent.mkdir(parents=True,exist_ok=True)
    if n in ('rl-j30-stack','rl-j30-int'):
        shutil.copytree(root/'artifacts/runs'/n/'20261223-v1',p/'20261223-v1')
    else:
        p.symlink_to(root/'artifacts/runs'/n,target_is_directory=True)
(dest/'.gitignore').write_text('/artifacts/\n__pycache__/\n')
git('init','-q')
git('add','--','.gitignore','src/jungle_nnue','engine/native','engine/experimental','docs/external-reviews')
git('-c','user.name=J30 local experiment','-c','user.email=experiment@localhost','commit','-q','-m',
    'experiment(j30): freeze standalone G1 qualification runtime')
if git('status','--porcelain'):
    raise RuntimeError('unclean experiment snapshot')
print('private revision',git('rev-parse','HEAD'))

