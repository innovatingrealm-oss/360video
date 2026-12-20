# SPDX-License-Identifier: Apache-2.0
"""Independent fourth layout. Render from geometry, never from flagged images."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from build import ROOT, sha, clip, views
from source import SCENES
from screen import inspect, cv

name = 'twilight'
SCENES[name] = (8, 7.5, [9,39,70], [252,177,139], 1.37)
folder = ROOT/name


def check(items,label):
    jobs = [(folder/i.get('image',i.get('path')),i) for i in items]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(inspect,jobs))
    for row,(_,info) in zip(rows,jobs):
        row.update(sha256=info['sha256'],status='rejected' if row['flags'] else 'pending_review')
    (folder/f'{label}-checks.json').write_text(json.dumps(dict(opencv=cv.__version__,
        screening_sha256=sha(Path(__file__).with_name('screen.py')),rows=rows),indent=2))
    print(label,[(r['file'],r['flags']) for r in rows if r['flags']],flush=True)


if __name__=='__main__':
    folder.mkdir()
    with ThreadPoolExecutor(2) as pool:
        clips=list(pool.map(lambda h:clip(folder,name,h),(1.2,1.65)))
    data = dict(status='unapproved',scene=name,clips=clips,
                source_sha256=sha(Path(__file__).with_name('source.py')),
                settings_sha256=sha(Path(__file__)))
    path=folder/'candidates.json'
    path.write_text(json.dumps(data,indent=2))
    with ThreadPoolExecutor(2) as pool:
        task=pool.submit(check,clips,'clip')
        data['static']=views(folder,name)
        path.write_text(json.dumps(data,indent=2))
        task.result()
    check(data['static']['views'],'static')
