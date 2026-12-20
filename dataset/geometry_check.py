# SPDX-License-Identifier: Apache-2.0
"""Verify that multiple cameras recover the same architectural surfaces."""
import json
import numpy as np
from build import ROOT, sha


def verify(folder):
    data = json.loads((folder/'candidates.json').read_text())
    cameras = data['static']
    faces = cameras['views']
    widths = {'dusk':6, 'lagoon':8, 'ember':5, 'twilight':7.5}
    radius = widths[folder.name]
    if len(faces)!=56:
        raise ValueError('incomplete view set')
    j,i = np.mgrid[0:320,0:320]
    rays = np.stack([(i+.5-cameras['cx'])/cameras['fx'],
                     (j+.5-cameras['cy'])/cameras['fy'],np.ones_like(i)],axis=-1)
    rays /= np.linalg.norm(rays,axis=-1,keepdims=True)
    shell_radii = radius + np.array([0.,.12,.30,.52])
    worst=0.
    origins=set()
    for info in faces:
        path=folder/info['range_m']
        if sha(path)!=info['range_sha256']:
            raise ValueError('changed range data')
        depth=np.load(path,allow_pickle=False)
        mask=np.isfinite(depth)
        if not mask.any():
            continue
        mat=np.array(info['camera_to_world'])
        origins.add(tuple(mat[:3,3]))
        xyz=(rays[mask]*depth[mask,None])@mat[:3,:3].T+mat[:3,3]
        error=np.abs(xyz[:,1])
        for r in shell_radii:
            error=np.minimum(error,np.abs(np.hypot(xyz[:,0],xyz[:,2])-r))
        worst=max(worst,float(error.max()))
    if len(origins)!=7 or worst>1e-4:
        raise ValueError((folder,len(origins),worst))
    print(folder.name,len(origins),'origins, worst distance to floor or wall in m',worst)


if __name__=='__main__':
    for path in sorted(ROOT.glob('*/candidates.json')):
        verify(path.parent)
