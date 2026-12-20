# SPDX-License-Identifier: Apache-2.0
"""CPU intake checks only. Never promotes candidates into training."""
import json
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np
from build import ROOT, sha
from source import SCENES, W, H, FRAMES, FPS, camera

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
CASCADE = cv.data.haarcascades+'haarcascade_frontalface_default.xml'


def projection(yaw, pitch):
    a,_,_ = camera(yaw,pitch)
    u = (np.arctan2(a[...,0],-a[...,2])/(2*np.pi)+.5)*W-.5
    v = (.5-np.arcsin(a[...,1])/np.pi)*H-.5
    return cv.convertMaps(u,np.clip(v,0,H-1),cv.CV_16SC2)


MAPS = [projection(y,p) for y,p in [(0,0),(np.pi/2,0),(np.pi,0),(-np.pi/2,0),
                                    (0,np.pi/2),(0,-np.pi/2)]]


def inspect(item):
    path,info = item
    if info['sha256'] != sha(path):
        raise ValueError(path)
    face = cv.CascadeClassifier(CASCADE)
    person = cv.HOGDescriptor()
    person.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector())

    def flag(gray):
        a = face.detectMultiScale(gray,scaleFactor=1.12,minNeighbors=5)
        b,_ = person.detectMultiScale(gray,winStride=(8,8),scale=1.12)
        return int(len(a)>0 or len(b)>0)

    if path.suffix == '.png':
        mat = np.array(info['camera_to_world'])
        dep = path.with_suffix('.npy')
        d = np.load(dep,allow_pickle=False)
        if (sha(dep)!=info['range_sha256'] or d.shape!=(320,320) or not (d>0).all()
                or not np.allclose(mat[:3,:3].T@mat[:3,:3],np.eye(3),atol=1e-6)
                or not np.isclose(np.linalg.det(mat[:3,:3]),1)):
            raise ValueError(path)
        return dict(file=path.name,flags=flag(cv.imread(str(path),cv.IMREAD_GRAYSCALE)))
    if b'GSpherical:ProjectionType>equirectangular' not in path.read_bytes():
        raise ValueError('Missing sphere metadata')
    cap = cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    if cap.get(cv.CAP_PROP_FPS)!=FPS:
        raise ValueError(path)
    frames = flags = 0
    wrap = []
    while True:
        ok,bgr = cap.read()
        if not ok:
            break
        if bgr.shape != (H,W,3):
            raise ValueError(path)
        gray = cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
        wrap.append(float(cv.absdiff(gray[:,0],gray[:,-1]).mean()))
        for maps in MAPS:
            flags += flag(cv.remap(gray,*maps,cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP))
        frames += 1
    cap.release()
    if frames != FRAMES:
        raise ValueError(path)
    return dict(file=path.name,frames=frames,tiles=frames*len(MAPS),flags=flags,
                max_frame_mean_wrap_luma=max(wrap))


if __name__=='__main__':
    jobs = []
    for scene in SCENES:
        folder = ROOT/scene
        data = json.loads((folder/'candidates.json').read_text())
        jobs.extend((folder/i['path'],i) for i in data['clips'])
        jobs.extend((folder/i['image'],i) for i in data['static']['views'])
    jobs.sort(key=lambda x:x[0].suffix)
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(inspect,jobs))
    for row,(path,info) in zip(rows,jobs):
        row.update(scene=path.parent.name,sha256=info['sha256'],
                   status='rejected' if row['flags'] else 'pending_review')
    (ROOT/'checks.json').write_text(json.dumps(dict(opencv=cv.__version__,
        detectors='frontalface_default 1.12/5, default people HOG stride 8 scale 1.12',
        coverage='six 100 degree 320px views per frame; each static view once',rows=rows),indent=2))
    print('files',len(rows),'flags',sum(i['flags'] for i in rows),rows[:6])
