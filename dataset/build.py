# SPDX-License-Identifier: Apache-2.0
"""Create private candidates only. No input footage, external assets or GPU."""
import hashlib
import json
import struct
import subprocess
from pathlib import Path
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image
from source import W, H, FPS, FRAMES, SCENES, render, camera, sphere, animate

ROOT = Path(__file__).resolve().parents[1] / 'intake' / 'arcades-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boxes(data, pos, end):
    while pos < end:
        size, tag = struct.unpack_from('>I4s', data, pos)
        if size < 8 or pos + size > end:
            raise ValueError('Expected ordinary MP4 boxes')
        yield pos, size, tag
        pos += size


def tag_sphere(path):
    # Only for our single video track, with moov after mdat (no offset changes).
    buf = bytearray(path.read_bytes())
    moov, size, tag = list(boxes(buf, 0, len(buf)))[-1]
    if tag != b'moov':
        raise ValueError('Expected final moov')
    (track, length, _), = [b for b in boxes(buf, moov+8, len(buf)) if b[2] == b'trak']
    payload = bytes.fromhex('ffcc8263f8554a938814587a02521fdd') + b"""<rdf:SphericalVideo
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">
 <GSpherical:Spherical>true</GSpherical:Spherical>
 <GSpherical:Stitched>true</GSpherical:Stitched>
 <GSpherical:StitchingSoftware>Arcades CPU</GSpherical:StitchingSoftware>
 <GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>
 <GSpherical:StereoMode>mono</GSpherical:StereoMode>
</rdf:SphericalVideo>"""
    extra = struct.pack('>I4s', len(payload)+8, b'uuid')+payload
    buf[track+length:track+length] = extra
    struct.pack_into('>I', buf, moov, size+len(extra))
    struct.pack_into('>I', buf, track, length+len(extra))
    path.write_bytes(buf)


def clip(folder, name, height):
    origin = np.array([0.,height,0.])
    base, depth = render(name,origin,sphere(W*2,H*2))
    base = base.reshape(H,2,W,2,3).mean((1,3))
    depth = depth[::2,::2]
    path = folder / f'eye-{height:.2f}.mp4'
    args = [ff.get_ffmpeg_exe(),'-loglevel','error','-nostdin','-f','rawvideo',
            '-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-an',
            '-c:v','libx264','-preset','fast','-crf','15','-threads','2',
            '-pix_fmt','yuv420p',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for i in range(FRAMES):
            proc.stdin.write(animate(base,depth,origin,name,i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Video encode failed')
    tag_sphere(path)
    return dict(path=path.name, origin=origin.tolist(), frames=FRAMES, fps=FPS,
                width=W,height=H,projection='equirectangular',sha256=sha(path))


def views(folder,name):
    frames = []
    for index in range(7):
        a = index*np.pi/3
        origin = [1.35*np.sin(a),1.2+.45*(index%2),1.35*np.cos(a)] if index<6 else [0.,1.65,0.]
        for yaw,pitch in [(j*np.pi/3,0.) for j in range(6)]+[(0.,np.pi/2),(0.,-np.pi/2)]:
            rays,rotation,f = camera(yaw,pitch)
            rgb,depth = render(name,origin,rays)
            matrix = np.eye(4)
            matrix[:3,:3],matrix[:3,3] = rotation,origin
            path = folder/f'view-{len(frames):03}.png'
            dpath = path.with_suffix('.npy')
            Image.fromarray(rgb.astype('uint8')).save(path)
            np.save(dpath,depth.astype('<f4'),allow_pickle=False)
            frames.append(dict(image=path.name,range_m=dpath.name, camera_to_world=matrix.tolist(),
                               role='reference' if index==6 else 'input',sha256=sha(path),
                               range_sha256=sha(dpath)))
    return dict(width=320,height=320,fx=f,fy=f,cx=160,cy=160,axes='OpenCV',views=frames)


if __name__ == '__main__':
    ROOT.mkdir(parents=True,exist_ok=False)
    for name in SCENES:
        folder = ROOT/name
        folder.mkdir()
        data = dict(status='unapproved',source='dataset/source.py',scene=name,
                    source_sha256=sha(Path(__file__).with_name('source.py')),
                    clips=[clip(folder,name,h) for h in (1.2,1.65)],static=views(folder,name))
        (folder/'candidates.json').write_text(json.dumps(data,indent=2,allow_nan=False))
        print(name,'done',flush=True)
