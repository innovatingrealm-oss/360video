# SPDX-License-Identifier: Apache-2.0
# Embedded after the project spherical metadata helper by build.py.
import numpy as np
import imageio_ffmpeg as ff
from PIL import Image


def export(frames, path):
    if len(frames) != 81 or any(np.asarray(f).shape != (448,896,3) for f in frames):
        raise ValueError('Unexpected raw output geometry')
    writer = ff.write_frames(str(path), (896,448), fps=15, codec='libx264',
                             output_params=['-crf','18'], quality=None)
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.asarray(frame,dtype=np.uint8).tobytes())
    finally:
        writer.close()
    tag_sphere(path)


def inspect_video(path):
    # Perspective inspection copies only. No repair or blending of the raw output.
    y,x = np.mgrid[0:224,0:224].astype('f')
    x,y = (x-111.5)/112, (111.5-y)/112
    one = np.ones_like(x)
    maps = []
    for dx,dy,dz in [(-x,y,-one),(x,one,-y),(x,-one,y),(x,y,one)]:
        u = np.floor(896*(.5+np.arctan2(dx,dz)/(2*np.pi))).astype(int)%896
        v = np.floor(448*(.5-np.arctan2(dy,np.hypot(dx,dz))/np.pi)).astype(int).clip(0,447)
        maps.append((v,u))
    images = ff.read_frames(str(path),pix_fmt='rgb24')
    meta = next(images)
    if meta['size']!=(896,448) or abs(meta['fps']-15)>.01:
        raise ValueError('Encoded geometry or frame rate changed')
    wrap, motion = [], []
    previous = None
    sheet = Image.new('RGB',(896,672))
    for i,b in enumerate(images):
        rgb = np.frombuffer(b,np.uint8).reshape(448,896,3)
        if i in (0,40,80):
            for j,idx in enumerate(maps):
                sheet.paste(Image.fromarray(rgb[idx]),(224*j,224*(i//40)))
        a = rgb.astype('f')
        wrap.append(float(np.abs(a[:,0]-a[:,-1]).mean()))
        if previous is not None:
            motion.append(float(np.abs(a-previous).mean()))
        previous = a
    if len(wrap)!=81 or max(motion)==0:
        raise ValueError('Truncated or still clip')
    sheet.save(path.with_name('wrap-up-down-front.png'))
    return dict(frame_count=len(wrap),wrap_rgb_mae=wrap,frame_difference=motion)
