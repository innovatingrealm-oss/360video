# SPDX-License-Identifier: Apache-2.0
"""Original CPU-only ray renderer. World axes X right, Y up, Z toward viewer."""
import numpy as np
from numpy import cos, sin, pi, exp, sqrt, maximum, minimum, arctan2

W, H, FPS, FRAMES = 896, 448, 15, 81
SCENES = {
    'dusk': (12, 6., [33, 39, 88], [255, 165, 113], 0.43),
    'lagoon': (16, 8., [4, 66, 108], [170, 237, 213], -1.12),
    'ember': (10, 5., [52, 20, 65], [255, 118, 61], 2.67),
}


def mix(a, b, weight):
    return a + (np.asarray(b, dtype='f') - a) * np.asarray(weight)[..., None]


def sat(x):
    return np.clip(x, 0, 1)


def sphere(width=W, height=H):
    u = ((np.arange(width, dtype='f')+.5)/width-.5)*2*pi
    v = (.5-(np.arange(height, dtype='f')+.5)/height)*pi
    return np.stack(np.broadcast_arrays(cos(v[:, None])*sin(u), sin(v[:, None]),
                                        -cos(v[:, None])*cos(u)), -1)


def camera(yaw, pitch, size=320):
    """OpenCV camera axes right, down, forward. Pixel centers at (i+.5,j+.5)."""
    right = np.array([cos(yaw), 0, sin(yaw)])
    front = np.array([sin(yaw)*cos(pitch), sin(pitch), -cos(yaw)*cos(pitch)])
    rotation = np.stack([right, np.cross(front, right), front], axis=1)
    f = size / (2*np.tan(np.deg2rad(50)))
    a = (np.arange(size, dtype='f')+.5-size/2)/f
    rays = np.stack(np.broadcast_arrays(a, a[:, None], 1.), -1) @ rotation.astype('f').T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays.astype('f'), rotation, f


def render(name, origin, rays):
    count, radius, top, horizon, phase = SCENES[name]
    ox, oy, oz = map(float, origin)
    x,y,z = rays.transpose(2,0,1)
    az = arctan2(x, -z)
    light = sat(.5+.5*cos(az-phase))
    rgb = mix(np.array(horizon,'f'), top, sat(y)**.52)
    sun = np.array([sin(phase)*cos(.22),sin(.22),-cos(phase)*cos(.22)],'f')
    dist = maximum(0., 1-rays@sun)
    rgb += (95*exp(-dist*13)+185*exp(-dist*500)+155*(dist<.0019))[...,None]*np.array([1,.86,.57],'f')
    # Periodic wisps expressed in ray coordinates so the poles have one color.
    mist = .42*sin(31*y+4*x+sin(14*z))+ .24*cos(56*y+8*z+cos(11*x))
    mist += .17*sin(107*y+21*x+3*sin(7*z))+.1*cos(194*y-31*z)
    rgb = mix(rgb, [255,216,180], .32*sat(mist+.14)*sat(1.4-y*1.7))
    for j in range(4):
        wave = az+phase+j*2.12
        ridge = .20-.057*j+.071*sin(5*wave)+.035*sin(13*wave)+.019*sin(31*wave)+.007*cos(101*wave)
        rock = mix(np.array([22,31,57],'f'),horizon,(.50-.13*j)*(.67+.33*light))
        rgb = np.where((y<ridge)[...,None],rock,rgb)
    # Radial marble pavement, brass inlays and individually shaded wedge tiles.
    depth = np.full(x.shape,np.inf,dtype='f')
    floor = oy/maximum(-y,1e-6)
    fx,fz = ox+floor*x,oz+floor*z
    r = np.hypot(fx,fz)
    a = arctan2(fx,-fz)
    bound = (y<0)&(r<radius+1.6)
    pattern = .5+.5*cos(count*a)*cos(r*3.6)
    marble = .5+.5*sin(8*fx+3*fz+2*sin(4*fz)+.5*sin(7*fx))
    shade = .10+.39*pattern+.10*marble+.19*cos(a-phase)**8
    tile = mix(np.array([12,19,37],'f'),[96,120,129],shade)
    grout = (abs(sin(r*pi/1.35))<.04)|(abs(sin(count*a))*r<.035)
    tile[grout & (r>.56)] *= .33
    brass = (abs(r-.56)<.028)|(abs(r-2.15)<.042)|(abs(r-2.36)<.02)|(abs(r-radius+.33)<.07)
    tile[brass] = [192,132,62]
    tile = mix(tile,horizon,.27*light**30*sat(r/radius))
    rgb[bound],depth[bound] = tile[bound],floor[bound]
    # Successive cylindrical shells give the archways thickness and recessed trim.
    for layer,delta in enumerate((.52,.30,.12,0.)):
        R = radius+delta
        d = ox*x+oz*z
        s = maximum(1e-8,x*x+z*z)
        t = (sqrt(d*d+s*(R*R-ox*ox-oz*oz))-d)/s
        angle = arctan2(ox+t*x,-oz-t*z)
        h = oy+t*y
        period = 2*pi/count
        q = abs((angle+period/2)%period-period/2)/(period/2)
        arch = np.hypot(q,maximum(h-2.55,0.)/(radius*pi/count))
        threshold = (.73,.77,.81,.85)[layer]
        cap = 3.04+radius*pi/count
        keep = (t<depth)&(h>=0)&(h<cap)&((arch>threshold)|(h<.19)|((h>2.38)&(h<2.57)&(q>.65)))
        glow = sat(.55+.45*cos(angle-phase))
        stone = .16+.58*glow+.11*sin(47*angle+sin(6*h))+.04*cos(15*h)
        col = mix(np.array([29,25,42],'f'),[179,107,73],stone*(.47+.17*layer))
        col *= (.79+.21*cos(54*q))[...,None]
        lines = (abs(h-.22)<.05)|(abs(h-2.52)<.043)|(abs(h-cap+.15)<.04)|(abs(h-cap+.36)<.018)
        col[lines | ((arch>threshold)&(arch<threshold+.014))] = [244,177,87]
        col[(h>cap-.30)&(h<cap-.22)] = [20,36,56]
        rgb[keep],depth[keep] = col[keep],t[keep]
    return np.clip(rgb,0,255).astype('f'),depth


def animate(base, depth, origin, name, frame):
    """Analytic, emissive isotropic 3D Gaussians, projected onto a periodic sphere."""
    h,w = depth.shape
    out = base.copy()
    radius,phase = SCENES[name][1], SCENES[name][-1]
    t = 2*pi*frame/FRAMES
    for i in range(84):
        a = 2.39996*i + phase + t*(1 if i%3 else -1)
        r = radius*(.45+.36*(.5+.5*sin(i*172.3)))
        p = np.array([r*sin(a),1.75+1.27*sin(i*15.6+t*2),-r*cos(a)])-origin
        distance = np.linalg.norm(p)
        u = (arctan2(p[0],-p[2])/(2*pi)+.5)*w-.5
        v = (.5-np.arcsin(p[1]/distance)/pi)*h-.5
        scale = maximum(.65,.022*w/(2*pi*distance))
        sx = scale/maximum(.12,np.hypot(p[0],p[2])/distance)
        xx = np.arange(int(u-10*sx),int(u+10*sx)+1)
        yy = np.arange(max(0,int(v-10*scale)),min(h,int(v+10*scale)+1))
        ds = ((xx-u)/sx)**2+((yy[:,None]-v)/scale)**2
        idx = np.ix_(yy,xx%w)
        intensity = (exp(-ds*.5)+.14*exp(-ds/22))*(.74+.26*sin(i+t*3))
        intensity *= distance<depth[idx]
        out[idx] += intensity[...,None].astype('f')*np.array([330,231,87],'f')
    return np.clip(out,0,255).astype('uint8')
