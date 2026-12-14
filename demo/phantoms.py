"""Synthetic sample, probe and coded aperture for the demo.

Shared by the notebooks and by the MPI scripts next to them, so the two always
build the same data.  Pure numpy/scipy except where cupy is faster; no MPI.
"""
import os
import urllib.request

import numpy as np
import scipy.ndimage as ndimage
from scipy.fft import fft2, fftn, fftshift, ifft2, ifftn

PRB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'data', 'prb_id16a')
# The measured probe is 2 x 64 MB, too big for git, so it is fetched on first
# use and cached in PRB_DIR (gitignored).  Same files tests/nfp downloads.
PRB_URL = ('https://g-110014.fd635.8443.data.globus.org/holotomocupy/'
           'examples_synthetic/data/prb_id16a')
PRB_FILES = ('prb_abs_2048.tiff', 'prb_phase_2048.tiff')


def fetch_probe():
    """Download the ID16A probe once; rank 0 only, others wait."""
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank, barrier = comm.Get_rank(), comm.Barrier
    except Exception:
        rank, barrier = 0, lambda: None
    if rank == 0:
        os.makedirs(PRB_DIR, exist_ok=True)
        for f in PRB_FILES:
            dest = os.path.join(PRB_DIR, f)
            if os.path.exists(dest):
                continue
            print(f'demo: fetching {f} (64 MB) into {PRB_DIR}', flush=True)
            tmp = dest + '.part'          # so an interrupted get is not cached
            urllib.request.urlretrieve(f'{PRB_URL}/{f}', tmp)
            os.replace(tmp, dest)
    barrier()


# ----------------------------------------------------------- 2-D: the star --
def siemens_star(nobj, step_deg=15, gaps=0):
    """(nobj, nobj) float32 Siemens-star mask, spokes every step_deg, cut by
    `gaps` empty rings evenly spaced in radius."""
    def rotate(pts, ang, c):
        s, co = np.sin(ang), np.cos(ang)
        return (pts - c) @ np.array([[co, -s], [s, co]], 'float32').T + c

    def tri(X, Y, t):
        (x1, y1), (x2, y2), (x3, y3) = t
        d = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if d == 0:
            return np.zeros_like(X, dtype=bool)
        a = ((y2 - y3) * (X - x3) + (x3 - x2) * (Y - y3)) / d
        b = ((y3 - y1) * (X - x3) + (x1 - x3) * (Y - y3)) / d
        return (a >= 0) & (b >= 0) & (1 - a - b >= 0)

    t0 = np.array([(1.5 * nobj // 16, nobj // 2 - nobj // 32),
                   (1.5 * nobj // 16, nobj // 2 + nobj // 32),
                   (nobj // 2 - nobj // 128, nobj // 2)], dtype='float32')
    yy, xx = np.mgrid[0:nobj, 0:nobj]
    c = np.array([nobj / 2, nobj / 2], dtype='float32')
    star = np.zeros((nobj, nobj), dtype='float32')
    for deg in range(0, 360, step_deg):
        star += tri(xx, yy, rotate(t0, np.deg2rad(deg), c)).astype('float32')
    rstar = nobj // 2 - 1.5 * nobj // 16                  # spoke length
    r = np.hypot(yy - c[0], xx - c[1])
    for rg in rstar * np.arange(1, gaps + 1) / (gaps + 1):
        star[np.abs(r - rg) < nobj / 128] = 0             # ring nobj/64 wide
    return star / (star.max() or 1.0)


def star_projection(nobj, delta_beta=29.0, smooth=8.0, gaps=0):
    """complex64 (nobj, nobj): the star as a transmission, -delta + i*beta."""
    star = siemens_star(nobj, gaps=gaps)
    v = np.arange(-nobj // 2, nobj // 2, dtype='float32') / nobj
    vx, vy = np.meshgrid(v, v, indexing='ij')
    g = fftshift(np.exp(-smooth * (vx**2 + vy**2)).astype('float32'))
    star = ifft2(fft2(star) * g).real
    star = star / star.max() * (np.pi / 8)          # phase range [0, pi/8]
    return (-star + 1j * star / delta_beta).astype('complex64')


# -------------------------------------------------------- 3-D: the phantom --
def _frame_edges(cube, p1, p2):
    """The 12 edges of the axis-aligned cube [p1, p2]^3, set to 1."""
    for a, b in ((p1, p1), (p1, p2), (p2, p1), (p2, p2)):
        cube[p1:p2, a, b] = 1
        cube[a, p1:p2, b] = 1
        cube[a, b, p1:p2] = 1


def _rotate3d(vol, ang_xy=28, ang_xz=45, order=1):
    a, b = np.deg2rad(ang_xy), np.deg2rad(ang_xz)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    A = np.linalg.inv(Ry @ Rz)
    c = (np.array(vol.shape) - 1) / 2.0
    return ndimage.affine_transform(vol, A, offset=c - A @ c, order=order,
                                    mode='constant', cval=0.0, prefilter=False)


def phantom3d(n, delta=1.0, beta=1e-2):
    """complex64 (n, n, n): nested cube frames, rotated off-axis and smoothed.

    Edges in every direction and a wide range of feature sizes, which is what
    makes it a fair test of resolution and of the position refinement.
    """
    amps = np.array([3, -3, 1, 3, -4, 1, 4], dtype='float32')
    dil = (np.array([33, 28, 25, 21, 16, 10, 3], dtype='float32') / 256.0) * n
    ax = np.arange(-n // 2, n // 2, dtype='float32')
    x, y, z = np.meshgrid(ax, ax, ax, indexing='ij')
    r2 = x * x + y * y + z * z
    del x, y, z

    obj = np.zeros((n, n, n), dtype='float32')
    cube = np.zeros((n, n, n), dtype='float32')
    r = int(n * 0.2)
    for amp, d in zip(amps, dil):
        cube.fill(0.0)
        _frame_edges(cube, n // 2 - r // 2, n // 2 + r // 2)
        fc = fftn(fftshift(cube), workers=-1)
        fs = fftn(fftshift((r2 < d * d).astype('float32')), workers=-1)
        obj += amp * (fftshift(ifftn(fc * fs, workers=-1)).real > 1.0)

    obj = _rotate3d(obj)
    obj = np.roll(obj, (-10 * n // 256, -15 * n // 256), axis=(1, 2))
    np.maximum(obj, 0, out=obj)

    v = np.arange(-n // 2, n // 2, dtype='float32') / n
    vx, vy, vz = np.meshgrid(v, v, v, indexing='ij')
    filt = fftshift(np.exp(-3.0 * (vx**2 + vy**2 + vz**2)).astype('float32'))
    obj = ifftn(fftn(obj) * filt).real
    obj[obj < 0] = 0
    return (obj * (-delta + 1j * beta)).astype('complex64')



def _chip_z(thick, nlayer=4):
    """Substrate, gate and metal thicknesses and the oxide gap, in voxels."""
    t_sub, t_g, t_m = int(0.3 * thick), max(2, thick // 24), max(2, int(0.09 * thick))
    gap = max(2, (thick - t_sub - t_g - nlayer * t_m) // (nlayer + 1))
    return t_sub, t_g, t_m, gap


def chip_layers(n, thick=None):
    """z indices (in the n-cube) through the gate layer and the four metal layers."""
    thick = n // 4 if thick is None else thick
    t_sub, t_g, t_m, gap = _chip_z(thick)
    z0 = n // 2 - thick // 2
    return [z0 + t_sub + t_g // 2] + [z0 + t_sub + t_g + gap + k * (t_m + gap) + t_m // 2
                                      for k in range(4)]


def chip_phantom(n, thick=None, seed=3):
    """complex64 (n, n, n): an integrated-circuit-like flat sample, a slab
    |z| < thick/2 (default n/4) inside a 0.62 n square.

    Bottom up: silicon substrate with a field of transistor-gate rectangles on
    top, then four copper wiring layers alternating along x and y, from fine
    to coarse pitch, broken at random points, joined by tungsten vias, all in
    oxide.  Values are delta-like with beta/delta per material.
    """
    rng = np.random.default_rng(seed)
    thick = n // 4 if thick is None else thick
    # (delta, beta) per material, scaled like phantom3d (peak ~4)
    SI, OX, CU, W, POLY = (0.6, 0.004), (0.4, 0.002), (3.0, 0.06), (4.0, 0.12), (1.2, 0.008)
    lat = int(0.62 * n) // 2 * 2
    l0 = (n - lat) // 2
    dz = np.zeros((thick, lat, lat), 'float32')
    bz = np.zeros_like(dz)

    def put(z0, z1, mask, mat):
        dz[z0:z1][:, mask] = mat[0]
        bz[z0:z1][:, mask] = mat[1]

    full = np.ones((lat, lat), bool)
    t_sub, t_g, t_m, gap = _chip_z(thick)
    put(0, thick, full, OX)                         # oxide everywhere
    put(0, t_sub, full, SI)                         # substrate
    # transistor gates: small rectangles in rows on top of the substrate
    g = np.zeros((lat, lat), bool)
    for y in range(3, lat - 6, 7):
        x = 3
        while x < lat - 6:
            w = rng.integers(2, 5)
            if rng.random() < 0.8:
                g[y:y + 3, x:x + w] = True
            x += w + rng.integers(2, 4)
    put(t_sub, t_sub + t_g, g, POLY)

    # four metal layers: (direction, pitch, width), fine to coarse
    layers = [('x', 6, 3), ('y', 8, 4), ('x', 12, 6), ('y', 20, 10)]
    z = t_sub + t_g + gap
    prev, zprev = None, None
    for d, pitch, width in layers:
        m = np.zeros((lat, lat), bool)
        for c in range(pitch // 2, lat - width, pitch):
            # a track broken into random segments
            s = 0
            while s < lat:
                seg = rng.integers(lat // 8, lat // 2)
                if rng.random() < 0.85:
                    if d == 'x':
                        m[c:c + width, s:s + seg] = True
                    else:
                        m[s:s + seg, c:c + width] = True
                s += seg + rng.integers(2, 2 * pitch)
        put(z, z + t_m, m, CU)
        if prev is not None:                         # vias where tracks cross
            both = np.argwhere(prev & m)
            pick = both[rng.random(len(both)) < 0.02]
            v = np.zeros((lat, lat), bool)
            for y, x in pick:
                v[y:y + 2, x:x + 2] = True
            put(zprev + t_m, z, v, W)
        prev, zprev = m, z
        z += t_m + gap

    # a little smoothing (no voxel-sharp edges), then into the cube
    dz = ndimage.gaussian_filter(dz, 0.7)
    bz = ndimage.gaussian_filter(bz, 0.7)
    obj = np.zeros((n, n, n), 'complex64')
    z0 = n // 2 - thick // 2
    obj[z0:z0 + thick, l0:l0 + lat, l0:l0 + lat] = -dz + 1j * bz
    return obj


# ------------------------------------------------------------- the probe ----
def id16a_probe(n, ndist=1, smooth=4.0):
    """complex64 (ndist, n, n): the measured ID16A probe, cropped and smoothed.

    Normalised to unit mean amplitude so the data are ~1 and the regularisation
    weights mean the same thing at any size.
    """
    from holotomocupy.utils import read_tiff

    fetch_probe()
    a = read_tiff(os.path.join(PRB_DIR, PRB_FILES[0]))[:ndist]
    p = read_tiff(os.path.join(PRB_DIR, PRB_FILES[1]))[:ndist]
    if a.shape[0] < ndist:
        raise ValueError(f'probe has {a.shape[0]} planes, need ndist={ndist}')
    if n > a.shape[1]:
        raise ValueError(f'probe is {a.shape[1]}^2, too small for n={n}')
    prb = (a * np.exp(1j * p)).astype('complex64')
    c0, c1 = prb.shape[1] // 2, prb.shape[2] // 2
    prb = prb[:, c0 - n // 2:c0 + n // 2, c1 - n // 2:c1 + n // 2]

    v = np.arange(-n // 2, n // 2, dtype='float32') / n
    vx, vy = np.meshgrid(v, v, indexing='ij')
    filt = fftshift(np.exp(-smooth * (vx**2 + vy**2)).astype('float32'))
    prb = ifft2(fft2(prb) * filt).astype('complex64')
    return prb / np.mean(np.abs(prb), axis=(1, 2))[:, None, None]


# ------------------------------------------------- the coded aperture --
def coded_aperture(ncode, cell=8, phase=1.0, absorption=0.1, fill=0.5, seed=0):
    """complex64 (ncode, ncode): a random binary mask of cell x cell squares
    (a fraction `fill` of them covered), edges softened by half a pixel so the
    sub-pixel FFT shift does not ring, as a transmission exp(-(i phase + absorption) b)."""
    rng = np.random.default_rng(seed)
    m = -(-ncode // cell)
    b = np.kron(rng.random((m, m)) < fill, np.ones((cell, cell)))[:ncode, :ncode]
    b = ndimage.gaussian_filter(b.astype('float32'), 0.5, mode='wrap')
    return np.exp(-(1j * phase + absorption) * b).astype('complex64')
