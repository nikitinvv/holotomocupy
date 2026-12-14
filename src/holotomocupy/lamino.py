"""Laminography operator L = F2^-1 G2 G1 on the GPU, over MPI ranks.

By the Fourier slice theorem the 2-D spectrum of the projection at rotation
angle theta is a plane through the object's 3-D spectrum.  With phi the angle
between the rotation axis (z) and the beam (phi = pi/2 is tomography), the
detector frequency (ku, kv) sits at

    kz = kv sin(phi)
    kx = ku cos(theta) + kv cos(phi) sin(theta)
    ky = -ku sin(theta) + kv cos(phi) cos(theta)

kz depends on kv only, so the 3-D USFFT factors into

    G1   1-D USFFT along z for every (y, x) column      (n0, n1, n2) -> (deth, n1, n2)
    G2   2-D USFFT in (y, x) for every detector row     -> (ntheta, deth, detw)
    F2   centred inverse 2-D FFT for every angle        -> projections

Each stage needs a different axis whole, so with P ranks the data moves
between four block decompositions (get_local_chunk on each axis):

    obj z-slab -T1-> y-slab -G1-> y-slab -T2-> row-slab -G2-> row-slab -T3-> theta-slab -F2

The whole pipeline stays on the GPU: obj goes up once, proj comes back once,
and the transposes move GPU buffers with NCCL (MPI through pinned host memory
when ranks share a GPU).  Every send block is contiguous; the receiver keeps
one block per source rank and the next pass assembles them.  Conventions match
Tomo (method 'init'): rotation axis and detector centre at (n-1)/2, samples
outside the spectrum square set to zero, the same 1/sqrt(n2 ntheta) scale, so
at phi = pi/2 and deth = n0 L reproduces Tomo.R.
"""
import math

import numpy as np
import cupy as cp
from cupy.cuda import cufft
from mpi4py import MPI

from .cuda_kernels import lamino_module
from .mpi_functions import (BlockAlltoall, DeviceAlltoall, get_local_chunk, nccl_from_mpi,
                            nccl_usable)
from .utils import make_pinned, timer

EPS = 1e-3            # USFFT accuracy, as Tomo
_k = {name: lamino_module.get_function(name) for name in
      ('deapod1d', 'gather1d', 'gather1d_adj', 'deapod2d', 'gather2d', 'scatter2d',
       'checker')}


def _gridding(n):
    """Gaussian width mu and half-stencil m for an n-point axis (Tomo's choice)."""
    mu = -math.log(EPS) / (2 * n * n)
    m = math.ceil(2 * n / math.pi * math.sqrt(-mu * math.log(EPS) + (mu * n) ** 2 / 4))
    return mu, m


def _cdiv(a, b):
    return -(-a // b)


class Lamino:
    """L: obj (local_n0, n1, n2) z-slab -> proj (local_ntheta, deth, detw)
    theta-slab, both complex64 numpy (pinned) arrays; adj is L^H.

    phi: angle between rotation axis and beam, radians.  mask: optional
    (n1, n2) float32 multiplier applied to the object in L and L^H.  mem:
    GPU bytes per pass for the chunks and the FFT scratch, on top of two
    buffers of this rank's volume (or projection) share.
    """

    def __init__(self, n0, n1, n2, deth, detw, theta, phi, comm=None, mask=None,
                 mem=2 << 30):
        for name, v in (('n0', n0), ('n1', n1), ('n2', n2), ('deth', deth), ('detw', detw)):
            if v % 2:
                raise ValueError(f"lamino: {name} must be even, got {v}")
        if not 0 < phi <= math.pi / 2 + 1e-6:
            raise ValueError(f"lamino: phi must be in (0, pi/2], got {phi}")
        self.n0, self.n1, self.n2, self.deth, self.detw = n0, n1, n2, deth, detw
        self.theta = np.asarray(theta, dtype='float32')
        self.ntheta = len(self.theta)
        self.phi = float(phi)
        self.comm = comm if comm is not None else MPI.COMM_SELF
        P, rank = self.comm.Get_size(), self.comm.Get_rank()
        self.P = P

        ch = lambda n: get_local_chunk(n, rank, P)
        self.st_obj, self.end_obj = ch(n0)
        self.st_theta, self.end_theta = ch(self.ntheta)
        ly = ch(n1)[1] - ch(n1)[0]
        r0, r1 = ch(deth)
        self.obj_shape = (self.end_obj - self.st_obj, n1, n2)
        self.proj_shape = (self.end_theta - self.st_theta, deth, detw)
        self.A = (n0, ly, n2)                       # G1 in
        self.B = (deth, ly, n2)                     # G1 out
        self.C = (r1 - r0, n1, n2)                  # G2 in
        self.D = (self.ntheta, r1 - r0, detw)       # G2 out
        self.W = self.proj_shape                    # F2^H out
        lz, lr, lt = self.obj_shape[0], r1 - r0, self.proj_shape[0]
        vol = max(map(np.prod, (self.obj_shape, self.A, self.B, self.C, self.D, self.W)))
        need = 2 * 8 * vol + mem
        free = cp.cuda.runtime.memGetInfo()[0]
        if self.comm.allreduce(int(need > free), op=MPI.MAX):
            raise MemoryError(f"lamino: {need / 2**30:.1f} GB of GPU memory per rank needed, "
                              f"{free / 2**30:.1f} GB free; use more ranks")
        self.transport = 'none'
        if P > 1:
            yb = [get_local_chunk(n1, q, P) for q in range(P)]
            rb = [get_local_chunk(deth, q, P) for q in range(P)]
            tb = [get_local_chunk(self.ntheta, q, P) for q in range(P)]
            zb = [get_local_chunk(n0, q, P) for q in range(P)]
            # one block per peer: obj y-cuts sent by T1, (lr, ly_q, n2) received
            # for G2, (lt, lr_q, detw) received for F2
            self._r1 = [((lz, e - s, n2), s) for s, e in yb]
            self._r2 = [((lr, e - s, n2), s) for s, e in yb]
            self._r3 = [((lt, e - s, detw), s) for s, e in rb]
            cnt = lambda lay: [int(np.prod(sh)) for sh, _ in lay]
            c1 = (cnt(self._r1), [(e - s) * ly * n2 for s, e in zb], n2)
            c2 = ([(e - s) * ly * n2 for s, e in rb], cnt(self._r2), n2)
            c3 = ([(e - s) * lr * detw for s, e in tb], cnt(self._r3), detw)
            if nccl_usable(self.comm):
                nc = nccl_from_mpi(self.comm)
                self.tr1, self.tr2, self.tr3 = (DeviceAlltoall(nc, rank, *c[:2]) for c in (c1, c2, c3))
                self.transport = 'nccl'
            else:                                 # ranks share a GPU: NCCL refuses
                hs, hr = make_pinned([int(vol)], 'complex64'), make_pinned([int(vol)], 'complex64')
                self.tr1, self.tr2, self.tr3 = (_HostAlltoall(self.comm, *c, hs, hr)
                                                for c in (c1, c2, c3))
                self.transport = 'mpi-host'
        self._X = cp.empty(int(vol), dtype='complex64')
        self._Y = cp.empty(int(vol), dtype='complex64')
        self._rows = cp.arange(r0, r1, dtype='int32')       # this rank's detector rows

        # gridding: G1 along z, G2 in (y, x); one stencil half-width for both of G2
        self.mu0, self.m0 = _gridding(n0)
        self.mu1, m1 = _gridding(n1)
        self.mu2, m2 = _gridding(n2)
        self.m2d = max(m1, m2)
        if self.m0 > 8 or self.m2d != 4:
            raise ValueError("lamino: the kernels assume m2d = 4 (EPS 1e-3) and m0 <= 8")
        # (-1)^(N/2) of each centred FFT folded into the constants
        self.s1 = np.float32(math.sqrt(math.pi / self.mu0) / (2 * n0) * (-1) ** n0)
        self.s2 = np.float32(math.pi / math.sqrt(self.mu1 * self.mu2) / (4 * n1 * n2)
                             * (-1) ** (n1 + n2) / math.sqrt(n2 * self.ntheta))
        self.s3 = np.float32((-1) ** (deth // 2 + detw // 2) / (deth * detw))
        self.cphi = np.float32(math.cos(self.phi))
        self.sphi = np.float32(math.sin(self.phi))
        self._cth = cp.asarray(np.cos(self.theta).astype('float32'))
        self._sth = cp.asarray(np.sin(self.theta).astype('float32'))
        self._mask = cp.asarray(np.ones((n1, n2)) if mask is None else mask, dtype='float32')
        self.tb = min(32, 2 * n1, 2 * n2)                  # scatter2d tile (LTS)
        self.ntx = _cdiv(2 * n2, self.tb)
        self.nty = _cdiv(2 * n1, self.tb)

        # chunk sizes from the per-pass budget
        c8 = 8
        per1 = c8 * n2 * 4 * n0
        per2 = c8 * 9 * n1 * n2 + 8
        per3 = c8 * deth * detw * 2
        self.c1 = int(max(1, min(ly, mem // per1)))
        self.cv = int(max(1, min(r1 - r0, mem // per2)))
        self.ct = int(max(1, min(self.proj_shape[0], mem // per3)))

        self._fde1 = cp.empty((2 * n0, self.c1 * n2), dtype='complex64')
        self._fde2 = cp.empty((self.cv, 2 * n1, 2 * n2), dtype='complex64')
        self._buf3 = cp.empty((self.ct, deth, detw), dtype='complex64')
        self._stage2 = cp.empty((self.cv, n1, n2), dtype='complex64') if P > 1 else None
        nb = self.c1 * n2
        self._plan1 = cufft.PlanNd((2 * n0,), (2 * n0,), nb, 1, (2 * n0,), nb, 1,
                                   cufft.CUFFT_C2C, nb, 'C', -1, None)
        p2 = (2 * n1, 2 * n2)
        self._plan2 = cufft.PlanNd(p2, p2, 1, 4 * n1 * n2, p2, 1, 4 * n1 * n2,
                                   cufft.CUFFT_C2C, self.cv, 'C', -1, None)
        p3 = (deth, detw)
        self._plan3 = cufft.PlanNd(p3, p3, 1, deth * detw, p3, 1, deth * detw,
                                   cufft.CUFFT_C2C, self.ct, 'C', -1, None)

    def chunks(self):
        return dict(c1=self.c1, cv=self.cv, ct=self.ct, tile=self.tb, m=(self.m0, self.m2d),
                    transport=self.transport, buf_gb=round(2 * self._X.nbytes / 2**30, 3))

    def _drive(self, run, chunk, axis_out, axis_inp, nout, *args):
        """Run a pass body chunk by chunk over GPU arrays, sliced in place (the
        kernels take row strides).  Arrays whose axis has the chunked length
        are sliced, the rest passed whole."""
        size = args[nout].shape[axis_inp]

        def cut(x, axis, s, e):
            if x.ndim > axis and x.shape[axis] == size:
                sl = [slice(None)] * x.ndim
                sl[axis] = slice(s, e)
                return x[tuple(sl)]
            return x
        for s in range(0, size, chunk):
            e = min(size, s + chunk)
            run(self, *[cut(x, axis_out, s, e) for x in args[:nout]],
                *[cut(x, axis_inp, s, e) for x in args[nout:]])

    def _view(self, buf, shape):
        return buf[:int(np.prod(shape))].reshape(shape)

    def _blocks(self, buf, layout):
        """Consecutive views of buf as [(block, offset)], empty blocks dropped."""
        res, o = [], 0
        for shape, off in layout:
            n = int(np.prod(shape))
            if n:
                res.append((buf[o:o + n].reshape(shape), off))
            o += n
        return res

    # ---------------------------------------------------------------- stages

    def _g1(self, out, inp, adj):
        """G1 (adj=0): (n0, ly, n2) -> (deth, ly, n2); G1^H (adj=1) the reverse."""
        def run(cl, o, i):
            # a short last chunk keeps the full-chunk row stride
            ncol = i.shape[1] * cl.n2
            ldo, ldi, ldf = o.strides[0] // 8, i.strides[0] // 8, cl._fde1.shape[1]
            mu, blk = np.float32(cl.mu0), (128, 1, 1)
            if not adj:
                _k['deapod1d']((_cdiv(ncol, 128), 2 * cl.n0), blk,
                               (cl._fde1, i, cl.n0, ncol, ldf, ldi, mu, 0))
                cl._plan1.fft(cl._fde1, cl._fde1, cufft.CUFFT_FORWARD)
                _k['gather1d']((_cdiv(ncol, 128), cl.deth), blk,
                               (o, cl._fde1, cl.n0, ncol, ldf, ldo, cl.deth, cl.sphi,
                                cl.m0, mu, cl.s1))
            else:
                _k['gather1d_adj']((_cdiv(ncol, 128), 2 * cl.n0), blk,
                                   (cl._fde1, i, cl.n0, ncol, ldf, ldi, cl.deth, cl.sphi,
                                    cl.m0, mu, cl.s1))
                cl._plan1.fft(cl._fde1, cl._fde1, cufft.CUFFT_INVERSE)
                _k['deapod1d']((_cdiv(ncol, 128), 2 * cl.n0), blk,
                               (cl._fde1, o, cl.n0, ncol, ldf, ldo, mu, 1))
        self._drive(run, self.c1, 1, 1, 1, out, inp)

    def _g2(self, out, inp, adj):
        """G2: blocks [(nr, ly_q, n2), y_q] -> (ntheta, nr, detw); G2^H the reverse.
        The blocks tile y; more than one is staged into (nr, n1, n2) on the GPU."""
        mu1, mu2 = np.float32(self.mu1), np.float32(self.mu2)
        geo = lambda cl, nr, ldr: (cl.ntheta, nr, ldr, cl.deth, cl.detw, cl.n1, cl.n2,
                                   cl.cphi, cl.sphi, cl.m2d, mu1, mu2, cl.s2)
        dgrid = lambda cl, nr: (_cdiv(2 * cl.n2, 32), _cdiv(2 * cl.n1, 8), nr)
        blks = out if adj else inp
        if not blks:
            return
        ys = [y for _, y in blks]
        nb = len(blks)
        if adj:
            # rows ride along as (1, nr) so the axis-1 chunking slices them too
            def run(cl, *a):
                os, i, rows = a[:nb], a[nb], a[nb + 1]
                nr, ldr = os[0].shape[0], i.strides[0] // (8 * cl.detw)
                _k['scatter2d']((cl.ntx * cl.nty, nr), (32,),
                                (cl._fde2, i, cl._cth, cl._sth, rows) + geo(cl, nr, ldr)
                                + (cl.tb, cl.ntx))
                cl._plan2.fft(cl._fde2, cl._fde2, cufft.CUFFT_INVERSE)
                dst = os[0] if nb == 1 else cl._stage2[:nr]
                _k['deapod2d'](dgrid(cl, nr), (32, 8, 1),
                               (cl._fde2, dst, cl._mask, cl.n1, cl.n2, nr, mu1, mu2, 1))
                if nb > 1:
                    for o, y in zip(os, ys):
                        o[:] = dst[:, y:y + o.shape[1]]
            self._drive(run, self.cv, 0, 1, nb, *[b for b, _ in blks], inp, self._rows[None])
        else:
            def run(cl, o, *a):
                ins, rows = a[:nb], a[nb]
                nr, ldr = ins[0].shape[0], o.strides[0] // (8 * cl.detw)
                src = ins[0]
                if nb > 1:
                    src = cl._stage2[:nr]
                    for i, y in zip(ins, ys):
                        src[:, y:y + i.shape[1]] = i
                _k['deapod2d'](dgrid(cl, nr), (32, 8, 1),
                               (cl._fde2, src, cl._mask, cl.n1, cl.n2, nr, mu1, mu2, 0))
                cl._plan2.fft(cl._fde2, cl._fde2, cufft.CUFFT_FORWARD)
                _k['gather2d']((_cdiv(cl.detw, 32), _cdiv(cl.ntheta, 8), nr), (32, 8, 1),
                               (o, cl._fde2, cl._cth, cl._sth, rows) + geo(cl, nr, ldr))
            self._drive(run, self.cv, 1, 0, 1, out, *[b for b, _ in blks], self._rows)

    def _f2(self, out, inp, adj):
        """F2 (adj=0): blocks [(nt, nr_q, detw), r_q] -> (nt, deth, detw), centred
        inverse FFT per angle; F2^H the reverse.  Blocks tile the rows."""
        blks = out if adj else inp
        if not blks:
            return
        rs = [r for _, r in blks]
        nb = len(blks)

        def grid(cl, n):
            return (_cdiv(cl.detw, 32), _cdiv(cl.deth, 8), n)
        if not adj:
            def run(cl, o, *ins):
                n = o.shape[0]
                b = cl._buf3[:n]
                for i, r in zip(ins, rs):
                    b[:, r:r + i.shape[1]] = i
                cl._plan3.fft(cl._buf3, cl._buf3, cufft.CUFFT_INVERSE)
                _k['checker'](grid(cl, n), (32, 8, 1), (o, b, n, cl.deth, cl.detw, cl.s3))
            self._drive(run, self.ct, 0, 0, 1, out, *[b for b, _ in blks])
        else:
            def run(cl, *a):
                os, i = a[:nb], a[nb]
                n = i.shape[0]
                b = cl._buf3[:n]
                _k['checker'](grid(cl, n), (32, 8, 1), (b, i, n, cl.deth, cl.detw, cl.s3))
                cl._plan3.fft(cl._buf3, cl._buf3, cufft.CUFFT_FORWARD)
                for o, r in zip(os, rs):
                    o[:] = b[:, r:r + o.shape[1]]
            self._drive(run, self.ct, 0, 0, nb, *[b for b, _ in blks], inp)

    # ---------------------------------------------------------------- L, L^H

    # X and Y ping-pong on the GPU: each step reads one and writes the other

    @timer
    def fwd(self, obj, proj):
        """proj = L obj; obj and proj are host (pinned) arrays"""
        X, Y, P = self._X, self._Y, self.P
        o = self._view(Y, self.obj_shape)
        o.set(obj)
        if P > 1:
            for blk, y in self._blocks(X, self._r1):
                blk[:] = o[:, y:y + blk.shape[1]]
            self.tr1.forward(X, Y)
        b = self._view(X, self.B)
        self._g1(b, self._view(Y, self.A), 0)
        if P > 1:
            self.tr2.forward(X, Y)
            d = self._view(X, self.D)
            self._g2(d, self._blocks(Y, self._r2), 0)
            self.tr3.forward(X, Y)
            p = self._view(X, self.proj_shape)
            self._f2(p, self._blocks(Y, self._r3), 0)
        else:
            p = self._view(Y, self.D)
            self._g2(p, [(b, 0)], 0)
            self._f2(p, [(p, 0)], 0)
        p.get(out=proj)
        return proj

    @timer
    def adj(self, proj, obj):
        """obj = L^H proj; proj is not modified"""
        X, Y, P = self._X, self._Y, self.P
        p = self._view(X, self.proj_shape)
        p.set(proj)
        b = self._view(X, self.B)
        if P > 1:
            self._f2(self._blocks(Y, self._r3), p, 1)
            self.tr3.backward(Y, X)
            self._g2(self._blocks(Y, self._r2), self._view(X, self.D), 1)
            self.tr2.backward(Y, X)
        else:
            w = self._view(Y, self.W)
            self._f2([(w, 0)], p, 1)
            self._g2([(b, 0)], w, 1)
        a = self._view(Y, self.A)
        self._g1(a, b, 1)
        o = a
        if P > 1:
            self.tr1.backward(Y, X)
            o = self._view(Y, self.obj_shape)
            for blk, y in self._blocks(X, self._r1):
                o[:, y:y + blk.shape[1]] = blk
        o.get(out=obj)
        return obj


class _HostAlltoall:
    """DeviceAlltoall's interface through pinned host buffers and MPI, for
    ranks that share a GPU (NCCL refuses them)."""

    def __init__(self, comm, scounts, rcounts, unit, hs, hr):
        self.a2a = BlockAlltoall(comm, scounts, rcounts, unit)
        self.ns, self.nr, self.hs, self.hr = int(sum(scounts)), int(sum(rcounts)), hs, hr

    def forward(self, send, recv):
        send[:self.ns].get(out=self.hs[:self.ns])
        self.a2a.forward(self.hs, self.hr)
        recv[:self.nr].set(self.hr[:self.nr])

    def backward(self, recv, send):
        recv[:self.nr].get(out=self.hr[:self.nr])
        self.a2a.backward(self.hr, self.hs)
        send[:self.ns].set(self.hs[:self.ns])
