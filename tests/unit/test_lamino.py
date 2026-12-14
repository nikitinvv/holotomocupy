#!/usr/bin/env python
"""The laminography operator (lamino.py) on one rank.

    python tests/unit/test_lamino.py

L is checked against a direct evaluation of the discrete Fourier-slice sum it
approximates (USFFT accuracy 1e-3), against Tomo.R at phi = pi/2, for
adjointness, and chunk-size independence.  The MPI split is in test_mpi.py.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, run                                    # noqa: E402

from holotomocupy.lamino import Lamino                            # noqa: E402
from holotomocupy.utils import make_pinned                        # noqa: E402

rng = np.random.default_rng(7)


def cx(*shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype('complex64')


def pinned(a):
    b = make_pinned(a.shape, 'complex64')
    b[:] = a
    return b


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def direct(f, theta, phi, deth, detw):
    """The sum L approximates: the slice of the object's DFT at the tilted
    frequencies, zero outside the spectrum square, inverse-DFT'd on the
    detector, both origins at (n-1)/2, scaled by 1/sqrt(n2 ntheta)."""
    n0, n1, n2 = f.shape
    c = lambda n: np.arange(n) - (n - 1) / 2
    ku = (np.arange(detw) - detw // 2) / detw
    kv = (np.arange(deth) - deth // 2) / deth
    KV, KU = np.meshgrid(kv, ku, indexing='ij')
    out = np.zeros((len(theta), deth, detw), complex)
    for t, th in enumerate(theta):
        kx = KU * np.cos(th) + KV * np.cos(phi) * np.sin(th)
        ky = -KU * np.sin(th) + KV * np.cos(phi) * np.cos(th)
        e = lambda k, n: np.exp(-2j * np.pi * k[..., None] * c(n))
        F = np.einsum('zyx,ijz,ijy,ijx->ij', f, e(KV * np.sin(phi), n0),
                      e(ky, n1), e(kx, n2))
        F[(np.abs(kx) > 0.5) | (np.abs(ky) > 0.5)] = 0
        out[t] = (np.exp(2j * np.pi * np.outer(c(deth), kv)) @ F
                  @ np.exp(2j * np.pi * np.outer(ku, c(detw))))
    return out / (deth * detw * math.sqrt(n2 * len(theta)))


GEOMS = [  # n0, n1, n2, deth, detw, ntheta, phi (deg)
    (8, 16, 16, 12, 16, 6, 60),
    (10, 16, 20, 14, 22, 5, 30),
    (8, 16, 16, 8, 16, 7, 90),
]


def test_against_direct_sum():
    for n0, n1, n2, deth, detw, nt, deg in GEOMS:
        th = (np.linspace(0, 2 * np.pi, nt, endpoint=False) + 0.1).astype('float32')
        f = cx(n0, n1, n2)
        L = Lamino(n0, n1, n2, deth, detw, th, math.radians(deg))
        p = pinned(np.zeros((nt, deth, detw)))
        L.fwd(pinned(f), p)
        e = rel(p, direct(f.astype(complex), th.astype(float), math.radians(deg), deth, detw))
        check(f'L vs direct sum {(n0, n1, n2, deth, detw)} phi {deg}', e < 1e-3, f'rel {e:.2e}')


def test_adjoint():
    for n0, n1, n2, deth, detw, nt, deg in GEOMS + [(16, 32, 32, 24, 32, 9, 61)]:
        th = np.linspace(0, 2 * np.pi, nt, endpoint=False).astype('float32')
        mask = rng.random((n1, n2)).astype('float32')
        L = Lamino(n0, n1, n2, deth, detw, th, math.radians(deg), mask=mask)
        f, d = cx(n0, n1, n2), cx(nt, deth, detw)
        p, u = pinned(np.zeros((nt, deth, detw))), pinned(np.zeros_like(f))
        L.fwd(pinned(f), p)
        L.adj(pinned(d), u)
        lhs, rhs = np.vdot(d, p), np.vdot(u, f)
        scale = np.linalg.norm(p) * np.linalg.norm(d)
        check(f'<Lf, d> = <f, L^H d> {(n0, n1, n2, deth, detw)} phi {deg}',
              abs(lhs - rhs) < 1e-5 * scale, f'|diff| {abs(lhs - rhs):.2e} of {scale:.2e}')


def test_matches_tomo_at_90_degrees():
    """phi = pi/2, deth = n0: the same transform as Tomo.R ('init')."""
    import cupy as cp
    from holotomocupy.tomo import Tomo
    n, nz, nt = 32, 8, 10
    th = np.linspace(0, np.pi, nt, endpoint=False).astype('float32')
    f = cx(nz, n, n)
    rt = Tomo(n, nz, th, -1.0).fwd(cp.asarray(f)).get()
    p = pinned(np.zeros((nt, nz, n)))
    Lamino(nz, n, n, nz, n, th, math.pi / 2).fwd(pinned(f), p)
    e = rel(p, rt)
    check('L(phi = 90) == Tomo.R', e < 1e-3, f'rel {e:.2e}')


def test_chunk_size_independent():
    n0, n1, n2, deth, detw, nt = 16, 32, 32, 24, 32, 9
    th = np.linspace(0, np.pi, nt).astype('float32')
    f, d = cx(n0, n1, n2), cx(nt, deth, detw)
    res = []
    for mem in (1 << 30, 1):              # whole axes, then one row/angle per chunk
        L = Lamino(n0, n1, n2, deth, detw, th, math.radians(61), mem=mem)
        p, u = pinned(np.zeros((nt, deth, detw))), pinned(np.zeros_like(f))
        L.fwd(pinned(f), p)
        L.adj(pinned(d), u)
        res.append((p.copy(), u.copy(), L.chunks()))
    ef, ea = rel(res[1][0], res[0][0]), rel(res[1][1], res[0][1])
    check('chunked == whole', ef < 1e-6 and ea < 1e-6,
          f'fwd {ef:.1e} adj {ea:.1e}, chunks {res[0][2]["c1"], res[0][2]["cv"], res[0][2]["ct"]}'
          f' vs {res[1][2]["c1"], res[1][2]["cv"], res[1][2]["ct"]}')


def test_adj_keeps_its_input():
    n0, n1, n2, deth, detw, nt = 8, 16, 16, 8, 16, 5
    th = np.linspace(0, np.pi, nt).astype('float32')
    L = Lamino(n0, n1, n2, deth, detw, th, math.radians(70))
    d = pinned(cx(nt, deth, detw))
    d0 = d.copy()
    L.adj(d, pinned(np.zeros((n0, n1, n2))))
    check('adj leaves proj untouched', np.array_equal(d, d0))


if __name__ == '__main__':
    sys.exit(run(globals()))
