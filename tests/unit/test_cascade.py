#!/usr/bin/env python
"""The whole forward cascade F0(F1(F2(F3(x)))) and its two differentials.

    python tests/unit/test_cascade.py

`test_derivatives.py` covers F0 alone.  This covers the levels above it, in
the composition they are actually used in:

    F3  the B-spline/FFT shift of the projection onto the object plane, at
        the fixed per-angle demagnification of a (non-zero) shrink fit
    F2  exp(i psi), the fused transmission
    F1  multiply by the probe, then Fresnel propagate
    F0  the data misfit

The value, gradient and Hessian are the production per-chunk sweeps
(`apply_F_from`, `gradient_chain`, `hessian_sweep`); the first differential is
chained here:

    value     F0(apply_F_from(x, 1), d)
    gradient  gradient_chain(x, d)
    forward   fx, y = dF[id](x, y)      for id = 3..1,  then dF0
    hessian   hessian_sweep(x, y, y, d)[0]

and they are checked against each other and against finite differences:

  * <grad, y> == dF[chain][y]        -- the adjoint of every gF level at once
  * (value(x+hy) - value(x-hy)) / 2h            == dF   to 1%
  * (value(x+hy) + value(x-hy) - 2 value) / h^2 == d2F  to 1%

A missing conjugate or a dropped term at any level breaks one of the three.
"""
import os
import sys

import numpy as np
import cupy as cp
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, close, run                      # noqa: E402

FLOOR = 5e-7          # float32 rounding of the objective: measured up to ~2.2e-7 * f0

from mpi4py import MPI                                            # noqa: E402
from holotomocupy.rec_mpi import Rec                               # noqa: E402
from holotomocupy.utils import redot                               # noqa: E402
from holotomocupy import shrink                                    # noqa: E402

N, NZ, NTHETA, NDIST = 32, 32, 6, 2
NOBJ = 3 * N // 2
HS = np.array([1.6e-1, 8e-2, 4e-2, 2e-2, 1e-2])
rng = np.random.default_rng(5)


def _rec(model='intensity', psf_sigma=0.0, **kw):
    """kw passes extra Rec config keys straight through."""
    theta = np.linspace(0, np.pi, NTHETA, endpoint=False).astype('float32')
    return Rec(SimpleNamespace(check_approx=False,
        energy=17.1, detector_pixelsize=1.4760147601476e-6 * 16,
        focustodetectordistance=1.217,
        z1=np.array([5.110, 5.464])[:NDIST] * 1e-3, theta=theta,
        ndist=NDIST, ntheta=NTHETA, nz=NZ, n=N, nzobj=NOBJ, nobj=NOBJ,
        mask=0.9, lam_prbfit=0, lam_laplacian=0, rho=[1, 1, 1],
        niter=1, nchunk=NTHETA, checkpoint_step=-1, error_step=-1,
        start_iter=0, model=model, psf_sigma=psf_sigma, comm=MPI.COMM_WORLD,
        shift_type='cubic',     # written for the B-spline shift; fft fails 3 pos/prb checks here
        **kw))


def _cx(shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype('complex64')


class Cascade:
    """One chunk, one distance: the production loops, callable directly."""

    def __init__(self, cl, j=0):
        self.cl, self.j = cl, j
        self._pshape = (NTHETA, cl.nzobj, cl.nobj)
        # a state the model can actually be at: a random object and probe, a
        # small displacement, and a non-zero shrink so F3 also magnifies
        self.proj = cp.asarray(_cx(self._pshape) * 0.1)
        # |psi| kept off zero: under AMP_FLOOR the amplitude model's
        # derivatives are deliberately not those of its energy
        self.prb = cp.asarray(0.3 * _cx((cl.nprb, cl.nprb)) + 1.0)
        self.pos = cp.asarray((2 * (rng.random((NTHETA, 2)) - 0.5)).astype('float32'))
        # shrink A*t + B on distance j: the fit reproduces it exactly
        ab = (1e-3 * rng.standard_normal((2, 2))).astype('float32')
        cl.shrink_nd[j] = cp.asarray(ab[0] * shrink.t_grid(NTHETA)[:, None] + ab[1])
        cl.setup_shrink()
        self.d = cp.asarray(np.abs(rng.standard_normal((NTHETA, NZ, N))).astype('float32') + 0.5)

    def x(self):
        return [self.prb, self.proj, self.pos]

    def direction(self, scale=1.0):
        # each slot scaled to its variable, so the ladder stays where |psi| is
        # smooth (sqrt in the amplitude model is not analytic near zero)
        return [cp.asarray(_cx((self.cl.nprb, self.cl.nprb))) * 0.1 * scale,
                cp.asarray(_cx(self._pshape)) * 0.1 * scale,
                cp.asarray((rng.random((NTHETA, 2)) - 0.5).astype('float32')) * scale]

    def _chunk_state(self):
        """The per-distance state, as the sweeps set it.  mask_1d is pinned
        HOST memory; @gpu_batch uploads it in production."""
        cl, j = self.cl, self.j
        cl._distance(j, cp.asarray(cl.mask_1d[j]), cl.eff_demag[j])

    def _c(self, x):
        """x as the sweeps hand it to the cascade: proj as the shift's
        coefficients (_coeff, linear, so directions map the same way)."""
        return [x[0], self.cl._coeff(x[1]), *x[2:]]

    def value(self, x):
        self._chunk_state()
        return float(self.cl.F0(self.cl.apply_F_from(self._c(x), 1), self.d).get())

    def dvalue(self, x, y):
        """The chained first directional derivative, as gradients_cascade runs it."""
        cl = self._chunk_state() or self.cl
        x, y = self._c(x), self._c(y)
        for i in range(1, len(cl.F))[::-1]:
            fx, y = cl.dF[i](x, y)
            x = fx
        return float(cl.dF0(x, y, self.d).get())

    def d2value(self, x, y):
        """The second directional derivative B(y, y), from hessian_sweep."""
        cl = self._chunk_state() or self.cl
        y = self._c(y)
        return float(cl.hessian_sweep(self._c(x), y, y, self.d)[0].get())

    def gradient(self, x):
        """gradient_chain.  Returns [prb, proj, pos]."""
        cl = self._chunk_state() or self.cl
        y = cl.gradient_chain(self._c(x), self.d)
        # the chain gives the gradient in coefficient space; the gradient pass
        # applies the (self-adjoint) prefilter once, after summing the
        # distances.  The probe gradient comes back per frame; _add_grad sums it
        return [y[0].sum(0), cl.cl_shift.coeff(y[1]), y[2]]

    @staticmethod
    def step(x, h, y):
        """x + h*y, keeping every dtype: a python float promotes complex64."""
        return [(a + np.float32(h) * b).astype(a.dtype) for a, b in zip(x, y)]

    @staticmethod
    def dot(g, y):
        """<g, y> with the right inner product per slot: complex, complex, real."""
        return (float(redot(g[0], y[0])) + float(redot(g[1], y[1]))
                + float(cp.sum(g[2] * y[2])))


def _axis(c, k):
    """A direction that moves only variable k, so a broken level is named."""
    y = [cp.zeros_like(a) for a in c.x()]
    y[k] = c.direction()[k]
    return y


SLOTS = ('prb', 'proj (obj)', 'pos')


NPRBS = (0, 40)        # 0 = the detector-sized probe; 40 > 32 = the probe window


def _tag(model, nprb):
    return f'{model}, nprb={nprb or N}'


def test_gradient_is_the_adjoint_of_the_cascade():
    """<gF chain, y> == dF chain [y], per variable and for all of them at once."""
    for model, nprb in [(m, q) for m in ('intensity', 'amplitude') for q in NPRBS]:
        cl = _rec(model, nprb=nprb)
        c = Cascade(cl)
        g = c.gradient(c.x())
        for k, name in enumerate(SLOTS):
            y = _axis(c, k)
            close(f'<grad, y> == dF[y] for {name}   [{_tag(model, nprb)}]',
                  c.dot(g, y), c.dvalue(c.x(), y), 2e-3)
        y = c.direction()
        close(f'<grad, y> == dF[y], all variables   [{_tag(model, nprb)}]',
              c.dot(g, y), c.dvalue(c.x(), y), 2e-3)


RTOL = 1e-2


def test_derivatives_by_central_differences():
    """dF and d2F against central differences of the value, best step of HS.

    Not a Taylor-order fit: in float32 the window between a pre-asymptotic
    top step and rounding is about one octave of h, so a fitted slope is a
    coin toss per seed.  A difference quotient at step h cannot resolve less
    than FLOOR/h (FLOOR/h^2 for the second), so that is allowed on top of
    RTOL; a dropped or mis-scaled term above 1% still fails."""
    for model, nprb in [(m, q) for m in ('intensity', 'amplitude') for q in NPRBS]:
        c = Cascade(_rec(model, nprb=nprb))
        x = c.x()
        f0 = c.value(x)
        floor = FLOOR * max(abs(f0), 1.0)
        for k, name in enumerate(SLOTS):
            y = _axis(c, k)
            g, H = c.dvalue(x, y), c.d2value(x, y)
            r1, r2 = [], []
            for h in HS:
                fp, fm = c.value(c.step(x, h, y)), c.value(c.step(x, -h, y))
                r1.append(abs((fp - fm) / (2 * h) - g) / (RTOL * abs(g) + floor / h))
                r2.append(abs((fp + fm - 2 * f0) / h ** 2 - H)
                          / (RTOL * abs(H) + 4 * floor / h ** 2))
            tag = _tag(model, nprb)
            check(f'dF vs central difference, {name}   [{tag}]', min(r1) < 1,
                  f'best err/tol {min(r1):.2f}  (dF {g:.4g})')
            check(f'd2F vs central difference, {name}   [{tag}]', min(r2) < 1,
                  f'best err/tol {min(r2):.2f}  (d2F {H:.4g})')


def test_levels_are_all_exercised():
    """Every level must actually move the value, or the tests above are empty."""
    cl = _rec()
    c = Cascade(cl)
    x, f0 = c.x(), None
    f0 = c.value(x)
    for k, name in enumerate(SLOTS):
        y = _axis(c, k)
        f1 = c.value(c.step(x, 0.1, y))
        check(f'{name} changes the objective', abs(f1 - f0) > 1e-9 * max(abs(f0), 1),
              f'{f0:.6g} -> {f1:.6g}')


def _nfp():
    """A small RecNFP, moved off its own synthetic solution."""
    from holotomocupy.rec_nfp_mpi import RecNFP
    n, npos = 64, 8
    nobj = n + 64
    cl = RecNFP(SimpleNamespace(check_approx=False, lam_laplacian=0,
        energy=17.1, detector_pixelsize=1.4760147601476e-6 * 4,
        focustodetectordistance=1.217, z1=5.110e-3,
        ntheta=npos, nz=n, n=n, nzobj=nobj, nobj=nobj,
        rho=[1, 2, 0.1], niter=1, nchunk=4, checkpoint_step=-1, error_step=-1,
        start_iter=0, psf_sigma=0.0, shift_type='cubic',
        path_out=os.environ.get('HTC_SCRATCH', '/tmp') + '/htc_unit_nfp',
        comm=MPI.COMM_WORLD))
    cl.vars['proj'][:] = cp.asarray(_cx((nobj, nobj)) * 0.1)
    cl.vars['prb'][:] = cp.asarray(_cx((n, n)) + 1.0)
    cl.vars['pos'][:] = cp.asarray((2 * (rng.random((cl.local_ntheta, 2)) - 0.5)
                                    ).astype('float32'))
    cl.gen_data(cl.vars, cl.data)
    # move off the solution: at the truth the residual, and with it every
    # bilinear form, is identically zero and the comparison is vacuous
    cl.vars['proj'] *= 0.7
    cl.vars['prb'] += cp.asarray(_cx((n, n)) * 0.05)
    cl.precalc(cl.vars)
    return cl


def test_nfp_hessian3_matches_three_sweeps():
    """RecNFP's hessian3 is a symmetric bilinear form: B(g,e) by polarization."""
    cl = _nfp()
    cl.compute_gradient(cl.vars, cl.grads)
    # an independent direction: with e = -g the three forms coincide and the
    # comparison proves nothing
    for v in cl._var_names:
        a = cl.etas[v]
        z = rng.standard_normal(a.shape)
        if a.dtype.kind == 'c':
            z = z + 1j * rng.standard_normal(a.shape)
        a[:] = cp.asarray(z.astype(a.dtype)) * float(cp.abs(cl.grads[v]).mean())

    got = [float(v) for v in cl.hessian3(cl.vars, cl.grads, cl.etas)]
    # references from hessian3 with equal directions, B(g,e) by polarization
    s = {v: cl.grads[v] + cl.etas[v] for v in cl._var_names}
    gg = float(cl.hessian3(cl.vars, cl.grads, cl.grads)[1])
    ee = float(cl.hessian3(cl.vars, cl.etas, cl.etas)[1])
    ss = float(cl.hessian3(cl.vars, s, s)[1])
    want = (gg, (ss - gg - ee) / 2, ee)
    for nm, a, b in zip(('B(g,g)', 'B(g,e)', 'B(e,e)'), got, want):
        close(f'NFP hessian3 {nm} == reference', a, b, 1e-4)
    check('the three forms are not degenerate',
          len({round(v, 12) for v in want}) == 3, f'{want}')



def test_nfp_estimate_rho():
    """rho_search runs, searches prb and pos, and restores the state."""
    cl = _nfp()
    before = {k: cp.asnumpy(v).copy() for k, v in cl.vars.items()}
    from holotomocupy import rho_search
    v = cl.vars
    hist = rho_search.estimate_rho(cl, v, cl.grads, cl.etas, cl._var_names,
                                   lambda: cl.min(v),
                                   ["iter", "err", "time"], niter_trial=2, max_extend=1)
    check('prb and pos searched', len(hist['prb']) >= 3 and len(hist['pos']) >= 3, f'{hist}')
    check('rho finite and positive', all(np.isfinite(r) and r > 0 for r in cl.rho), f'{cl.rho}')
    check('vars restored', all(np.array_equal(cp.asnumpy(cl.vars[k]), before[k]) for k in before))
    check('start_iter and niter restored', cl.start_iter == 0 and cl.niter == 1)


if __name__ == '__main__':
    sys.exit(run(globals()))
