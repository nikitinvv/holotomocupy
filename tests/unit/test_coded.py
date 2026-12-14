#!/usr/bin/env python
"""Coded aperture (coded.py): the code window and the two extra cascade levels.

    python tests/unit/test_coded.py

CodeWindow is checked against the whole-plane FFT shift it replaces, and its
gather/scatter against each other.  The solvers RecCoded and RecNFPCoded are
checked through their production sweeps (value_local, gradient_local,
hessian3_local) with nchunk below the frame count, so the per-chunk window
offsets are exercised too:

  * <grad, y>  == (value(x+hy) - value(x-hy)) / 2h               to 1%
  * B(y, y)    == (value(x+hy) + value(x-hy) - 2 value) / h^2      to 1%
  * B(g, e)    == (B(g+e, g+e) - B(g-e, g-e)) / 4   (crossed shift coefficients)

per variable, so a broken level is named, and for all of them at once.
"""
import os
import sys

import numpy as np
import cupy as cp
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import check, close, run                             # noqa: E402

from mpi4py import MPI                                            # noqa: E402
from holotomocupy.coded import CodeToDetector, CodeWindow, RecCoded, RecNFPCoded  # noqa: E402
from holotomocupy.shift_fft import ShiftFFT                       # noqa: E402

FLOOR = 5e-7          # float32 rounding of the objective, relative (as test_cascade)
RTOL = 1e-2
HS = np.array([1.6e-1, 8e-2, 4e-2, 2e-2, 1e-2])
N, NTHETA, NCODE = 32, 6, 64
rng = np.random.default_rng(3)


def _cx(shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype('complex64')


def _code(shape):
    """|code| kept off zero, like the probe in test_cascade (AMP_FLOOR)."""
    a = 0.8 + 0.2 * rng.random(shape)
    return cp.asarray((a * np.exp(0.5j * rng.standard_normal(shape))).astype('complex64'))


def _smooth(shape, sigma):
    """Band-limited complex field: white noise under a Gaussian spectrum."""
    f = np.fft.fftfreq(shape[-1])
    g = np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) / (2 * sigma ** 2))
    return cp.asarray(np.fft.ifft2(np.fft.fft2(_cx(shape)) * g).astype('complex64'))


# ---- CodeWindow ------------------------------------------------------------

def _window(cpos, pad_frac=0.25):
    w = CodeWindow(N, NCODE, pad_frac, fused=False)
    w.freeze(cpos)
    w.select()
    return w


def test_gather_scatter_adjoint():
    cpos = cp.asarray((8 * (rng.random((NTHETA, 2)) - 0.5)).astype('float32'))
    w = _window(cpos)
    a, b = _cx((NCODE, NCODE)), _cx((NTHETA, w.nwin, w.nwin))
    a, b = cp.asarray(a), cp.asarray(b)
    ga = w.gather(a)
    lhs = complex(cp.vdot(ga, b))
    rhs = complex(cp.vdot(a, w.scatter(b)))
    # relative to the Cauchy-Schwarz bound: a single part can nearly cancel
    err = abs(lhs - rhs) / float(cp.linalg.norm(ga) * cp.linalg.norm(b))
    check('<gather a, b> == <a, scatter b>', err < 1e-6, f'{err:.2e} of |Ga||b|')


def _whole_plane(code, cpos):
    s = ShiftFFT(N, NCODE, N, NCODE, fused=False)
    c = cp.broadcast_to(code[None], (len(cpos),) + code.shape)
    return s.curlySc(cp.ascontiguousarray(c), cpos, s.unit_mag(len(cpos)))


def _windowed(code, cpos):
    w = _window(cpos)
    return w.shift.curlySc(w.gather(code), w.resid(cpos), w.shift.unit_mag(len(cpos)))


def test_window_equals_whole_plane_at_integer_shifts():
    """An integer shift is all gather: exact, any code."""
    code = cp.asarray(_cx((NCODE, NCODE)))
    cpos = cp.asarray(rng.integers(-8, 9, (NTHETA, 2)).astype('float32'))
    a, b = _windowed(code, cpos), _whole_plane(code, cpos)
    err = float(cp.abs(a - b).max() / cp.abs(b).max())
    check('windowed == whole-plane shift, integer cpos', err < 1e-5, f'max rel {err:.2e}')


def test_window_approximates_whole_plane_at_subpixel_shifts():
    """A residual shift is interpolated from the window alone: close on a
    band-limited code, not exact (the truncated sinc tail)."""
    code = _smooth((NCODE, NCODE), 0.15)
    cpos = cp.asarray((16 * (rng.random((NTHETA, 2)) - 0.5)).astype('float32'))
    a, b = _windowed(code, cpos), _whole_plane(code, cpos)
    err = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
    check('windowed ~ whole-plane shift, subpixel cpos', err < 1e-2, f'rel rms {err:.2e}')


def test_window_rejects_odd_margin():
    try:
        CodeWindow(N, NCODE + 1, fused=False)
        ok = False
    except ValueError:
        ok = True
    check('ncode - n odd is refused', ok)


# ---- the solvers ------------------------------------------------------------

def _common(model):
    return dict(check_approx=False, energy=17.1,
                detector_pixelsize=1.4760147601476e-6 * 16,
                focustodetectordistance=1.217, nz=N, n=N, ntheta=NTHETA,
                niter=1, nchunk=2, checkpoint_step=-1, error_step=-1,
                start_iter=0, model=model, psf_sigma=0.0, comm=MPI.COMM_WORLD,
                z1_code=-1.5e-3, ncode=NCODE, code_pad_frac=0.25)


def _holo(model, shift_type='fft'):
    """RecCoded at a random state.  Returns (cl, v, d): v the variables the
    sweeps differentiate (proj, not obj), d the data.  shift_type is the
    sample's; the code shift is always windowed FFT."""
    nobj = 3 * N // 2
    theta = np.linspace(0, np.pi, NTHETA, endpoint=False).astype('float32')
    cl = RecCoded(SimpleNamespace(**_common(model), z1=np.array([5.110e-3]),
                                  theta=theta, ndist=1, nzobj=nobj, nobj=nobj,
                                  shift_type=shift_type,
                                  mask=0.9, lam_prbfit=0, lam_laplacian=0,
                                  rho=[1, 1, 1, 1, 1]))
    nt = cl.local_ntheta
    v = {'proj': cp.asarray(_cx((nt, nobj, nobj)) * 0.1),
         'prb':  cp.asarray(0.3 * _cx((1, N, N)) + 1.0),
         'pos':  cp.asarray((2 * (rng.random((1, nt, 2)) - 0.5)).astype('float32')),
         'code': _code((1, NCODE, NCODE)),
         'cpos': cp.asarray((10 * (rng.random((1, nt, 2)) - 0.5)).astype('float32'))}
    cl.data[:] = np.abs(rng.standard_normal(cl.data.shape)).astype('float32') + 0.5
    return cl, v


def _nfp(model, **kw):
    """RecNFPCoded at a random state, the sample fixed in place."""
    nobj = N + 32
    cl = RecNFPCoded(SimpleNamespace(**_common(model), z1=5.110e-3,
                                     nzobj=nobj, nobj=nobj, lam_laplacian=0,
                                     rho=[1, 1, 1, 1, 1], **kw))
    nt = cl.local_ntheta
    v = {'proj': cp.asarray(_cx((nobj, nobj)) * 0.1),
         'prb':  cp.asarray(0.3 * _cx((1, N, N)) + 1.0),
         'pos':  cp.zeros((1, nt, 2), dtype='float32'),
         'code': _code((1, NCODE, NCODE)),
         'cpos': cp.asarray((10 * (rng.random((1, nt, 2)) - 0.5)).astype('float32'))}
    cl.data[:] = np.abs(rng.standard_normal(cl.data.shape)).astype('float32') + 0.5
    return cl, v


SOLVERS = (('holo', _holo), ('holo cubic', lambda m: _holo(m, 'cubic')), ('nfp', _nfp))
SCALE = {'proj': 0.1, 'prb': 0.1, 'pos': 1.0, 'code': 0.1, 'cpos': 1.0}


def _direction(v, only=None):
    y = {}
    for k, a in v.items():
        if only is not None and k != only:
            y[k] = cp.zeros_like(a)
        elif a.dtype.kind == 'c':
            y[k] = cp.asarray(_cx(a.shape)) * SCALE[k]
        else:
            y[k] = cp.asarray((rng.random(a.shape) - 0.5).astype('float32')) * SCALE[k]
    return y


def _step(v, h, y):
    return {k: (a + np.float32(h) * y[k]).astype(a.dtype) for k, a in v.items()}


def _dot(g, y):
    return sum(float(cp.sum((cp.conj(g[k]) * y[k]).real)) for k in y)


def _grad(cl, v):
    g = {k: cp.zeros_like(a) for k, a in v.items()}
    cl.gradient_local(v, g)
    return g


def test_gradient_and_hessian_against_differences():
    for (kind, make), model in [(s, m) for s in SOLVERS for m in ('intensity', 'amplitude')]:
        cl, v = make(model)
        cl.freeze_code(v['cpos'])
        f0 = float(cl.value_local(v))
        floor = FLOOR * max(abs(f0), 1.0)
        g = _grad(cl, v)
        for only in (*v, None):
            if kind == 'nfp' and only == 'pos':
                continue                  # covered by test_cascade's NFP
            y = _direction(v, only)
            gy, H = _dot(g, y), cl.hessian3_local(v, y, y)[0]
            r1, r2 = [], []
            for h in HS:
                fp = float(cl.value_local(_step(v, h, y)))
                fm = float(cl.value_local(_step(v, -h, y)))
                r1.append(abs((fp - fm) / (2 * h) - gy) / (RTOL * abs(gy) + floor / h))
                r2.append(abs((fp + fm - 2 * f0) / h ** 2 - H)
                          / (RTOL * abs(H) + 4 * floor / h ** 2))
            tag = f'{only or "all variables"}   [{kind}, {model}]'
            check(f'<grad, y> vs central difference, {tag}', min(r1) < 1,
                  f'best err/tol {min(r1):.2f}  (<grad,y> {gy:.4g})')
            check(f'B(y,y) vs central difference, {tag}', min(r2) < 1,
                  f'best err/tol {min(r2):.2f}  (B {H:.4g})')


def test_hessian_polarization():
    """B(g, e) from the sweep against B on the diagonal: a swapped pair of
    shift coefficients is invisible on the diagonal and shows only here."""
    for kind, make in SOLVERS:
        cl, v = make('intensity')
        cl.freeze_code(v['cpos'])
        for only in ('code', 'cpos', None):
            g, e = _direction(v, only), _direction(v, only)
            _, ge, _ = cl.hessian3_local(v, g, e)
            sp = cl.hessian3_local(v, _step(g, 1, e), _step(g, 1, e))[0]
            sm = cl.hessian3_local(v, _step(g, -1, e), _step(g, -1, e))[0]
            close(f'B(g,e) == polarization, {only or "all variables"}   [{kind}]',
                  ge, (sp - sm) / 4, 1e-3)


def test_code_moves_the_objective():
    """Both new variables must reach the data, or everything above is empty."""
    for kind, make in SOLVERS:
        cl, v = make('intensity')
        cl.freeze_code(v['cpos'])
        f0 = float(cl.value_local(v))
        for k in ('code', 'cpos'):
            f1 = float(cl.value_local(_step(v, 0.1, _direction(v, k))))
            check(f'{k} changes the objective   [{kind}]', abs(f1 - f0) > 1e-6 * abs(f0),
                  f'{f0:.6g} -> {f1:.6g}')


def test_nfp_reconstruction_descends():
    """RecNFPCoded.BH from a perturbed code, positions and sample fixed: the
    objective falls and cpos stays inside the frozen windows."""
    cl, v = _nfp('intensity')
    for k in v:
        cl.vars[k][:] = v[k]
    cl.gen_data(cl.vars, cl.data)
    cl.vars['code'] *= cp.exp(0.2j * cp.asarray(rng.standard_normal((NCODE, NCODE)), dtype='float32'))
    cl.vars['cpos'] += cp.asarray((0.3 * (rng.random(cl.vars['cpos'].shape) - 0.5)).astype('float32'))
    cl.rho_sq['pos'] = 0.0
    cl.niter = 8
    f0 = cl.min(cl.vars)
    cl.BH()
    f1 = cl.min(cl.vars)
    check('BH lowers the objective', f1 < 0.5 * f0, f'{f0:.4e} -> {f1:.4e}')
    check('sample positions untouched', float(cp.abs(cl.vars['pos']).max()) == 0.0)


def test_probe_fit_through_the_code():
    """The flat is the direct beam, K|D D_c prb|^2: the composed propagator is
    the adjoint pair, and the term's derivatives match central differences."""
    for model in ('intensity', 'amplitude'):
        cl, v = _nfp(model, lam_prbfit=0.1)
        t = cl.cl_prb_term
        check(f'probe fit propagates through D_c   [{model}]',
              isinstance(t.cl_prop, CodeToDetector))
        u, g = cp.asarray(_cx((1, N, N))), cp.asarray(_cx((1, N, N)))
        du = t.cl_prop.D(u, 0)
        err = abs(complex(cp.vdot(du, g)) - complex(cp.vdot(u, t.cl_prop.DT(g, 0)))) \
            / float(cp.linalg.norm(du) * cp.linalg.norm(g))
        check(f'<D D_c u, g> == <u, D_c^T D^T g>   [{model}]', err < 1e-6, f'{err:.2e}')

        prb = v['prb']
        t.gen_ref((prb * cp.asarray(1 + 0.1 * _cx(prb.shape))).astype('complex64'), t.ref)
        f0 = float(t.energy_local(prb))
        floor = FLOOR * max(abs(f0), 1.0)
        y = cp.asarray(_cx(prb.shape)) * 0.1
        gr = cp.zeros_like(prb)
        t.gradient(gr, prb, 1.0)
        gy, H = _dot({'p': gr}, {'p': y}), float(t.hessian3(prb, y, y)[0])
        r1, r2 = [], []
        for h in HS:
            fp = float(t.energy_local((prb + np.float32(h) * y).astype('complex64')))
            fm = float(t.energy_local((prb - np.float32(h) * y).astype('complex64')))
            r1.append(abs((fp - fm) / (2 * h) - gy) / (RTOL * abs(gy) + floor / h))
            r2.append(abs((fp + fm - 2 * f0) / h ** 2 - H) / (RTOL * abs(H) + 4 * floor / h ** 2))
        check(f'probe-fit <grad, y> vs central difference   [{model}]', min(r1) < 1,
              f'best err/tol {min(r1):.2f}')
        check(f'probe-fit B(y,y) vs central difference   [{model}]', min(r2) < 1,
              f'best err/tol {min(r2):.2f}')


def test_drift_refreezes_and_restarts():
    """cpos past the pad: windows re-pinned at round(cpos), etas zeroed; inside
    it nothing is touched."""
    cl, v = _nfp('intensity')
    for k in v:
        cl.vars[k][:] = v[k]
    cl.freeze_code(cl.vars['cpos'])
    off0 = cl.cl_code.off.copy()
    for e in cl.etas.values():
        e[:] = 1
    cl.compute_gradient(cl.vars, cl.grads)
    check('no drift: windows and etas kept',
          bool((cl.cl_code.off == off0).all()) and all(float(abs(e).min()) == 1 for e in cl.etas.values()))
    _, lim = cl.cl_code.drift(cl.vars['cpos'][0])
    cl.vars['cpos'][0, 0] += lim + 1.0
    cl.compute_gradient(cl.vars, cl.grads)
    off = cp.rint(cl.vars['cpos'][0]).astype('int32')
    check('drift: windows re-pinned at round(cpos)', bool((cl.cl_code.off == off).all()))
    check('drift: CG restarted (etas = 0)', all(float(abs(e).max()) == 0 for e in cl.etas.values()))


if __name__ == '__main__':
    sys.exit(run(globals()))
