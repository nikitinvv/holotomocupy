#!/usr/bin/env python
"""Demo 5 — holo-laminography with a coded aperture moved at every angle, on synthetic data.

    ./run.sh 05_coded_hololamino.py
    ./run_mpi.sh 4 05_coded_hololamino.py

Demo 4 with the rotation axis tilted by --lamino_angle from perpendicular to
the beam, a full 360 degree scan, and a flat chip-like sample.  The Radon transform is
replaced by the laminography operator (docs/source/lamino.md); the code,
probe and positions are recovered as in demo 4.
"""
import argparse
import os
import sys

import numpy as np
import cupy as cp
from mpi4py import MPI
from types import SimpleNamespace

from holotomocupy.coded import RecCoded, window_pad
from holotomocupy.writer import Writer
from holotomocupy.logger_config import logger, set_log_level

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phantoms import chip_phantom, coded_aperture, id16a_probe   # noqa: E402

# A 2048^2 cone-beam geometry binned to --n; the code sits upstream of the
# focus (z1_code < 0).  Lengths in px are at 2048 and divided by the binning.
ENERGY, FOCUS_DET, Z1, Z1_CODE = 33.35, 1.28, 2.95e-3, -17.75e-3
N_FULL, PIXEL_FULL, CELL_FULL, POS_FULL = 2048, 3.03751e-6, 64, 32
PHASE, ABSORPTION, PAD_FRAC = 1.7, 0.1, 0.125


def parse():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=256, help='detector size')
    p.add_argument('--ntheta', type=int, default=360, help='angles over 360 degrees')
    p.add_argument('--lamino_angle', type=float, default=30,
                   help='rotation axis tilt from perpendicular to the beam, degrees')
    p.add_argument('--niter', type=int, default=513, help='BH iterations')
    p.add_argument('--nchunk', type=int, default=8, help='angles per GPU pass')
    p.add_argument('--rho', default='1,0.0625,0.05,0.0625,0.025', help='step scales obj,prb,pos,code,cpos')
    p.add_argument('--pos_start_iter', type=int, default=None,
                   help='positions frozen until this iteration (default niter/4)')
    p.add_argument('--model', choices=('intensity', 'amplitude'), default='intensity')
    p.add_argument('--out', default='./demo_out/coded_hololamino', help='output directory')
    return p.parse_args()


def ncode_for(n, reach):
    """Code plane holding every window: n + 2 pad + 2 reach, (ncode - n) even."""
    return n + 2 * (window_pad(n, PAD_FRAC) + int(np.ceil(reach)))


def code_error(cl, code, code_gt):
    """Relative error over the part of the plane the windows read, after the
    best complex scale (prb * a and code / a give the same data)."""
    w = cl.cl_code
    w.select()
    seen = w.scatter(cp.ones((len(w.off), w.nwin, w.nwin), dtype='complex64')).real > 0.5
    seen = cl.cl_mpi.comm.allreduce(cp.asnumpy(seen).astype('int32')) > 0
    a, b = cp.asnumpy(code)[seen], code_gt[seen]
    s = np.vdot(a, b) / np.vdot(a, a)
    return float(np.linalg.norm(s * a - b) / np.linalg.norm(b))


def pos_error(comm, got, want):
    """Mean |error| in px after removing the common offset (a common shift is
    a translation of the object or of the code)."""
    e = np.concatenate(comm.allgather(np.asarray(got - want)))
    return float(np.abs(e - e.mean(axis=0)).mean())


def main():
    a = parse()
    comm = MPI.COMM_WORLD
    set_log_level('INFO')
    rng = np.random.default_rng(10)

    b = N_FULL // a.n                     # binning
    cell = CELL_FULL // b
    nobj = 3 * a.n // 2
    pos_gt = (2 * POS_FULL / b * (rng.random((a.ntheta, 2)) - 0.5)).astype('float32')
    pos_err = (rng.random((a.ntheta, 2)) - 0.5).astype('float32')
    cpos_gt = (1.4 * a.n * (rng.random((a.ntheta, 2)) - 0.5)).astype('float32')   # +-0.7 n
    cpos_err = (rng.random((a.ntheta, 2)) - 0.5).astype('float32')
    ncode = ncode_for(a.n, np.abs(cpos_gt).max() + 2)
    theta = np.linspace(0, 2 * np.pi, a.ntheta, endpoint=False).astype('float32')
    cl = RecCoded(SimpleNamespace(
        energy=ENERGY, detector_pixelsize=PIXEL_FULL * b, focustodetectordistance=FOCUS_DET,
        z1=np.array([Z1]), z1_code=Z1_CODE, ncode=ncode, code_pad_frac=PAD_FRAC,
        theta=theta, ndist=1, ntheta=a.ntheta, nz=a.n, n=a.n, nzobj=nobj, nobj=nobj,
        mask=0.9, lam_prbfit=0, lam_laplacian=0,
        rho=[float(r) for r in a.rho.split(',')], niter=a.niter, nchunk=a.nchunk,
        model=a.model, start_iter=0, psf_sigma=0.0, checkpoint_step=max(a.niter // 4, 1),
        error_step=max(a.niter // 8, 1),
        pos_start_iter=a.niter // 4 if a.pos_start_iter is None else a.pos_start_iter,
        path_out=a.out, comm=comm, lamino_angle=a.lamino_angle))
    sl = slice(cl.st_theta, cl.end_theta)
    writer = Writer(path_out=a.out, comm=comm, st_obj=cl.st_obj, end_obj=cl.end_obj,
                    nzobj=nobj, nobj=nobj, st_theta=cl.st_theta,
                    end_theta=cl.end_theta, ntheta=a.ntheta, ndist=1, nz=a.n, n=a.n)
    obj_gt = chip_phantom(nobj)
    slab = slice(nobj // 2 - nobj // 8, nobj // 2 + nobj // 8)      # where the sample is
    code_gt = coded_aperture(ncode, cell, PHASE, ABSORPTION)

    # forward: the truth
    cl.vars['obj'][:] = obj_gt[cl.st_obj:cl.end_obj]
    cl.vars['prb'][:] = id16a_probe(a.n)
    cl.vars['pos'][:] = pos_gt[sl][None]
    cl.vars['code'][:] = cp.asarray(code_gt)
    cl.vars['cpos'][:] = cp.asarray(cpos_gt[sl])
    cl.gen_data(cl.vars, cl.data)

    # inverse: zero object, flat probe, the code design at 0.7x phase, perturbed positions
    cl.vars['obj'][:] = 0
    cl.vars['prb'][:] = 1
    cl.vars['pos'][:] = (pos_gt + pos_err)[sl][None]
    cl.vars['code'][:] = cp.asarray(coded_aperture(ncode, cell, 0.7 * PHASE, ABSORPTION))
    cl.vars['cpos'][:] = cp.asarray((cpos_gt + cpos_err)[sl])
    cl.BH(writer=writer)

    pe = pos_error(comm, np.asarray(cl.vars['pos'][0]), pos_gt[sl])
    ce = pos_error(comm, cl.vars['cpos'][0].get(), cpos_gt[sl])
    co = code_error(cl, cl.vars['code'][0], code_gt)
    # correlation over the sample slab (the rest is empty in the truth)
    z0, z1 = max(slab.start, cl.st_obj), min(slab.stop, cl.end_obj)
    got = np.asarray(cl.vars['obj'].real)[z0 - cl.st_obj:max(z1, z0) - cl.st_obj]
    want = obj_gt[z0:max(z1, z0)].real
    # inside the solver's circular mask, as the notebook measures it
    yy, xx = np.mgrid[0:nobj, 0:nobj] - (nobj - 1) / 2
    m = np.broadcast_to((yy**2 + xx**2) < (0.9 * nobj / 2)**2, got.shape)
    got, want = got[m], want[m]
    # global sums, so ranks whose slab misses the sample add nothing
    sx, sy, sxx, syy, sxy, cnt = comm.allreduce(np.array(
        [got.sum(), want.sum(), (got * got).sum(), (want * want).sum(),
         (got * want).sum(), got.size], dtype='float64'))
    corr = (sxy - sx * sy / cnt) / np.sqrt((sxx - sx**2 / cnt) * (syy - sy**2 / cnt))
    if cl.rank == 0:
        logger.info(f'sample positions {np.abs(pos_err).mean():.3f} -> {pe:.3f} px, '
                    f'code positions {np.abs(cpos_err).mean():.3f} -> {ce:.3f} px, '
                    f'code error {co:.3f}, object corr {corr:.3f} over the sample slab')
        logger.info(f'wrote {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
