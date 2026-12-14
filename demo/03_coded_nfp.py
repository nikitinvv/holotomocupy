#!/usr/bin/env python
"""Demo 3 — near-field ptychography with a moving coded aperture, on synthetic data.

    ./run.sh 03_coded_nfp.py
    ./run_mpi.sh 4 03_coded_nfp.py

A random binary code upstream of the focus is moved between frames; the
sample stays put.  The detector sees the sample
through the code's near-field speckle.  The solver starts from the code DESIGN
with the wrong phase strength, a flat probe, a zero projection and code
positions off by up to 0.5 px, and recovers all of them.
"""
import argparse
import os
import sys

import numpy as np
import cupy as cp
from mpi4py import MPI
from types import SimpleNamespace

from holotomocupy.coded import RecNFPCoded, window_pad
from holotomocupy.logger_config import logger, set_log_level

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phantoms import coded_aperture, id16a_probe, star_projection   # noqa: E402

# A 2048^2 cone-beam geometry binned to --n; the code sits upstream of the
# focus (z1_code < 0).  Lengths in px are at 2048 and divided by the binning.
ENERGY, FOCUS_DET, Z1, Z1_CODE = 33.35, 1.28, 2.95e-3, -17.75e-3
N_FULL, PIXEL_FULL, CELL_FULL, POS_FULL = 2048, 3.03751e-6, 64, 32
PHASE, ABSORPTION, PAD_FRAC = 1.7, 0.1, 0.125


def parse():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=512, help='detector size')
    p.add_argument('--nframes', type=int, default=16, help='code positions')
    p.add_argument('--niter', type=int, default=1025, help='BH iterations')
    p.add_argument('--nchunk', type=int, default=8, help='frames per GPU pass')
    p.add_argument('--rho', default='1,2,0,2,0.1',
                   help='step scales proj,prb,pos,code,cpos (pos 0: the sample is fixed)')
    p.add_argument('--estimate_rho', action='store_true',
                   help='coordinate-search rho[prb, code, cpos] first (rho_search)')
    p.add_argument('--rho_estimate_niter', type=int, default=16, help='iterations per rho trial')
    p.add_argument('--model', choices=('intensity', 'amplitude'), default='intensity')
    p.add_argument('--out', default='./demo_out/coded_nfp', help='output directory')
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
    """Mean |error| in px after removing the common offset (a common code
    shift is a translation of the code itself)."""
    e = np.concatenate(comm.allgather(np.asarray(got - want)))
    return float(np.abs(e - e.mean(axis=0)).mean())


def main():
    a = parse()
    comm = MPI.COMM_WORLD
    set_log_level('INFO')
    rng = np.random.default_rng(10)
    b = N_FULL // a.n                     # binning
    cell = CELL_FULL // b

    cpos_gt = (1.4 * a.n * (rng.random((a.nframes, 2)) - 0.5)).astype('float32')   # +-0.7 n
    cpos_err = (rng.random((a.nframes, 2)) - 0.5).astype('float32')
    ncode = ncode_for(a.n, np.abs(cpos_gt).max() + 2)
    nobj = a.n + a.n // 8
    cl = RecNFPCoded(SimpleNamespace(
        energy=ENERGY, detector_pixelsize=PIXEL_FULL * b, focustodetectordistance=FOCUS_DET,
        z1=Z1, z1_code=Z1_CODE, ncode=ncode, code_pad_frac=PAD_FRAC,
        ntheta=a.nframes, nz=a.n, n=a.n, nzobj=nobj, nobj=nobj,
        rho=[float(r) for r in a.rho.split(',')], niter=a.niter, nchunk=a.nchunk,
        lam_prbfit=1 / a.nframes,             # the flat weighs like one frame
        estimate_rho=a.estimate_rho, rho_estimate_niter=a.rho_estimate_niter,
        model=a.model, start_iter=0, psf_sigma=0.0, checkpoint_step=max(a.niter // 4, 1),
        error_step=max(a.niter // 8, 1), path_out=a.out, comm=comm))
    sl = slice(cl.st_theta, cl.end_theta)
    code_gt = coded_aperture(ncode, cell, PHASE, ABSORPTION)
    proj_gt = star_projection(nobj, gaps=3)

    # forward: the truth
    cl.vars['proj'][:] = cp.asarray(proj_gt)
    cl.vars['prb'][:] = cp.asarray(id16a_probe(a.n)[0])
    cl.vars['code'][:] = cp.asarray(code_gt)
    cl.vars['cpos'][:] = cp.asarray(cpos_gt[sl])
    cl.vars['pos'][:] = 0
    cl.gen_data(cl.vars, cl.data)
    cl.cl_prb_term.gen_ref(cl.vars['prb'], cl.ref)   # the flat: direct beam, no code, no sample

    # inverse: zero sample, flat probe, the code design at 0.7x phase, perturbed cpos
    cl.vars['proj'][:] = 0
    cl.vars['prb'][:] = 1
    cl.vars['code'][:] = cp.asarray(coded_aperture(ncode, cell, 0.7 * PHASE, ABSORPTION))
    cl.vars['cpos'][:] = cp.asarray((cpos_gt + cpos_err)[sl])
    cl.BH()

    pe = pos_error(comm, cl.vars['cpos'][0].get(), cpos_gt[sl])
    ce = code_error(cl, cl.vars['code'][0], code_gt)
    proj = cp.asnumpy(cl.vars['proj'].real)
    corr = np.corrcoef(proj.ravel(), proj_gt.real.ravel())[0, 1]
    if cl.rank == 0:
        logger.info(f'code positions {np.abs(cpos_err).mean():.3f} -> {pe:.3f} px, '
                    f'code error {ce:.3f}, proj corr {corr:.3f}')
        logger.info(f'wrote {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
