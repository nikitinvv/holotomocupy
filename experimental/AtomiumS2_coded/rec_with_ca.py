"""Coded-aperture holotomography — coarse-to-fine MPI reconstruction.

The coded fork's rec_with_ca.py on holotomocupy.coded.RecCoded.  Changes from
the fork: BH only (no CG/LBFGS), pos_code -> cpos, intensity data with
model=amplitude (the fork fitted sqrt(pdata)), obj_init centred in the object
grid, checkpoints through holotomocupy's Writer, --init_pos dropped.
"""

import argparse
import os
import sys
import numpy as np
import cupy as cp
import h5py
from types import SimpleNamespace
from mpi4py import MPI

from holotomocupy.coded import RecCoded
from holotomocupy.writer import Writer
from holotomocupy.logger_config import logger, set_log_level

set_log_level('INFO')


def _upsample2(arr, axes):
    """Upsample by 2× via nearest-neighbour repetition along given axes."""
    for ax in axes:
        arr = np.repeat(arr, 2, axis=ax)
    return arr


comm = MPI.COMM_WORLD
rank = comm.Get_rank()

if rank == 0:
    logger.info('cmd: ' + ' '.join(sys.argv))

# ── Arguments ─────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument('--bins',     default='3,2,1')
p.add_argument('--niters',   default='512,256,128')
p.add_argument('--nchunk',   default='32,16,8')
p.add_argument('--angsub',     default=None)
p.add_argument('--ang_offset', default=0, type=int)
p.add_argument('--code_pad_frac', default=0.125, type=float,
               help='Code-plane shifts transform only an [nz+2P, n+2P] window '
                    'per projection instead of the whole ncode^2 plane, with '
                    'P = code_pad_frac*n rounded up to a cuFFT-friendly size '
                    '(5-6.6x cheaper at level 3, which dominates the run). '
                    'This is an approximation: truncating the periodic-sinc '
                    'tail costs ~1.5e-4 rms at bin 0, ~1.1e-3 at bin 2. Must '
                    'be > 0. Raising it buys accuracy at ~1/sqrt(P).')
p.add_argument('--rho',       default='1,0.03,0.01,0.03,0.01',
               help='Per-variable gradient step-size scales [obj,prb,pos,code,cpos].')
p.add_argument('--update_rho', action='store_true',
               help='Coordinate-search rho[prb,pos,code,cpos] once at the '
                    'coarsest level before reconstructing, instead of trusting '
                    '--rho. The winners are carried to the finer levels and '
                    'logged, but not stored in any checkpoint.')
p.add_argument('--rho_update_niter', default=16, type=int,
               help='Iterations per trial run inside --update_rho.')
p.add_argument('--rho_trial_err_step', default=-1, type=int,
               help='Log the error every N iterations inside each --update_rho '
                    'trial. -1 (default) keeps the trials silent.')
p.add_argument('--lam_laplacian', default=None,
               help='Per-level weights of the 3-D biharmonic smoothness term '
                    '(lam/N)*||laplacian(obj)||^2, one comma-separated entry per '
                    '--bins level, coarsest first (e.g. 1e-4,5e-5,0). Default: all '
                    'zero (term off). Useful range on this data is 1e-5 to 1e-4, '
                    'roughly halving per level; the finest level is normally given '
                    '0 so the last refinement is not smoothed.')
p.add_argument('--correction_extra', default=None,
               help='Path to a correct3d_extra.txt from poly_shifts/find_shifts.py, '
                    'ADDED to /exchange/shifts_cor. Three columns (theta_deg, '
                    'vertical, horizontal) in unbinned object px, one row per scan '
                    'angle; the angle column is checked against /exchange/theta and '
                    'the run aborts if they disagree. Overrides '
                    'config.CORRECTION_EXTRA_FILE; pass "none" to force the config '
                    'default off.')
p.add_argument('--path_out', required=True)
p.add_argument('--resume', default=None,
               help='Path to a bin{BIN}/checkpoints/checkpoint_NNNN.h5 to continue '
                    'from (code_NNNN.h5 beside it); iter from H5 attrs. Coarser '
                    'levels are skipped, vars at the matching level are loaded.')
cli = p.parse_args()

bins       = [int(b) for b in cli.bins.split(',')]
niters     = [int(n) for n in cli.niters.split(',')]
nchunks    = [int(c) for c in cli.nchunk.split(',')]
angsub     = [int(s) for s in cli.angsub.split(',')] if cli.angsub else [2**b for b in bins]
ang_offset = cli.ang_offset
rho        = [float(r) for r in cli.rho.split(',')]
lam_laps   = ([float(l) for l in cli.lam_laplacian.split(',')] if cli.lam_laplacian
              else [0.0] * len(bins))
path_out = cli.path_out

assert len(bins) == len(niters) == len(angsub) == len(nchunks) == len(lam_laps)
assert bins == sorted(bins, reverse=True), 'bins must be decreasing'
assert len(rho) == 5, '--rho must have 5 entries: obj,prb,pos,code,cpos'

# ── Data paths ────────────────────────────────────────────────────────────────
import config
PATH_H5   = f'{config.WITH_CA}/codedHT.h5'
PATH_CA   = f'{config.WITH_CA}/data_nfp.h5'
PATH_CODE = f'{config.WITH_CA}/code.npy'
PATH_INIT = f'{config.WITHOUT_CA}/obj_init.npy'  ##temp

ROT_OFFSET = np.array([0.0, -24.0], dtype='float32')  # [row, col] px

# ── Load metadata (rank 0 reads, broadcast to all) ────────────────────────────
if rank == 0:
    with h5py.File(PATH_H5, 'r') as f:
        energy      = float(f['/exchange/energy'][0])
        det_px      = float(f['/exchange/detector_pixelsize'][0])
        fdd         = float(f['/exchange/focusdetectordistance'][0])
        z1          = float(f['/exchange/z1'][0])
        theta       = np.deg2rad(f['/exchange/theta'][:]).astype('float32')
        shifts_cor  = f['/exchange/shifts_cor'][:].astype('float32')
        shifts_code = f['/exchange/shifts_code'][:].astype('float32')
        ntheta, nz, n = f['/exchange/pdata'].shape

        # Extra drift from the autofocus (poly_shifts/find_shifts.py), summed
        # into shifts_cor here so every level below inherits it -- pos_obj
        # already divides by 2**BIN, and the file is in unbinned px.
        # --correction_extra wins over config; "none" turns the config default off.
        _p = cli.correction_extra or getattr(config, 'CORRECTION_EXTRA_FILE', None)
        if _p and _p.lower() == 'none':
            _p = None
        if _p:
            _tab = np.loadtxt(_p)                    # theta_deg, vert, horiz
            _th  = f['/exchange/theta'][:]           # degrees, as on disk
            if _tab.shape != (len(_th), 3):
                raise SystemExit(f'{_p}: shape {_tab.shape}, expected '
                                 f'({len(_th)}, 3) -- one row per scan angle, '
                                 f'columns theta_deg, vertical, horizontal')
            # Per angle, not just the row count: a file from another scan, or
            # from a different --ntheta, or with reordered angles, would pass a
            # shape check and then quietly bias every projection.
            if not np.allclose(_tab[:, 0], _th, atol=1e-4):
                _b = int(np.argmax(np.abs(_tab[:, 0] - _th)))
                raise SystemExit(f'{_p}: angles disagree with {PATH_H5} at row '
                                 f'{_b}: {_tab[_b, 0]:.6f} vs {_th[_b]:.6f} deg '
                                 f'-- this file was not made for this scan')
            _extra = _tab[:, 1:].astype('float32')
            shifts_cor = shifts_cor + _extra         # both unbinned px, [row, col]
            logger.info(f'extra drift from {_p}: ptp y {np.ptp(_extra[:, 0]):.3f} '
                        f'x {np.ptp(_extra[:, 1]):.3f} px (unbinned)')
    with h5py.File(PATH_CA, 'r') as f:
        z1_code = -17.75e-3  ####float(f['/exchange/z1'][0])   change z1_code for the sharp code
    n_code_full = np.load(PATH_CODE, mmap_mode='r').shape[0]
else:
    energy = det_px = fdd = z1 = z1_code = None
    theta = shifts_cor = shifts_code = None
    ntheta = nz = n = None
    n_code_full = None

energy, det_px, fdd, z1, z1_code = comm.bcast((energy, det_px, fdd, z1, z1_code), root=0)
ntheta, nz, n   = comm.bcast((ntheta, nz, n), root=0)
n_code_full      = comm.bcast(n_code_full, root=0)
theta            = comm.bcast(theta,       root=0)
shifts_cor       = comm.bcast(shifts_cor,  root=0)
shifts_code      = comm.bcast(shifts_code, root=0)

# ── Resume: parse BIN + iter from the --resume path (if any) ────────────────
resume_bin  = None
resume_iter = None
if cli.resume:
    parent = os.path.basename(os.path.dirname(os.path.dirname(cli.resume)))
    assert parent.startswith('bin'), f'--resume must be in bin{{BIN}}/checkpoints/, got {parent!r}'
    resume_bin = int(parent[3:])
    assert resume_bin in bins, f'--resume BIN={resume_bin} not in --bins={bins}'
    if rank == 0:
        with h5py.File(cli.resume, 'r') as _f:
            resume_iter = int(_f.attrs['iter'])
        logger.info(f'Resume: BIN={resume_bin} iter={resume_iter} from {cli.resume}')
    resume_iter = comm.bcast(resume_iter, root=0)

# ── Trim extra ranks to what the coarsest level can use ──────────────────────
# nzobj = (n//2**BIN) + (n//2**BIN)//4 here — object is padded by n//4 to
# avoid FFT-shift wrap. ntheta_eff = len(theta[::stride]).
ntheta_eff_min = len(theta[ang_offset::max(angsub)])
nzobj_min      = (n // 2**max(bins)) + (n // 2**max(bins)) // 4
n_active       = min(comm.Get_size(), ntheta_eff_min, nzobj_min)
if n_active < comm.Get_size() and rank == 0:
    logger.warning(f'Using {n_active}/{comm.Get_size()} ranks '
                   f'(coarsest level limits: ntheta_eff={ntheta_eff_min}, nzobj={nzobj_min})')
work_comm = comm.Split(0 if rank < n_active else MPI.UNDEFINED, rank)
if work_comm == MPI.COMM_NULL:
    MPI.Finalize()
    raise SystemExit(0)
comm = work_comm
rank = comm.Get_rank()

# ── Coarse-to-fine loop ───────────────────────────────────────────────────────
prev_prb = prev_code = None
prev_pos_local = prev_pos_code_local = None
prev_BIN = None
rho_tuned = False       # --update_rho runs once, at the first level actually executed
prev_save_path = None  # path to prev-level obj_final.npy. obj is re-loaded
                       # per-rank from disk one z-row at a time so the per-rank
                       # chunk boundaries always line up with the current level
                       # and peak memory stays small (~one upsampled row).

for level, (BIN, niter, stride, nchunk, lam_lap) in enumerate(
        zip(bins, niters, angsub, nchunks, lam_laps)):

    if resume_bin is not None and BIN > resume_bin:
        if rank == 0:
            logger.info(f'Skipping BIN={BIN} (resuming at BIN={resume_bin})')
        continue
    resuming_here = (resume_bin is not None and BIN == resume_bin)
    # Checkpoint at iter N stores state AFTER iter N's update; next iter to run is N+1.
    level_start_iter = (resume_iter + 1) if resuming_here else 0

    out_dir = os.path.join(path_out, f'bin{BIN}')
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
    comm.Barrier()

    theta_l       = theta      [ang_offset::stride]
    shifts_cor_l  = shifts_cor [ang_offset::stride]
    shifts_code_l = shifts_code[ang_offset::stride]

    n_bin  = n  // 2**BIN
    nz_bin = nz // 2**BIN

    pos_obj  = shifts_cor_l  / 2**BIN + ROT_OFFSET / 2**BIN
    pos_code = shifts_code_l / 2**BIN

    # Reconstruct the object on an n+n//4 grid so 2-D position shifts
    # (pos_obj·) never wrap around the FFT-based shift inside cl_shift.
    nobj  = n_bin  + n_bin  // 4
    nzobj = nz_bin + nz_bin // 4
    ncode = n_code_full // 2**BIN

    if rank == 0:
        logger.info(f'Level {level+1}/{len(bins)}: BIN={BIN} stride={stride} '
                    f'nobj={nobj} nzobj={nzobj} ncode={ncode} niter={niter} '
                    f'angles={len(theta_l)}/{ntheta} lam_laplacian={lam_lap:g}')

    cl = RecCoded(SimpleNamespace(
        energy=energy,
        detector_pixelsize=det_px * 2**BIN,
        focustodetectordistance=fdd,
        z1=np.array([z1]),
        z1_code=z1_code,
        theta=theta_l,
        ntheta=len(theta_l),
        ndist=1,
        nz=nz_bin,
        n=n_bin,
        nzobj=nzobj,
        nobj=nobj,
        ncode=ncode,
        code_pad_frac=cli.code_pad_frac,
        mask=0.9,
        model='amplitude',      # the fork's misfit, on intensity data
        rho=rho,
        estimate_rho=(cli.update_rho and not rho_tuned),
        rho_estimate_niter=cli.rho_update_niter,
        rho_trial_error_step=cli.rho_trial_err_step,
        lam_laplacian=lam_lap,
        lam_prbfit=0,
        niter=niter,
        nchunk=nchunk,
        checkpoint_step=16,
        error_step=16,
        start_iter=level_start_iter,
        comm=comm,
        path_out=out_dir,
    ))
    writer = Writer(out_dir, comm, cl.st_obj, cl.end_obj, nzobj, nobj,
                    cl.st_theta, cl.end_theta, len(theta_l), 1, nz_bin, n_bin)

    # Data — stream H5 → cl.data in theta-batches, binned in place.  Intensity:
    # model='amplitude' takes the square root inside the misfit.
    with h5py.File(PATH_H5, 'r') as f:
        ds = f['/exchange/pdata']
        nz_un, n_un = ds.shape[1], ds.shape[2]              # un-binned spatial size
        batch = max(1, (1 << 28) // (nz_un * n_un * 4))     # ~256 MB / batch
        for i0 in range(0, cl.local_ntheta, batch):
            i1  = min(i0 + batch, cl.local_ntheta)
            src = slice((cl.st_theta + i0) * stride + ang_offset,
                        (cl.st_theta + i1) * stride + ang_offset, stride)
            slc = ds[src].astype('float32', copy=False)
            for _ in range(BIN):
                slc = 0.5 * (slc[:, ::2] + slc[:, 1::2])
                slc = 0.5 * (slc[:, :, ::2] + slc[:, :, 1::2])
            np.maximum(slc, 0, out=slc)
            cl.data[0, i0:i1] = slc
            del slc

    pos_scale = 2 ** (prev_BIN - BIN) if prev_BIN is not None else 1
    local_n   = cl.end_theta - cl.st_theta

    if resuming_here:
        # Load every reconstruction variable from the resume H5 — overrides the
        # PATH_INIT / carry-from-prev-level paths below. obj is streamed directly
        # into cl.vars['obj'] in z-batches; no full-size temp.
        batch_z = max(1, (1 << 28) // (nobj * nobj * 4))   # ~256 MB/batch
        with h5py.File(cli.resume, 'r', driver='mpio', comm=comm) as _f:
            for i0 in range(0, cl.local_nzobj, batch_z):
                i1 = min(i0 + batch_z, cl.local_nzobj)
                re_slice = np.asarray(_f['obj_re'][cl.st_obj + i0 : cl.st_obj + i1])
                cl.vars['obj'][i0:i1].real = re_slice
                cl.vars['obj'][i0:i1].imag = np.asarray(_f['obj_im'][cl.st_obj + i0 : cl.st_obj + i1])
                del re_slice
            pos_loc = np.asarray(_f['pos'][cl.st_theta:cl.end_theta, 0], dtype='float32')
            prb = (np.asarray(_f['prb_abs'][0]) * np.exp(1j * np.asarray(_f['prb_phase'][0]))).astype('complex64')
        with h5py.File(cli.resume.replace('checkpoint_', 'code_'), 'r') as _f:
            code = np.asarray(_f['code'], dtype='complex64')
            cpos_loc = np.asarray(_f['cpos'][cl.st_theta:cl.end_theta], dtype='float32')
        cl.vars['prb'][0] = prb
        cl.vars['code'][:] = cp.array(code)
        cl.vars['pos'][0] = pos_loc
        cl.vars['cpos'][:] = cp.array(cpos_loc)
        del prb, code, pos_loc, cpos_loc

        # Reconstruct
        cl.BH(writer)
        if cli.update_rho and not rho_tuned:
            # Reuse the searched scales at the finer levels; Rec is rebuilt
            # per level and would otherwise go back to the --rho defaults.
            rho, rho_tuned = list(cl.rho), True

        prev_prb            = np.array(cl.vars['prb'][0])
        prev_code           = cl.vars['code'].get()
        prev_pos_local      = np.array(cl.vars['pos'][0])
        prev_pos_code_local = cl.vars['cpos'].get()
        prev_BIN            = BIN

        # Save (MPI streaming) — write from cl.vars['obj'] directly.
        save_dtype = cl.vars['obj'].dtype
        comm.Barrier()
        save_path = os.path.join(out_dir, 'obj_final.npy')
        if rank == 0:
            mmap = np.lib.format.open_memmap(save_path, mode='w+', dtype=save_dtype, shape=(nobj, nobj, nobj))
            mmap[cl.st_obj : cl.end_obj] = cl.vars['obj']
            for r in range(1, comm.Get_size()):
                st, en = comm.recv(source=r, tag=0)
                buf = np.empty((en - st, nobj, nobj), dtype=save_dtype)
                comm.Recv(buf, source=r, tag=1)
                mmap[st:en] = buf
            del mmap
            logger.info(f'Level {level+1} done → {save_path}')
        else:
            comm.send((cl.st_obj, cl.end_obj), dest=0, tag=0)
            comm.Send(cl.vars['obj'], dest=0, tag=1)

        prev_save_path = save_path

        del cl
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        comm.Barrier()
        continue

    # Code — carry from previous level if available
    if prev_code is not None:
        code = _upsample2(prev_code, axes=(0, 1))
    else:
        code = np.load(PATH_CODE).astype('complex64')
        for _ in range(BIN):
            code = 0.5 * (code[::2] + code[1::2])
            code = 0.5 * (code[:, ::2] + code[:, 1::2])

    # Probe — carry from previous level if available
    if prev_prb is not None:
        prb = _upsample2(prev_prb, axes=(0, 1))
    else:
        with h5py.File(PATH_H5, 'r') as f:
            prb = f['/exchange/prb'][:].astype('complex64')
        for _ in range(BIN):
            prb = 0.5 * (prb[::2] + prb[1::2])
            prb = 0.5 * (prb[:, ::2] + prb[:, 1::2])

    cl.vars['prb'][0] = prb
    cl.vars['code'][:] = cp.array(code)

    # Positions — carry from previous level (scaled to new pixel grid) if shape matches
    if prev_pos_local is not None and prev_pos_local.shape == (local_n, 2):
        cl.vars['pos'][0] = prev_pos_local * pos_scale
    else:
        cl.vars['pos'][0] = pos_obj[cl.st_theta:cl.end_theta]

    if prev_pos_code_local is not None and prev_pos_code_local.shape == (local_n, 2):
        cl.vars['cpos'][:] = cp.array(prev_pos_code_local * pos_scale, dtype='float32')
    else:
        cl.vars['cpos'][:] = cp.array(pos_code[cl.st_theta:cl.end_theta])

    # Object initialisation — stream directly into cl.vars['obj']. No full-size
    # temp; only one (binned/upsampled) z-row is held at a time.
    if prev_save_path is not None:
        # Carry from previous level via disk (handles per-rank chunk shifts).
        n_up = 2 ** (prev_BIN - BIN)
        mmap = np.load(prev_save_path, mmap_mode='r')
        last_prev_z = None
        cached_row  = None
        for k in range(cl.local_nzobj):
            prev_z = (cl.st_obj + k) // n_up
            if prev_z != last_prev_z:
                cached_row = np.array(mmap[prev_z]).astype('complex64')
                if n_up > 1:
                    for ax in (0, 1):
                        cached_row = np.repeat(cached_row, n_up, axis=ax)
                last_prev_z = prev_z
            cl.vars['obj'][k] = cached_row
        del mmap, cached_row
    else:
        cl.vars['obj'][:] = 0
        has_init = comm.bcast(os.path.exists(PATH_INIT) if rank == 0 else None, root=0)
        if has_init:
            # Stream un-binned PATH_INIT row-by-row, spatially binning into an
            # nobj² accumulator and writing one output row directly into
            # cl.vars['obj'][k]. Peak memory ≈ one un-binned row.
            # Centred (oz, oy): obj_init is on the detector-sized grid with the
            # axis at its centre; the fork pasted it into the corner.
            mmap   = np.load(PATH_INIT, mmap_mode='r')
            factor = 2 ** BIN
            nzobj_full   = mmap.shape[0]
            nobj_bin_xy  = mmap.shape[1] // factor    # binned spatial size
            sxy          = min(nobj_bin_xy, nobj)     # safety crop vs cl.vars['obj']
            oz = max(0, (nzobj - nzobj_full // factor) // 2)
            oy = max(0, (nobj - nobj_bin_xy) // 2)
            if factor == 1:
                for k in range(cl.local_nzobj):
                    src_z = cl.st_obj + k - oz
                    if 0 <= src_z < nzobj_full:
                        row = np.asarray(mmap[src_z]).astype('complex64')[:sxy, :sxy]
                        cl.vars['obj'][k, oy:oy + sxy, oy:oy + sxy] = row
            else:
                N   = nobj_bin_xy * factor             # truncate to bin-multiple
                acc = np.empty((nobj_bin_xy, nobj_bin_xy), dtype='complex64')
                for k in range(cl.local_nzobj):
                    acc[:] = 0
                    count = 0
                    for dz in range(factor):
                        src_z = (cl.st_obj + k - oz) * factor + dz
                        if not 0 <= src_z < nzobj_full:
                            break
                        row = np.asarray(mmap[src_z]).astype('complex64')[:N, :N]
                        acc += row.reshape(nobj_bin_xy, factor, nobj_bin_xy, factor).mean(axis=(1, 3))
                        count += 1
                    if count > 0:
                        acc /= count
                    block = acc[:sxy, :sxy]
                    cl.vars['obj'][k, oy:oy + sxy, oy:oy + sxy] = block
                del acc
            del mmap

    # Reconstruct
    cl.BH(writer)
    if cli.update_rho and not rho_tuned:
        # Reuse the searched scales at the finer levels; Rec is rebuilt
        # per level and would otherwise go back to the --rho defaults.
        rho, rho_tuned = list(cl.rho), True

    prev_prb            = np.array(cl.vars['prb'][0])
    prev_code           = cl.vars['code'].get()
    prev_pos_local      = np.array(cl.vars['pos'][0])
    prev_pos_code_local = cl.vars['cpos'].get()
    prev_BIN            = BIN

    # Save (MPI streaming) — write from cl.vars['obj'] directly, matching its dtype.
    save_dtype = cl.vars['obj'].dtype
    comm.Barrier()
    save_path = os.path.join(out_dir, 'obj_final.npy')
    if rank == 0:
        mmap = np.lib.format.open_memmap(save_path, mode='w+', dtype=save_dtype, shape=(nobj, nobj, nobj))
        mmap[cl.st_obj : cl.end_obj] = cl.vars['obj']
        for r in range(1, comm.Get_size()):
            st, en = comm.recv(source=r, tag=0)
            buf = np.empty((en - st, nobj, nobj), dtype=save_dtype)
            comm.Recv(buf, source=r, tag=1)
            mmap[st:en] = buf
        del mmap
        logger.info(f'Level {level+1} done → {save_path}')
    else:
        comm.send((cl.st_obj, cl.end_obj), dest=0, tag=0)
        comm.Send(cl.vars['obj'], dest=0, tag=1)

    prev_save_path = save_path

    del cl
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    comm.Barrier()
