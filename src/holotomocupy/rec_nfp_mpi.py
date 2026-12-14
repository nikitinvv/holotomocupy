import numpy as np
import cupy as cp
import os
import time
import tifffile
import warnings
import pandas as pd
import cupy.fft

from .propagation import Propagation
from .shift import Shift
from .shift_fft import ShiftFFT
from .chunking import Chunking
from .utils import (make_pinned, mshow, mshow_polar, mshow_pos,
                    timer, write_tiff, log_params, apply_args, reprod)
from .mpi_functions import MPIClass
from . import rho_search
from . import data_mask
from .extra_terms import PrbfitTerm, Laplacian2DTerm
from .solver_core import CascadeLevels, BHBase
from .data_check import report_data
from .logger_config import logger

np.set_printoptions(legacy="1.25")
warnings.filterwarnings("ignore", message=".*peer.*")
cupy.fft.config.get_plan_cache().set_size(0)  # dont waste GPU memory


class RecNFP(CascadeLevels, BHBase):
    """Near-field ptychography reconstruction (MPI-parallel over frames).

    Forward model:  d = K| D( prb * exp(i S_pos(proj)) ) |^2
    Variables (order of rho): proj (nzobj x nobj), prb (1 x nprb x nprb), pos
    (1 x frames x 2); the leading axis is the one distance, as in Rec.
    Frames are distributed across ranks; prb/proj replicated.
    """

    _var_names  = ('proj', 'prb', 'pos')
    _replicated = ('prb', 'proj')   # identical on every rank: rank 0 alone adds them to global sums
    _dist_idx   = 0                 # one propagation distance

    def __init__(self, args):

        apply_args(self, args, shift_type='fft', estimate_rho=False,
                   rho_estimate_niter=16, rho_trial_error_step=-1,
                   mask_oob=True, mask_oob_margin=2.0, detector_mask=None,
                   pos_start_iter=0,
                   lam_prbfit=0.0, nprb=0, lam_laplacian=0.0, fused=True,
                   model='intensity', psf_sigma=0.0, check_approx=False)

        # Probe window nprb >= n (0 = the original model); the object grid must
        # hold it plus the shifts.
        self._check_nprb(self.nzobj, self.nobj)

        self._set_cascade()

        multiplier   = 4
        float_item   = np.dtype("float32").itemsize
        complex_item = np.dtype("complex64").itemsize
        # double-buffered data chunks (dominant) + overhead for other proper arrays
        nbytes = int(multiplier * self.nchunk * (self.nz * self.n * float_item + self.nobj * self.nobj * complex_item
                                                 + self.nprb * self.nprb * complex_item))

        # MPI: distribute theta; prb/proj replicated on all ranks
        self.cl_mpi       = MPIClass(args.comm, self.nzobj, self.ntheta, self.nobj, 'complex64')
        self.local_ntheta = self.cl_mpi.local_ntheta
        self.rank         = self.cl_mpi.rank
        self.st_theta     = self.cl_mpi.st_theta
        self.end_theta    = self.cl_mpi.end_theta
        # gpu_batch treats any array with shape[0] == local_ntheta as chunked
        if self.local_ntheta in (1, 3, self.nzobj):
            raise ValueError(f"local_ntheta={self.local_ntheta} would chunk proj "
                             f"(nzobj={self.nzobj}) or an accumulator; use another rank count")

        if self.rank == 0 and hasattr(self, 'path_out') and self.path_out:
            os.makedirs(os.path.join(self.path_out, 'checkpoints_tiff'), exist_ok=True)
        args.comm.Barrier()

        wavelength    = 1.24e-09 / self.energy
        z1            = self.z1
        z2            = self.focustodetectordistance - z1
        magnification = self.focustodetectordistance / z1
        distance      = z1 * z2 / self.focustodetectordistance
        voxelsize     = self.detector_pixelsize / magnification
        derived = dict(
            wavelength=wavelength, z2=z2, magnification=magnification,
            distance=distance, voxelsize=voxelsize,
            fresnel_number=voxelsize**2 / (wavelength * distance))

        self._set_rho(args.rho)

        self._init_misfit()

        self.cl_chunking = Chunking(nbytes, self.nchunk)
        self.cl_prop     = Propagation(self.nprb, self.nprb, self.nchunk, 1, wavelength, voxelsize,
                                       np.array([distance]), fused=self.fused)
        # nchunk builds the cuFFT plans up front.  The global plan cache is off
        # (set_size(0) above), so without it ShiftFFT re-plans on every call.
        if self.shift_type == 'fft':
            self.cl_shift = ShiftFFT(self.nprb, self.nobj, self.nprb, self.nzobj, self.nchunk, fused=self.fused)
        elif self.shift_type == 'cubic':
            self.cl_shift = Shift(self.nprb, self.nobj, self.nprb, self.nzobj, self.nchunk)
        else:
            raise ValueError(f"shift_type must be 'cubic' or 'fft', got {self.shift_type!r}")

        # Probe-fit to the flat, as in Rec: K|D.prb|^2 -> ref^2.  The caller
        # fills self.ref (an intensity, on the data's scale) before BH.
        if self.lam_prbfit > 0:
            self.cl_prb_term = PrbfitTerm(self.lam_prbfit, self.nz * self.n, 1,
                                          self.nz, self.n, self.cl_prop,
                                          psf_w=self.psf_w, model=self.model,
                                          crop=self._crop_det, pad=self._pad_det)
            self.ref = self.cl_prb_term.ref
            self.ref[:] = 1

        # Laplacian prior on proj: damps the near-Nyquist components the data
        # barely determine (nprb > n leaks them off the detector).
        if self.lam_laplacian > 0:
            self.cl_lap2d = Laplacian2DTerm(self.lam_laplacian, self.nzobj * self.nobj)

        self.alloc_arrays()

        self.table = pd.DataFrame(columns=["iter", "err", "time"])

        self.data_size = self.ntheta * self.nz * self.n
        self.prb_size  = self.nz * self.n       # the detector window, not nprb^2

        self.gpu_batch    = self.cl_chunking.gpu_batch
        self.redot_batch  = self.cl_chunking.redot_batch
        self.linear_batch = self.cl_chunking.linear_batch
        self.linear_redot_batch = self.cl_chunking.linear_redot_batch
        self.mulc_batch   = self.cl_chunking.mulc_batch
        self.allreduce    = self.cl_mpi.allreduce
        self.allreduce2   = self.cl_mpi.allreduce2
        self.allreduce_scalars = self.cl_mpi.allreduce_scalars

        if self.rank == 0:
            derived.update(
                mpi_ranks=self.cl_mpi.size, local_ntheta=self.local_ntheta,
                gpu_batch=self.gpu_batch, shift_type=self.shift_type,
                model=self.model, psf_sigma=self.psf_sigma,
                rho_sq=self.rho_sq, estimate_rho=self.estimate_rho,
                rho_estimate_niter=self.rho_estimate_niter,
                rho_trial_error_step=self.rho_trial_error_step)
            log_params("RecNFP parameters", vars(args), derived)

    def alloc_arrays(self):
        self.vars = {
            'prb':  cp.empty([1, self.nprb, self.nprb],   dtype='complex64'),
            'proj': cp.zeros([self.nzobj, self.nobj],     dtype='complex64'),
            'pos':  cp.zeros([1, self.local_ntheta, 2],   dtype='float32'),
        }
        self.data = make_pinned([1, self.local_ntheta, self.nz, self.n], dtype='float32')
        # Out-of-grid detector mask, filled in precalc: [..., :nz]
        # are the row factors, [..., nz:] the column factors, weight = their
        # outer product.  All ones until then.
        self.mask_1d, self.mask_box = data_mask.alloc(
            1, self.local_ntheta, self.nz, self.n)
        self._set_mask()
        self.grads, self.etas = {}, {}
        for ge in self.grads, self.etas:
            ge['prb']  = cp.zeros([1, self.nprb, self.nprb],  dtype='complex64')
            ge['proj'] = cp.zeros([self.nzobj, self.nobj],    dtype='complex64')
            ge['pos']  = cp.zeros([1, self.local_ntheta, 2],  dtype='float32')

    def BH(self, writer=None):
        vars  = self.vars
        grads = self.grads
        etas  = self.etas

        if getattr(self, 'inspect_data', True):
            report_data(self.data[0], self.cl_mpi.comm,
                        getattr(self, 'data_outlier_k', 5.0),
                        getattr(self, 'data_pixel_k', 8.0))

        self.precalc(vars)
        self.error_debug(vars, -1)

        # rho[prb] = rho[pos] = 0 leaves nothing to search (proj is the reference)
        if self.estimate_rho and (self.rho_sq['prb'] > 0 or self.rho_sq['pos'] > 0):
            rho_search.estimate_rho(self, vars, grads, etas, self._var_names,
                                    lambda: self.min(vars), ["iter", "err", "time"],
                                    self.rho_estimate_niter)

        self.iterate(vars, grads, etas, writer)
        return vars

    def precalc(self, vars):
        """One-time setup at the start of BH: snapshot the initial positions and
        drop the detector pixels whose shifted footprint leaves the nzobj x nobj
        object grid (see data_mask)."""
        self.pos_init = vars['pos'].copy()
        data_mask.setup(self, np.ones((1, self.local_ntheta, 2)),
                        vars['pos'], self.nobj)

    def compute_gradient(self, vars, grads):
        self.gradients(vars, grads)

    def hessian3(self, vars, grads, etas):
        """{B(g,g), B(g,e), B(e,e)} from one cascade sweep, plus the
        replicated probe-fit and Laplacian terms on rank 0."""
        hgg, hge, hee = self.hessian3_local(vars, grads, etas)
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):   # prb is replicated
            pgg, pge, pee = self.cl_prb_term.hessian3(
                vars['prb'], grads['prb'], etas['prb'])
            hgg, hge, hee = hgg + float(pgg), hge + float(pge), hee + float(pee)
        if self.rank == 0 and hasattr(self, 'cl_lap2d'):      # proj is replicated
            lgg, lge, lee = self.cl_lap2d.hessian3(vars['proj'], grads['proj'], etas['proj'])
            hgg, hge, hee = hgg + lgg, hge + lge, hee + lee
        return hgg, hge, hee

    def gradients(self, vars, grads):
        """Data-term gradient summed over ranks, plus the probe-fit and
        Laplacian terms (replicated, so added after the allreduce)."""
        self.gradient_local(vars, grads)
        grads['prb'][:]  = cp.array(self.allreduce(grads['prb'].get()))
        grads['proj'][:] = cp.array(self.allreduce(grads['proj'].get()))
        if hasattr(self, 'cl_prb_term'):
            self.cl_prb_term.gradient(grads['prb'], vars['prb'], self.rho_sq['prb'])
        if hasattr(self, 'cl_lap2d'):
            self.cl_lap2d.gradient(grads['proj'], vars['proj'], self.rho_sq['proj'])

    # ---- the sweeps over this rank's frames ----------------------------------
    # One distance, one gpu_batch call: per chunk the detector mask, then the
    # cascade with the one proj seen by every frame of the chunk.

    def _proj_frames(self, proj, n):
        """The one proj, as the shift's coefficients, for each of n frames: a
        broadcast view, no copy; the fused ShiftFFT reads it as one image."""
        p = self._coeff(proj)
        return cp.broadcast_to(p[None], (n,) + p.shape)

    def _chunk(self, mask):
        self._set_mask(mask)
        self._apply_F_cache = {}

    def value_local(self, v):
        """Data term summed over this rank's frames, for variables v."""
        out = cp.zeros(1, dtype='float32')

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _value(self, out, pos, data, mask, prb, proj):
            self._chunk(mask)
            y = self.apply_F_from([prb[0], self._proj_frames(proj, len(pos)), pos], 1)
            out += self.F0(y, data)

        _value(self, out, v['pos'][0], self.data[0], self.mask_1d[0], v['prb'], v['proj'])
        self._set_mask()
        return out[0]

    @timer
    def gradient_local(self, v, grads):
        """Data-term gradient into grads, each variable times its rho_sq; prb and
        proj are summed over the frames, then the cubic prefilter's adjoint runs
        once on the summed proj gradient (P is symmetric)."""
        grads['prb'][:] = 0
        grads['proj'][:] = 0

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=3)
        def _grad(self, gpos, gprb, gproj, pos, data, mask, prb, proj):
            self._chunk(mask)
            y = self.gradient_chain([prb[0], self._proj_frames(proj, len(pos)), pos], data)
            gprb[0] += y[0].sum(0) * self.rho_sq['prb']
            gproj += y[1].sum(0) * self.rho_sq['proj']
            gpos[:] = y[2] * self.rho_sq['pos']

        _grad(self, grads['pos'][0], grads['prb'], grads['proj'],
              v['pos'][0], self.data[0], self.mask_1d[0], v['prb'], v['proj'])
        self._set_mask()
        if self.shift_type == 'cubic':
            grads['proj'][:] = self.cl_shift.coeff(grads['proj'])

    @timer
    def hessian3_local(self, v, g, e):
        """{B(g,g), B(g,e), B(e,e)} of the data term from one sweep."""
        out = cp.zeros(3, dtype='float32')

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _hess3(self, out, xpos, gpos, epos, data, mask,
                   xprb, gprb, eprb, xproj, gproj, eproj):
            self._chunk(mask)
            n = len(xpos)
            out += self.hessian_sweep([xprb[0], self._proj_frames(xproj, n), xpos],
                                      [gprb[0], self._proj_frames(gproj, n), gpos],
                                      [eprb[0], self._proj_frames(eproj, n), epos], data)

        _hess3(self, out, v['pos'][0], g['pos'][0], e['pos'][0], self.data[0],
               self.mask_1d[0], v['prb'], g['prb'], e['prb'], v['proj'], g['proj'], e['proj'])
        self._set_mask()
        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def intensity(self, v, out):
        """Model intensity K|psi|^2 of every local frame into out [1, ...].
        Synthetic data has to carry the blur F0 applies, or every test against
        it is vacuous."""
        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _fwd(self, out, pos, mask, prb, proj):
            self._chunk(mask)
            y = self.apply_F_from([prb[0], self._proj_frames(proj, len(pos)), pos], 1)
            out[:] = self._blur(reprod(y, y))

        _fwd(self, out[0], v['pos'][0], self.mask_1d[0], v['prb'], v['proj'])
        self._set_mask()

    @timer
    def min(self, v):
        """Value of the functional at the variables v (a dict like vars)."""
        e = self.value_local(v)
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            e = e + self.cl_prb_term.energy_local(v['prb'])
        if self.rank == 0 and hasattr(self, 'cl_lap2d'):
            e = e + self.cl_lap2d.energy(cp.asarray(v['proj']))
        return float(self.allreduce(np.array([cp.asnumpy(e)], dtype='float32'))[0])

    def vis_debug(self, vars, i, writer=None):
        if not (i % self.checkpoint_step == 0 and self.checkpoint_step != -1):
            return
        if writer is not None:
            if i > self.start_iter:
                writer.write_checkpoint(vars, i)
            if self.rank == 0 and hasattr(self, 'path_out') and self.path_out:
                tiff_dir  = os.path.join(self.path_out, 'checkpoints_tiff')
                tiff_path = os.path.join(tiff_dir, f'checkpoint_{i:04}_proj_re.tiff')
                tifffile.imwrite(tiff_path, cp.asnumpy(vars['proj'].real))
                logger.info(f"NFP: proj_re TIFF saved → {tiff_path}")
        elif self.rank == 0:
            if hasattr(self, 'path_out'):
                tiff_dir = os.path.join(self.path_out, 'checkpoints_tiff')
                logger.info(f"Saving iter {i}: proj, prb to {tiff_dir}")
                write_tiff(vars['proj'].real,     f'{tiff_dir}/proj{i:04}')
                write_tiff(cp.angle(vars['prb'][0]), f'{tiff_dir}/prb{i:04}')
                np.save(f'{tiff_dir}/prb{i:04}.npy', vars['prb'][0].get())
            else:
                mshow(vars['proj'].real, True)
                mshow_polar(vars['prb'][0], True)
                mshow_pos(vars['pos'][0] - self.pos_init[0], True)

    def error_debug(self, vars, i):
        """i=-1 is the initial-state call from BH (before the loop) and is always logged
        regardless of error_step."""
        if i != -1 and not (i % self.error_step == 0 and self.error_step != -1):
            return
        err = self.min(vars)

        # Gather position errors from all ranks to rank 0
        pos_err = (vars['pos'][0] - self.pos_init[0]).get()   # [local_ntheta, 2]
        all_pos_err = self.cl_mpi.comm.gather(pos_err, root=0)

        if self.rank == 0:
            if i == -1:
                logger.warning(f"Initial {err=:1.5e}")
                self.table.loc[len(self.table)] = [i, err, 0]
            else:
                ittime = time.time() - self.time_start
                logger.warning(f"iter={i}: {ittime:.4f}sec {err=:1.5e}")
                self.table.loc[len(self.table)] = [i, err, ittime]
            pos_err_all = np.concatenate(all_pos_err, axis=0)
            logger.warning(f"  pos err y: {np.array2string(pos_err_all[:, 0], precision=4, separator=', ')}")
            logger.warning(f"  pos err x: {np.array2string(pos_err_all[:, 1], precision=4, separator=', ')}")
            self.time_start = time.time()
            if hasattr(self, 'path_out'):
                name = f"{self.path_out}/conv_nfp.csv"
                os.makedirs(os.path.dirname(name), exist_ok=True)
                self.table.to_csv(name, index=False)

    def gen_data(self, vars, out):
        """Synthetic data: the intensity K|psi|^2 that F0 compares against."""
        self.intensity(vars, out)
