import numpy as np
import cupy as cp
import os
import time
import warnings
import pandas as pd
import cupy.fft

from .tomo import Tomo
from .lamino import Lamino
from . import data_mask
from . import rho_search
from . import shrink
from .propagation import Propagation
from .shift import Shift
from .shift_fft import ShiftFFT
from .chunking import Chunking
from .extra_terms import LaplacianTerm, PrbfitTerm
from .utils import make_pinned, mshow_approx, timer, log_params, apply_args, circular_mask, reprod
from .solver_core import CascadeLevels, BHBase
from .mpi_functions import MPIClass
from .logger_config import logger

np.set_printoptions(legacy="1.25")
warnings.filterwarnings("ignore", message=".*peer.*")
cupy.fft.config.get_plan_cache().set_size(0) # dont waste GPU memory

class Rec(CascadeLevels, BHBase):
    """Holotomography reconstruction (MPI over theta for the cascade, over z
    for the Radon transform).  lamino_angle (degrees) other than 0 swaps the
    Radon transform for the laminography operator (lamino.py).

    Forward model, per angle and distance k:
        d = K| D_k( prb_k * exp(i S_{pos_k, m_k}(R obj)) ) |^2
    with m_k the fixed demagnification from the shrink fit (setup_shrink).
    Variables (order of rho): obj, prb, pos.

    proj mirrors obj: vars/grads/etas['proj'] = R vars/grads/etas['obj'],
    redistributed to this rank's angles, so the cascade never calls R.
    precalc sets vars['proj']; compute_gradient sets grads['proj'] (which
    gradient_local first uses as the cascade gradient's accumulator);
    update_etas moves etas['proj'] with the same beta; the BH step moves
    vars['proj'] with the same alpha.
    """

    _var_names  = ('obj', 'prb', 'pos')
    _replicated = ('prb',)      # identical on every rank: rank 0 alone adds it to global sums

    def __init__(self, args):

        apply_args(self, args, estimate_rho=False, rho_estimate_niter=16,
                   pos_start_iter=0,   # pos_start_iter: see iterate
                   nprb=0, detector_mask=None,           # nprb: probe window, see _check_nprb
                   shift_type='fft', fused=True,         # fused: cuFFTDx kernels if found
                   lamino_angle=0.0,                     # degrees; 0 = Radon (Tomo)
                   model='intensity', psf_sigma=0.0,     # misfit, see _init_misfit
                   check_approx=False)

        self._set_cascade()

        # nobj: object width; ndobj: projection (psi) width, equal unless tomo_upsample > 1.
        # Tomo needs nobj even.
        if self.nobj % 2:
            raise ValueError(f"nobj must be even, got {self.nobj}")
        # dr1 implies detector pitch 1.5; init is pitch 1.
        self.tomo_method = getattr(args, 'tomo_method', 'init')
        if self.lamino_angle != 0 and self.tomo_method != 'init':
            raise ValueError("lamino_angle needs tomo_method='init'")
        self.tomo_upsample = 1.5 if self.tomo_method == 'dr1' else 1.0
        if self.tomo_upsample == 1.5:
            if self.nobj % 4:
                raise ValueError(f"nobj must be a multiple of 4 with tomo_method=dr1 "
                                 f"(ndobj = 1.5*nobj must be even), got {self.nobj}")
            self.ndobj = self.nobj * 3 // 2
        else:
            self.ndobj = self.nobj

        # Probe window nprb >= detector; 0 = the original model (see _check_nprb).
        self._check_nprb(self.nzobj, self.ndobj)

        # Distances handled per theta chunk (one proj upload serves them all);
        # config ndistchunk, 0 = all.
        nd = int(getattr(self, 'ndistchunk', 0) or 0)
        self.ndistchunk = min(nd, self.ndist) if nd > 0 else self.ndist
        self.dist_groups = [(k0, min(k0 + self.ndistchunk, self.ndist))
                            for k0 in range(0, self.ndist, self.ndistchunk)]
        nbytes = self._chunking_pool_bytes()

        ### multinode processing
        self.cl_mpi = MPIClass(args.comm, self.nzobj, self.ntheta, self.ndobj, 'complex64')
        self.local_nzobj = self.cl_mpi.local_nzobj
        self.local_ntheta = self.cl_mpi.local_ntheta
        self.rank      = self.cl_mpi.rank
        self.st_obj    = self.cl_mpi.st_obj
        self.end_obj   = self.cl_mpi.end_obj
        self.st_theta  = self.cl_mpi.st_theta
        self.end_theta = self.cl_mpi.end_theta
        # gpu_batch treats any array with shape[0] == local_ntheta as theta-chunked,
        # so the sweeps' whole [ndist, ...] probe and [1]/[3] accumulators must not match it.
        if self.local_ntheta in (self.ndist, 1, 3):
            raise ValueError(f"local_ntheta={self.local_ntheta} would chunk the probe "
                             f"(ndist={self.ndist}) or an accumulator; use another rank count")
        if self.rank == 0:
            logger.warning(
                f"tomo geometry: obj [{self.nzobj}, {self.nobj}, {self.nobj}] "
                f"-> proj [{self.ntheta}, {self.nzobj}, {self.ndobj}]  "
                f"(tomo_upsample={self.tomo_upsample}, voxel z:x = 1:{self.tomo_upsample})")
            if self.tomo_upsample != 1.0 and self.lam_laplacian > 0:
                logger.warning(
                    f"tomo_upsample={self.tomo_upsample} with lam_laplacian="
                    f"{self.lam_laplacian:g}: LaplacianTerm's 3-D stencil "
                    f"assumes isotropic voxels, so it penalises z gradients "
                    f"{self.tomo_upsample**2}x too strongly relative to x/y.")

        # X-ray propagation and magnification parameters for classes
        wavelength = 1.24e-09 / self.energy
        z2 = self.focustodetectordistance - self.z1
        magnifications = self.focustodetectordistance / self.z1
        norm_magnifications = magnifications / magnifications[0]
        distance = (self.z1 * z2) / self.focustodetectordistance * norm_magnifications**2
        voxelsize = self.detector_pixelsize / magnifications[0]
        derived = dict(
            wavelength=wavelength, z2=z2, magnifications=magnifications,
            norm_magnifications=norm_magnifications, distance=distance,
            voxelsize=voxelsize,
            fresnel_number=voxelsize**2 / (wavelength * distance))

        # Variable scalings, as-is unless estimate_rho searches them (rho_search)
        self._set_rho(args.rho)

        # sizes for normalization
        self.data_size = self.ntheta * self.ndist * self.nz * self.n
        self.prb_size  = self.ndist * self.nz * self.n
        self.obj_size  = self.nzobj * self.nobj**2
        # normalization constant to address work with normal operators
        self.norm_const = np.float32(np.sqrt(self.nobj / self.ntheta))
        self.norm_magnifications = norm_magnifications

        # create classes (one GPU per MPI rank via CUDA_VISIBLE_DEVICES)
        self.cl_chunking = Chunking(nbytes, self.nchunk)
        # the object -> projection operator; both map this rank's z-slab to
        # its angles with fwd(obj, proj) / adj(proj, obj)
        self.obj_mask = circular_mask(self.nobj, self.mask)
        if self.lamino_angle == 0:
            self.cl_tomo  = Tomo(self.nobj, self.nchunk, self.theta, self.mask,
                                 method=self.tomo_method, local_nz=self.cl_mpi.local_nzobj,
                                 gpu_batch=self.cl_chunking.gpu_batch, comm=self.cl_mpi.comm)
            logger.warning(
                f"tomo operator: method={self.cl_tomo.method}, E={self.cl_tomo.E}, "
                f"transpose={self.cl_tomo.transport}, "
                f"nfreq={self.cl_tomo.nfreq}, nd={self.cl_tomo.nd}, "
                f"pitch={self.cl_tomo.nd / self.cl_tomo.n:g}")
        else:
            self.cl_tomo = Lamino(
                self.nzobj, self.nobj, self.nobj, self.nzobj, self.ndobj, self.theta,
                np.pi / 2 - np.radians(self.lamino_angle), comm=args.comm,
                mask=None if np.isscalar(self.obj_mask) else self.obj_mask)
            logger.warning(f"lamino operator: angle={self.lamino_angle} deg, "
                           f"{self.cl_tomo.chunks()}")
        self.cl_prop  = Propagation(self.nprb, self.nprb, self.nchunk, self.ndist, wavelength, voxelsize, distance,
                                    fused=self.fused)
        if self.shift_type == 'fft':
            self.cl_shift = ShiftFFT(self.nprb, self.ndobj, self.nprb, self.nzobj, self.nchunk, fused=self.fused)
        elif self.shift_type == 'cubic':
            self.cl_shift = Shift(self.nprb, self.ndobj, self.nprb, self.nzobj, self.nchunk)
        else:
            raise ValueError(f"shift_type must be 'cubic' or 'fft', got {self.shift_type!r}")
        if self.lam_laplacian > 0:
            self.cl_lap_term = LaplacianTerm(self.lam_laplacian, self.obj_size,
                                             self.local_nzobj, self.nobj,
                                             self.cl_mpi, self.cl_chunking.gpu_batch,
                                             grad_pad=getattr(self, 'alloc_mode', 'full') != 'gen')
        # MUST come before PrbfitTerm: the probe-fit term takes the same taps.
        self._init_misfit()
        if self.model == 'amplitude' and self.rank == 0:
            logger.info("lam_laplacian should be ~4x smaller here for the same "
                        "relative weight; lam_prbfit should NOT be, PrbfitTerm "
                        "follows this knob and rescales with F0.")

        if self.lam_prbfit > 0:
            # Same K as F0.  The measured flat `ref` came off the same detector
            # through the same partially coherent beam as the data, so the model
            # for it is K|D.prb|^2, not |D.prb|^2 -- blurring one side of the
            # misfit and not the other would make the probe absorb the PSF.
            self.cl_prb_term = PrbfitTerm(self.lam_prbfit, self.prb_size,
                                          self.ndist, self.nz, self.n, self.cl_prop,
                                          psf_w=self.psf_w, model=self.model,
                                          crop=self._crop_det, pad=self._pad_det)

        self.alloc_arrays()
        self.setup_shrink()     # unit magnification until shrink_nd is read
        # fast refs
        self.gpu_batch = self.cl_chunking.gpu_batch
        self.redot_batch = self.cl_chunking.redot_batch
        self.linear_batch = self.cl_chunking.linear_batch
        self.linear_redot_batch = self.cl_chunking.linear_redot_batch
        self.mulc_batch = self.cl_chunking.mulc_batch
        self.redist = self.cl_mpi.redist
        self.allreduce  = self.cl_mpi.allreduce
        self.allreduce2 = self.cl_mpi.allreduce2
        self.allreduce_scalars = self.cl_mpi.allreduce_scalars
        
        # save convergence results
        self.table = pd.DataFrame(columns=["iter", "err", "time"])

        if self.rank == 0:
            derived.update(
                mpi_ranks=self.cl_mpi.size, local_ntheta=self.local_ntheta,
                local_nzobj=self.local_nzobj, ndistchunk=self.ndistchunk,
                gpu_batch=self.gpu_batch,
                shift_type=self.shift_type, model=self.model,
                psf_sigma=self.psf_sigma, rho_sq=self.rho_sq,
                estimate_rho=self.estimate_rho,
                rho_estimate_niter=self.rho_estimate_niter,
                norm_const=self.norm_const)
            log_params("Rec parameters", vars(args), derived)

    def _chunking_pool_bytes(self):
        """Size of the single GPU block Chunking carves its buffers from: the
        largest @gpu_batch call site, double-buffered, plus 10%.  A new call
        site bigger than these must be added here."""
        c64, f32 = 8, 4
        obj_slab = self.nobj * self.nobj * c64                    # one z-slab of obj
        obj  = self.nchunk * obj_slab
        proj = self.nchunk * self.nzobj * self.ndobj * c64
        det  = self.nchunk * self.nz * self.n * f32               # one detector chunk
        win  = self.nchunk * self.nprb * self.nprb * c64          # one probe-window field
        # per distance: data + 3 pos and demag [nchunk, 2] + mask [nchunk, nz+n]
        dist = det + 4 * self.nchunk * 2 * f32 + self.nchunk * (self.nz + self.n) * f32
        sizes = [
            # cascade (hessian/gradient kernels): 3 proj, slack, the distance group,
            # and F0's 7 detector temporaries (the measured dF0 peak)
            3 * proj + self.nchunk * f32 + self.ndistchunk * dist + 7 * det
            + (6 * win if self._cropping else 0),     # shifted psi, psi*prb, padded adjoint, ...
            3 * obj,                                              # linear_batch on obj
            # Tomo.fwd/adj: its tmp is chunked on z, so a chunk holds every angle
            self.nchunk * self.ntheta * self.ndobj * c64 + obj,
        ]
        if self.lam_laplacian > 0:
            sizes += [3 * obj + 4 * obj_slab,                     # gradient_laplacian
                      2 * obj + 8 * obj_slab]                     # laplacian hessian3
        return int(2.1 * max(sizes))

    def alloc_arrays(self):
        """Allocate all pinned CPU and CuPy GPU buffers used during reconstruction.

        args.alloc_mode = 'gen' (gen_data.py) skips the gradient and
        conjugate-direction buffers entirely: generation only ever touches
        vars / data (and the tomo operator's tmp).  Allocating grads/etas and clearing the dicts
        afterwards still peaks at 3 obj-slabs + 3 proj-slabs of pinned memory,
        two thirds of which is never used -- at bin 1 that peak is 4.2 TiB
        against 1.8 TiB for what generation actually needs.  'full' (default)
        allocates everything, so reconstruction is unaffected.
        """
        gen = getattr(self, 'alloc_mode', 'full') == 'gen'
        prb_shape = [self.ndist, self.nprb, self.nprb]
        obj_shape = [self.local_nzobj, self.nobj, self.nobj]
        # vars/etas/grads['obj'] alias the padded scratch owned by cl_lap_term when
        # the Laplacian term is active; otherwise plain obj-shape buffers. All
        # three carry ghost rows so a single chunked pass can differentiate any
        # of them (LaplacianTerm.hessian3).
        if hasattr(self, 'cl_lap_term'):
            obj_buf   = self.cl_lap_term.obj_view
            etas_obj  = self.cl_lap_term.etas_view
            grads_obj = self.cl_lap_term.grads_view
        else:
            obj_buf  = make_pinned(obj_shape, dtype='complex64'); obj_buf[:]  = 0
            # etas/grads['obj'] are gradient-side buffers: not allocated in gen mode.
            etas_obj  = None if gen else make_pinned(obj_shape, dtype='complex64')
            grads_obj = None if gen else make_pinned(obj_shape, dtype='complex64')
            for b in (etas_obj, grads_obj):
                if b is not None:
                    b[:] = 0

        # prb / pos are pinned host arrays, uploaded once per gpu_batch call.
        self.vars = {
            'obj':  obj_buf,
            'pos':  make_pinned([self.ndist, self.local_ntheta, 2],         dtype='float32'),
            'prb':  make_pinned(prb_shape,                                 dtype='complex64'),
            'proj': make_pinned([self.local_ntheta, self.nzobj, self.ndobj], dtype='complex64'),
        }
        # measurement data; ref is owned by cl_prb_term — aliased here for back-compat
        # so external code (readers, gen_ref out-arg) can keep using cl.ref.
        self.data = make_pinned([self.ndist, self.local_ntheta, self.nz, self.n], dtype='float32')
        if hasattr(self, 'cl_prb_term'):
            self.ref = self.cl_prb_term.ref
        else:
            self.ref = cp.empty([self.ndist, self.nz, self.n], dtype='float32')
        # gradient and conjugate-direction buffers (reconstruction only)
        self.grads, self.etas = {}, {}
        if not gen:
            for ge in self.grads, self.etas:
                ge["pos"]  = make_pinned([self.ndist, self.local_ntheta, 2], dtype='float32')
                ge["proj"] = make_pinned([self.local_ntheta, self.nzobj, self.ndobj], dtype='complex64')
            # grads['prb'] is a shared gpu_batch output: Chunking sums it on the GPU
            # over theta chunks and copies it back after each distance group.
            self.grads["prb"] = make_pinned(prb_shape, dtype='complex64')
            self.etas["prb"]  = make_pinned(prb_shape, dtype='complex64')
            self.etas["obj"]  = etas_obj
            self.grads["obj"] = grads_obj
            # etas must start at exactly zero, not at whatever the pinned pool
            # handed back: the first CG step is eta <- 0*eta - grad, and 0*NaN is NaN.
            for k, v in self.etas.items():
                if k != "obj":      # obj is zeroed at allocation above
                    v[:] = 0

        # Shrinkage as read from /exchange/shrink, and the fixed per-axis
        # demagnification F3 applies ([..., 0] = y, [..., 1] = x), set by setup_shrink
        self.shrink_nd = cp.zeros((self.ndist, self.local_ntheta, 2), dtype='float32')
        self.eff_demag = cp.zeros((self.ndist, self.local_ntheta, 2), dtype='float32')

        # Out-of-grid detector mask, filled by setup_mask in precalc: axis-
        # separable per (dist, angle), [..., :nz] rows and [..., nz:] columns,
        # because a dense mask would cost ~30 GB.  Ones until then.
        self.mask_1d, self.mask_box = data_mask.alloc(
            self.ndist, self.local_ntheta, self.nz, self.n)
        self._set_mask()

    def BH(self, writer=None):
        vars  = self.vars
        grads = self.grads
        etas  = self.etas

        self.precalc(vars)
        self.error_debug(vars, -1)

        if self.estimate_rho:
            rho_search.estimate_rho(self, vars, grads, etas, self._var_names,
                                    lambda: self.min(vars), ["iter", "err", "time"],
                                    self.rho_estimate_niter)

        self.iterate(vars, grads, etas, writer)
        vars["obj"] *= self.norm_const   # undo precalc's normalization
        return vars

    def setup_shrink(self):
        """Fixed demagnification eff_demag = (1 + A t + B)/nm from a linear fit
        of shrink_nd over all angles (rank 0 fits, then broadcasts)."""
        comm = self.cl_mpi.comm
        tp = np.zeros((self.ndist, 2, 2), dtype='float32')
        if comm.allreduce(int(bool(cp.any(self.shrink_nd)))):
            gathered = comm.gather(
                (self.st_theta, cp.asnumpy(self.shrink_nd).astype('float32')), root=0)
            if self.rank == 0:
                full = np.zeros((self.ndist, self.ntheta, 2), dtype='float32')
                for st, arr in gathered:
                    full[:, st:st + arr.shape[1]] = arr
                tp, rms = shrink.fit(full)
                for d in range(self.ndist):
                    for ax, name in enumerate(('y', 'x')):
                        logger.warning(f'shrink fit: dist={d} axis={name}  '
                                       f'A={tp[d, 0, ax]:+.4e} B={tp[d, 1, ax]:+.4e}  '
                                       f'RMS_fit={rms[d, ax]:.3e}')
            comm.Bcast(tp, root=0)
        t = shrink.t_grid(self.ntheta)[self.st_theta:self.end_theta, None]
        nm = np.asarray(self.norm_magnifications, dtype='float32')[:, None, None]
        self.eff_demag[:] = cp.asarray((1 + shrink.evaluate(tp, t)) / nm)
        # distances at exactly unit magnification take the plain FFT shift
        self._unit_demag = [bool(comm.allreduce(int(not cp.all(self.eff_demag[k] == 1))) == 0)
                            for k in range(self.ndist)]

    def setup_mask(self, vars):
        """Out-of-grid detector mask, once per level from the initial pos and
        eff_demag.  See data_mask."""
        data_mask.setup(self, cp.asnumpy(self.eff_demag), vars['pos'],
                        int(getattr(self, 'ndobj', self.nobj)))  # test stubs lack ndobj

    def precalc(self, vars):
        """One-time setup at the start of BH: shrinkage, obj normalization,
        pos snapshot, initial proj = R obj (cl_tomo.fwd)."""
        self.setup_shrink()
        self.setup_mask(vars)

        # normalize obj to work with normal operators (restored at BH exit)
        vars["obj"] /= self.norm_const
        if self.start_iter == 0:
            vars["obj"] *= self.obj_mask

        self.pos_init = vars['pos'].copy()

        self.cl_tomo.fwd(vars["obj"], vars['proj'])

    def compute_gradient(self, vars, grads):
        """gradients(), then grads['proj'] = R grads['obj'] for the Hessian
        sweep; see the proj note in the class docstring."""
        self.gradients(vars, grads)
        self.cl_tomo.fwd(grads["obj"], grads['proj'])

    def update_etas(self, grads, etas, beta):
        """BHBase.update_etas, plus the projection-space direction."""
        top = super().update_etas(grads, etas, beta)
        self.linear_batch(etas['proj'], grads['proj'], beta, -1)
        return top

    def hessian3(self, vars, grads, etas):
        """{B(g,g), B(g,e), B(e,e)}: data term + regularization, local (not
        allreduced).  The Laplacian term ignores its arguments: g and e are the
        interiors of the padded slabs it owns (see LaplacianTerm.hessian3)."""
        h = np.array(self.hessian3_local(vars, grads, etas))
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            h += [float(v) for v in self.cl_prb_term.hessian3(
                vars["prb"], grads["prb"], etas["prb"])]
        if hasattr(self, 'cl_lap_term'):
            h += [float(v) for v in self.cl_lap_term.hessian3()]
        return tuple(float(v) for v in h)

    def gradients(self, vars, grads):
        """Data-term gradient (cascade over angles, then the adjoint Radon over
        z), plus the probe-fit and Laplacian terms."""
        self.gradient_local(vars, grads)
        self.cl_tomo.adj(grads['proj'], grads['obj'])
        if hasattr(self, 'cl_lap_term'):
            self.cl_lap_term.gradient(grads['obj'])
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            self.cl_prb_term.gradient(grads["prb"], vars["prb"], self.rho_sq['prb'])
        grads['prb'][:] = self.allreduce(grads['prb'])

    # ---- the sweeps over this rank's angles ----------------------------------
    # One gpu_batch call per distance group k0..k1 (ndistchunk).  Per chunk of
    # angles the group's distances run one after another on the same proj chunk,
    # turned into the shift's coefficients once (_coeff).  The probe is passed
    # whole ([ndist, ...], shared) and read at the absolute distance k.

    def _distance(self, k, mask, demag):
        """Before distance k of a chunk: its detector mask and demagnification."""
        self._dist_idx = k
        self._set_mask(mask)
        self._demag = None if self._unit_demag[k] else demag
        self._apply_F_cache = {}

    def value_local(self, v):
        """Data term summed over this rank's angles, for variables v."""
        out = cp.zeros(1, dtype='float32')
        for k0, k1 in self.dist_groups:
            nd = k1 - k0

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
            def _value(self, out, proj, *a):
                # chunked: proj, nd*(pos, data, mask, demag); shared: prb
                pos, data, mask, demag = (a[i * nd:(i + 1) * nd] for i in range(4))
                prb = a[4 * nd]
                proj = self._coeff(proj)
                for j in range(nd):
                    k = k0 + j
                    self._distance(k, mask[j], demag[j])
                    y = self.apply_F_from([prb[k], proj, pos[j]], 1)
                    out += self.F0(y, data[j])

            ks = range(k0, k1)
            _value(self, out, v['proj'],
                   *[v['pos'][k] for k in ks], *[self.data[k] for k in ks],
                   *[self.mask_1d[k] for k in ks], *[self.eff_demag[k] for k in ks],
                   v['prb'])
        self._set_mask()
        return out[0]

    @timer
    def gradient_local(self, v, grads):
        """Data-term gradient into grads, each variable times its rho_sq.
        grads['proj'] sums over the distances, so it goes in again as an input
        and a later group starts from the earlier ones' total; the cubic
        prefilter's adjoint runs once, on the last group's sum."""
        grads['prb'][:] = 0
        grads['proj'][:] = 0
        groups = self.dist_groups
        for gi, (k0, k1) in enumerate(groups):
            nd = k1 - k0
            last = gi == len(groups) - 1

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=nd + 2)
            def _grad(self, gproj, *a):
                # out: gproj, nd*gpos (chunked), gprb (shared, summed over chunks)
                # in:  gproj, proj, nd*(pos, data, mask, demag) (chunked), prb
                gpos, gprb = a[:nd], a[nd]
                b = a[nd + 1:]
                pos, data, mask, demag = (b[2 + i * nd:2 + (i + 1) * nd] for i in range(4))
                prb = b[2 + 4 * nd]
                proj = self._coeff(b[1])
                gproj[:] = b[0]
                for j in range(nd):
                    k = k0 + j
                    self._distance(k, mask[j], demag[j])
                    y = self.gradient_chain([prb[k], proj, pos[j]], data[j])
                    gprb[k] += y[0].sum(0) * self.rho_sq['prb']
                    gproj += y[1] * self.rho_sq['obj']
                    gpos[j][:] = y[2] * self.rho_sq['pos']
                if last and self.shift_type == 'cubic':
                    gproj[:] = self.cl_shift.coeff(gproj)

            ks = range(k0, k1)
            _grad(self, grads['proj'], *[grads['pos'][k] for k in ks], grads['prb'],
                  grads['proj'], v['proj'],
                  *[v['pos'][k] for k in ks], *[self.data[k] for k in ks],
                  *[self.mask_1d[k] for k in ks], *[self.eff_demag[k] for k in ks],
                  v['prb'])
        self._set_mask()

    @timer
    def hessian3_local(self, v, g, e):
        """{B(g,g), B(g,e), B(e,e)} of the data term from one sweep."""
        out = cp.zeros(3, dtype='float32')
        for k0, k1 in self.dist_groups:
            nd = k1 - k0

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
            def _hess3(self, out, *a):
                # chunked: proj x/g/e, nd*(pos x, pos g, pos e, data, mask, demag);
                # shared: prb x/g/e
                xproj, gproj, eproj = (self._coeff(p) for p in a[:3])
                xpos, gpos, epos, data, mask, demag = (
                    a[3 + i * nd:3 + (i + 1) * nd] for i in range(6))
                xprb, gprb, eprb = a[3 + 6 * nd:]
                for j in range(nd):
                    k = k0 + j
                    self._distance(k, mask[j], demag[j])
                    out += self.hessian_sweep([xprb[k], xproj, xpos[j]],
                                              [gprb[k], gproj, gpos[j]],
                                              [eprb[k], eproj, epos[j]], data[j])

            ks = range(k0, k1)
            _hess3(self, out, v['proj'], g['proj'], e['proj'],
                   *[v['pos'][k] for k in ks], *[g['pos'][k] for k in ks],
                   *[e['pos'][k] for k in ks], *[self.data[k] for k in ks],
                   *[self.mask_1d[k] for k in ks], *[self.eff_demag[k] for k in ks],
                   v['prb'], g['prb'], e['prb'])
        self._set_mask()
        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def intensity(self, v, out):
        """Model intensity K|psi|^2 of every local frame into out [ndist, ...].
        Synthetic data has to carry the blur F0 applies, or every test against
        it is vacuous."""
        for k0, k1 in self.dist_groups:
            nd = k1 - k0

            @self.gpu_batch(axis_out=0, axis_inp=0, nout=nd)
            def _fwd(self, *a):
                # out: nd frames; in: proj, nd*(pos, mask, demag) (chunked), prb
                o, proj, b = a[:nd], self._coeff(a[nd]), a[nd + 1:]
                pos, mask, demag = (b[i * nd:(i + 1) * nd] for i in range(3))
                prb = b[3 * nd]
                for j in range(nd):
                    k = k0 + j
                    self._distance(k, mask[j], demag[j])
                    y = self.apply_F_from([prb[k], proj, pos[j]], 1)
                    o[j][:] = self._blur(reprod(y, y))

            ks = range(k0, k1)
            _fwd(self, *[out[k] for k in ks], v['proj'],
                 *[v['pos'][k] for k in ks], *[self.mask_1d[k] for k in ks],
                 *[self.eff_demag[k] for k in ks], v['prb'])
        self._set_mask()

    @timer
    def min(self, v):
        """Value of the functional at the variables v (a dict like vars)."""
        e = self.value_local(v)
        if self.rank == 0 and hasattr(self, 'cl_prb_term'):
            e += self.cl_prb_term.energy_local(v['prb'])
        if hasattr(self, 'cl_lap_term'):
            e += self.cl_lap_term.energy_local()
        return float(self.allreduce(np.array(cp.asnumpy(e), dtype='float32')))

    def vis_debug(self, vars, i, writer=None):
        """Per-iter checkpoint write (pos-error plot bundled in)."""
        if writer is None or not (i % self.checkpoint_step == 0 and self.checkpoint_step != -1):
            return
        # On a resumed run, i == start_iter would overwrite the checkpoint we
        # just read from; on a fresh run (start_iter == 0) iter 0 is a genuine
        # new state and is saved as checkpoint_0000.
        if i < self.start_iter or (i == self.start_iter and self.start_iter > 0):
            return
        writer.write_checkpoint(vars, i, self.norm_const, pos_init=self.pos_init)

    def check_approximation(self, vars, etas, top, bottom, alpha, i, writer=None):
        """Compare the real functional along the descent direction with the
        quadratic model used to pick alpha:
            f_real(t)   = self.min(vars + t*etas)
            f_approx(t) = self.min(vars) - top*t + 0.5*bottom*t**2
        Sampled at npp points in [0, 2*alpha]. With a writer, saves a PNG per
        triggered iteration under writer.path_out/check_approximation/; without
        a writer, shows the plot inline (rank 0 only).
        """
        if not (i % self.checkpoint_step == 0 and self.checkpoint_step != -1):
            return

        # scratch for vars + t*etas, allocated on the first triggered iter
        if not hasattr(self, '_chk'):
            self._chk = {k: (cp.empty_like(a) if isinstance(a, cp.ndarray)
                             else make_pinned(a.shape, a.dtype)) for k, a in vars.items()}
        trial = self._chk

        npp = 5
        t = np.linspace(0, 2 * alpha, npp).astype('float32')
        err_real = np.zeros(npp, dtype='float32')
        for k in range(npp):
            for name in vars:
                self.linear_batch(vars[name], etas[name], 1, t[k], out=trial[name])
            err_real[k] = self.min(trial)

        f0 = self.min(vars)
        err_approx = f0 - top * t + 0.5 * bottom * t * t

        if self.rank != 0:
            return

        if writer is None:
            mshow_approx(t, err_real, err_approx, True)
            return

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot(t, err_real,   "o-", label="real")
        ax.plot(t, err_approx, "x-", label="approx")
        ax.set_xlabel("t")
        ax.set_ylabel("functional")
        ax.set_title(f"iter {i}: alpha={alpha:.3e}")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        out_dir  = os.path.join(writer.path_out, "check_approximation")
        os.makedirs(out_dir, exist_ok=True)
        png_path = os.path.join(out_dir, f"check_approx_{i:04}.png")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        logger.info(f"check_approximation plot → {png_path}")

    def error_debug(self, vars, i):
        """Error logging and CSV checkpoint export. i=-1 is the initial-state call from
        BH (before the loop) and is always logged regardless of error_step."""
        if i != -1 and (self.error_step == -1 or i % self.error_step):
            return

        t_min = time.time()
        err = self.min(vars)
        min_time = time.time() - t_min
        if self.rank==0:
            if i==-1:
                logger.warning(f"Initial {err=:1.5e} ")
                self.table.loc[len(self.table)] = [i, err, 0]
            else:
                ittime = time.time()-self.time_start
                logger.warning(f"iter={i}: {ittime:.4f}sec (-min={ittime - min_time:.4f}sec) {err=:1.5e}")
                self.table.loc[len(self.table)] = [i, err, ittime]
            self.time_start = time.time()
            if hasattr(self, 'path_out'):
                name = f"{self.path_out}/conv.csv"
                os.makedirs(os.path.dirname(name), exist_ok=True)
                self.table.to_csv(name, index=False)
                # ... and a per-level copy.  The levels of a hierarchical run
                # share path_out, so conv.csv only ever holds the last level
                # that ran; conv_bin{bin}.csv keeps every level's history.
                if hasattr(self, 'bin'):
                    self.table.to_csv(f"{self.path_out}/conv_bin{self.bin}.csv",
                                      index=False)

    def gen_data(self, vars, out):
        """Synthetic data: the intensity K|psi|^2 that F0 compares against."""
        self.setup_shrink()
        vars["obj"] /= self.norm_const
        self.cl_tomo.fwd(vars["obj"], vars['proj'])
        self.intensity(vars, out)
        vars["obj"] *= self.norm_const
