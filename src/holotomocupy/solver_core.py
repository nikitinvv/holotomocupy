"""Pieces shared by Rec and RecNFP: the cascade levels F0-F3, the BH loop
and the CG step.

Misfit.  With J = K|x|^2 (K the detector PSF blur), d the measured INTENSITY
and a = sqrt(J), the per-pixel misfit g(J) is

    intensity   (J - d)^2
    amplitude   (sqrt(J) - sqrt(d))^2

and the derivatives need only two weights, g'(J)/2 (`pw`) and g''(J)/2 (`cw`);
see docs/source/pipeline.md.  `W` is F0's weight (masks, see _set_mask).  In
the amplitude model a is floored at AMP_FLOOR where it is a denominator, so
sqrt(d)/(4a^3) cannot diverge where no signal is predicted; the energy stays
exact.  err is NOT comparable between the two models.
"""
import time

import numpy as np
import cupy as cp

from .logger_config import logger
from .psf import psf_blur, psf_taps
from .utils import redot, reprod

AMP_FLOOR = np.float32(1e-3)


@cp.fuse()
def _energy_int(J, d):
    t = J - d
    return t * t


@cp.fuse()
def _energy_amp(J, d):
    t = cp.sqrt(J) - cp.sqrt(d)
    return t * t


@cp.fuse()
def _pw_amp(J, d, floor):
    a = cp.maximum(cp.sqrt(J), floor)
    return 0.5 * (1.0 - cp.sqrt(d) / a)


@cp.fuse()
def _cw_amp(v, J, d, floor):
    a = cp.maximum(cp.sqrt(J), floor)
    return (0.25 * cp.sqrt(d) / (a * a * a)) * v


def energy(J, d, model, W):
    """sum W g(J)."""
    return cp.sum(W * (_energy_amp if model == 'amplitude' else _energy_int)(J, d))


def pw(J, d, model, W):
    """W g'(J)/2: (J - d) for intensity, (a - sqrt(d))/(2a) for amplitude."""
    return W * (_pw_amp(J, d, AMP_FLOOR) if model == 'amplitude' else J - d)


def cw(v, J, d, model, W):
    """W g''(J)/2 * v: v for intensity, sqrt(d)/(4a^3) * v for amplitude."""
    return W * (_cw_amp(v, J, d, AMP_FLOOR) if model == 'amplitude' else v)


@cp.fuse()
def _d2F0_terms(t, p, x, y, z):
    return 2 * t * reprod(x, y) + p * reprod(z, y)


@cp.fuse()
def _scaled_px(x, p, scale):
    return (scale * p) * x


@cp.fuse()
def _exp_i(x22):
    return cp.exp(1j * x22)


@cp.fuse()
def _dexp_i(x22, y22):
    x12 = cp.exp(1j * x22)
    return x12, x12 * 1j * y22


@cp.fuse()
def _d2exp_i(x22, y22, z22, w22):
    e = cp.exp(1j * x22)
    y12 = e * (-y22 * z22)
    if w22 is not None:
        y12 = y12 + e * 1j * w22
    return y12


@cp.fuse()
def _gexp_i(x22, y12):
    return (-1j) * y12 * cp.conj(cp.exp(1j * x22))


class CascadeLevels:
    """Cascade levels F0 (misfit), F1 (propagation), F2 (exp(i phase)) and
    F3 (shift), identical in both solvers.  Each level has the functional F,
    its differential dF, second differential d2F_dF and adjoint gF.

    The host provides cl_prop, cl_shift, shift_type, data_size, model,
    psf_sigma, n, nz, nprb and _dist_idx (the propagator distance this pass
    runs at), and calls _init_misfit, _check_nprb and _set_mask() once.
    Further levels (coded.py) are appended after F3.

    Calling convention: x is the innermost input (the variables, input of
    the last level).  dF_i and d2F_dF_i get level i's own input, which
    hessian_sweep carries outwards; gF_i gets the innermost x and recomputes
    its input with apply_F_from(x, i+1) (memoized).  The F0 methods also take
    the data d, and gradient_chain starts gF0 with y = d.

    F0 = 1/N sum W g(K|x|^2), W the detector mask (see the header above)."""

    _nlevels  = 4      # F0..F3; coded.CodedLevels appends two more
    _det_w    = None   # detector_mask weight [nz, n] (data_mask), None = off
    _cropping = False  # nprb > n, set by _check_nprb
    _demag    = None   # this distance's per-frame magnification, None = unit;
                       # Rec's sweeps set it, RecNFP never does

    def _set_cascade(self):
        """The level lists F, dF, d2F_dF, gF of F0 ... F[_nlevels-1]."""
        levels = range(self._nlevels)
        self.F      = [getattr(self, f'F{i}') for i in levels]
        self.dF     = [getattr(self, f'dF{i}') for i in levels]
        self.d2F_dF = [getattr(self, f'd2F_dF{i}') for i in levels]
        self.gF     = [getattr(self, f'gF{i}') for i in levels]

    def apply_F_from(self, x, from_level):
        """F[from_level] o ... o F[-1] applied to x, i.e. the cascade value at
        level from_level-1.  Memoized by (id(x), level): the gF chain asks for
        every prefix of the same x.  The sweeps reset it per chunk, since
        id() is reused once an array is freed."""
        if from_level >= len(self.F):
            return x
        cache = self.__dict__.setdefault('_apply_F_cache', {})
        key = (id(x), from_level)
        if key not in cache:
            cache[key] = self.F[from_level](self.apply_F_from(x, from_level + 1))
        return cache[key]

    # ---- F0: x0 -> 1/N sum W g(K|x0|^2) -----------------------------------

    def _init_misfit(self):
        """psf_w from psf_sigma, and a check of model (both config parameters,
        defaults in the solver's apply_args).  Call before anything that takes
        the same taps (PrbfitTerm)."""
        # ONE Gaussian on the detector intensity, sigma in px of the grid the
        # data is on; 0 gives psf_w None, i.e. no blur.
        self.psf_sigma, self.psf_w = psf_taps(self.psf_sigma)
        if self.psf_w is not None and self.rank == 0:
            logger.info(f"PSF: one Gaussian on the detector intensity, "
                        f"sigma={self.psf_sigma:g} det.px ({self.psf_w.size} taps)")
        if self.model not in ('intensity', 'amplitude'):
            raise ValueError(f"model must be 'intensity' or 'amplitude', "
                             f"got {self.model!r}")
        if self.model == 'amplitude' and self.rank == 0:
            logger.info("misfit model: AMPLITUDE, 1/N sum W (sqrt(K|psi|^2) - "
                        "sqrt(d))^2 -- err is ~4x smaller than under the "
                        "intensity model and the two are NOT comparable")

    def _set_mask(self, m=None):
        """F0's weight W = rows * columns of one mask_1d chunk m [chunk, nz+n]
        (* the detector_mask weight); the sweeps set it per chunk, and m=None
        (outside a sweep) leaves only the detector weight."""
        if m is None:
            W = cp.ones(1, dtype='float32')
        else:
            W = m[:, :self.nz, None] * m[:, None, self.nz:]
        self._W = W if self._det_w is None else W * self._det_w

    def _blur(self, x):
        """K x; K^T = K (see psf.psf_blur), so one call serves both directions."""
        return psf_blur(x, self.psf_w)

    def _F0_p(self, x, d):
        """p = K[W g'(J)/2], the weight both derivatives use."""
        return self._blur(pw(self._blur(reprod(x, x)), d, self.model, self._W))

    def F0(self, x, d):
        """F0 = 1/N sum W g(J),  J = K|x|^2."""
        J = self._blur(reprod(x, x))
        return 1 / self.data_size * energy(J, d, self.model, self._W)

    def dF0(self, x, y, d, return_x=False):
        """dF0[y] = 4/N sum p Re(conj(x) y)."""
        return 4 / self.data_size * redot(self._F0_p(x, d) * x, y)

    def d2F_dF0(self, x, y, z, w, d):
        """d2F0[y,z] = 4/N sum { 2 t Re(conj(x) y) + p Re(conj(z) y) }
                       + 4/N sum p Re(conj(x) w)        (the w slot, = dF0[w])

            p = K[W g'(J)/2]
            t = K[W g''(J)/2 K Re(conj(x) z)]   <- TWO nested blurs, the mask
                                                   and curvature between them
        """
        W = self._W
        J = self._blur(reprod(x, x))
        p = self._blur(pw(J, d, self.model, W))
        t = self._blur(cw(self._blur(reprod(x, z)), J, d, self.model, W))
        v = _d2F0_terms(t, p, x, y, z)
        if w is not None:
            v += p * reprod(x, w)
        return 4 / self.data_size * cp.sum(v)

    def gF0(self, x, y):
        """grad F0 = (4/N) p x.  y is the data d."""
        x = self.apply_F_from(x, 1)
        return _scaled_px(x, self._F0_p(x, y), np.float32(4 / self.data_size))

    # ---- F1: (x11, x12) = (prb, exp_proj)  ->  D(x11 * x12) ----------------

    # nprb > n: the propagated field is nprb x nprb; _crop_det takes the detector
    # window out of it, _pad_det is the adjoint.  Identity unless _cropping.
    def _check_nprb(self, ny, nx):
        """Resolve self.nprb (0 = the detector size) and validate it against
        the detector and the projection grid (ny x nx)."""
        self.nprb = int(self.nprb) if self.nprb else max(self.n, self.nz)
        if (self.nprb < max(self.n, self.nz)
                or (self.nprb - self.n) % 2 or (self.nprb - self.nz) % 2):
            raise ValueError(f"nprb={self.nprb} must be >= the detector size "
                             f"({self.nz}x{self.n}) and differ from it by an even number")
        if nx < self.nprb or ny < self.nprb:
            raise ValueError(f"projection grid {ny}x{nx} is smaller than "
                             f"the probe window nprb={self.nprb}")
        self._cropping = self.nprb != self.n or self.nprb != self.nz

    def _crop_det(self, u):
        if not self._cropping:
            return u
        oy, ox = (self.nprb - self.nz) // 2, (self.nprb - self.n) // 2
        return cp.ascontiguousarray(u[..., oy:oy + self.nz, ox:ox + self.n])

    def _pad_det(self, g):
        if not self._cropping:
            return g
        oy, ox = (self.nprb - self.nz) // 2, (self.nprb - self.n) // 2
        out = cp.zeros(g.shape[:-2] + (self.nprb, self.nprb), dtype=g.dtype)
        out[..., oy:oy + self.nz, ox:ox + self.n] = g
        return out

    def F1(self, x):
        x11, x12 = x
        return self._crop_det(self.cl_prop.D(x11 * x12, self._dist_idx))

    def dF1(self, x, y, return_x=True):
        x11, x12 = x
        y11, y12 = y
        y0 = self._crop_det(self.cl_prop.D(y11 * x12 + x11 * y12, self._dist_idx))
        if return_x:
            return self._crop_det(self.cl_prop.D(x11 * x12, self._dist_idx)), y0
        return y0

    def d2F_dF1(self, x, y, z, w):
        x11, x12 = x
        y11, y12 = y
        z11, z12 = z
        w11, w12 = w
        if y12 is z12:              # diagonal form: keep the cheaper product
            y0 = 2 * y11 * y12
        else:
            y0 = y11 * z12 + z11 * y12
        if w11 is not None:
            y0 += w11 * x12
        if w12 is not None:
            y0 += x11 * w12
        return self._crop_det(self.cl_prop.D(y0, self._dist_idx))

    def gF1(self, x, y):
        x11, x12 = self.apply_F_from(x, 2)
        y12 = self.cl_prop.DT(self._pad_det(y), self._dist_idx)
        y11 = y12 * cp.conj(x12)        # per frame; the sweeps sum the shared probe
        y12 *= cp.conj(x11)
        return y11, y12

    # ---- F2: (x21, x22) = (prb, proj)  ->  (prb, exp(i proj)) --------------

    def F2(self, x):
        x21, x22 = x
        return x21, _exp_i(x22)

    def dF2(self, x, y, return_x=True):
        x21, x22 = x
        y21, y22 = y
        x12, y12 = _dexp_i(x22, y22)
        return ([x21, x12], [y21, y12]) if return_x else [y21, y12]

    def d2F_dF2(self, x, y, z, w):
        x21, x22 = x
        y21, y22 = y
        z21, z22 = z
        w21, w22 = w
        return [w21, _d2exp_i(x22, y22, z22, w22)]

    def gF2(self, x, y):
        y11, y12 = y
        x21, x22 = self.apply_F_from(x, 3)
        return [y11, _gexp_i(x22, y12)]

    # ---- F3: (x31, x32, x33) = (prb, proj, pos)  ->  (prb, S_pos(proj)) ----
    # x32 arrives as the shift's coefficients, one per frame (the sweeps call
    # _coeff once per chunk); the magnification is _demag's.

    def _coeff(self, p):
        """proj as the cubic shift's B-spline coefficients; the fft shift
        reads proj itself."""
        return self.cl_shift.coeff(p) if self.shift_type == 'cubic' else p

    def _shift_mag(self, pos):
        """The magnification for the frames of pos: _demag, or unit."""
        return self.cl_shift.unit_mag(len(pos)) if self._demag is None else self._demag

    def F3(self, x):
        x31, x32, x33 = x
        return [x31, self.cl_shift.curlySc(x32, x33, self._shift_mag(x33))]

    def dF3(self, x, y, return_x=True):
        x31, x32, x33 = x
        y31, y32, y33 = y
        m = self._shift_mag(x33)
        y22 = self.cl_shift.dcurlySc(x32, x33, m, y32, y33)
        if return_x:
            return [x31, self.cl_shift.curlySc(x32, x33, m)], [y31, y22]
        return [y31, y22]

    def d2F_dF3(self, x, y, z, w):
        x31, x32, x33 = x
        y31, y32, y33 = y
        z31, z32, z33 = z
        w31, w32, w33 = w
        m = self._shift_mag(x33)
        # coefficients CROSSED: each kernel slot contracts with its own shift
        # (see the slot-pairing note on ShiftFFT.d2curlySc)
        y22 = self.cl_shift.d2curlySc(x32, x33, m, z32, y33, y32, z33)
        if w32 is not None:
            y22 = y22 + self.cl_shift.dcurlySc(x32, x33, m, w32, w33)
        return [w31, y22]

    def gF3(self, x, y):
        y21, y22 = y
        x31, x32, x33 = self.apply_F_from(x, 4)
        dpsi, y33 = self.cl_shift.dcurlySadjc(x32, x33, self._shift_mag(x33), y22)
        return [y21, dpsi, y33]

    # ---- whole-chain sweeps at one (chunk, distance) ----------------------

    def gradient_chain(self, x, d):
        """gF0 ... gF[-1]: the gradient with respect to every slot of x."""
        y = d
        for gF in self.gF:
            y = gF(x, y)
        return y

    def hessian_sweep(self, x, g, e, d):
        """[B(g,g), B(g,e), B(e,e)] at x in one pass from the innermost level
        outwards, by the chain rule
            d2(F o G)[y, z] = d2F[dG y, dG z] + dF[d2G[y, z]]:
        d2F_dF_i(x, y, z, w) returns d2F_i[y, z] + dF_i[w], with w the
        second-order term of the levels already passed (None = 0), and dF_i
        carries x, g, e to the next level's input.  The same list on the
        diagonal keeps the `y is z` fast paths alive."""
        wgg, wge, wee = ([None] * len(x) for _ in range(3))
        for i in range(1, len(self.F))[::-1]:
            # all three see the pre-update x, g, e
            wgg = self.d2F_dF[i](x, g, g, wgg)
            wge = self.d2F_dF[i](x, g, e, wge)
            wee = self.d2F_dF[i](x, e, e, wee)
            fx, gn = self.dF[i](x, g)
            e = self.dF[i](x, e, return_x=False)
            x, g = fx, gn
        return cp.stack([self.d2F_dF[0](x, g, g, wgg, d),
                         self.d2F_dF[0](x, g, e, wge, d),
                         self.d2F_dF[0](x, e, e, wee, d)])


class BHBase:
    """The BH iteration loop and the CG step, shared by Rec and RecNFP.
    The host provides compute_gradient, hessian3, error_debug, vis_debug,
    rho_sq and _var_names / _replicated (variables identical on every rank,
    which only rank 0 adds to the global sums)."""

    def _set_rho(self, rho):
        """rho and rho_sq, rho ordered as _var_names."""
        rho, names = [float(r) for r in rho], self._var_names
        if len(rho) != len(names):
            raise ValueError(f"rho must have {len(names)} entries {list(names)}, "
                             f"got {rho}")
        self.rho = rho
        self.rho_sq = {k: r * r for k, r in zip(names, self.rho)}

    def compute_step(self, vars, grads, etas, i):
        """One CG step: beta, the etas update and alpha from a single sweep,
        with B(e_new, e_new) = beta^2 B(e,e) - 2 beta B(g,e) + B(g,g)."""
        # reduced BEFORE the expansion below: the regularization's B(g,e) and
        # B(e,g) agree only globally
        Qgg, Bge, Qee = self.allreduce_scalars(*self.hessian3(vars, grads, etas))
        # beta = B(g,e)/B(e,e), floored at 0 (Powell restart: B(g,e) < 0 points
        # beta*e away from descent); 0 on the first iteration, where etas is 0
        beta = 0.0 if i == self.start_iter or Qee == 0.0 else max(Bge / Qee, 0.0)
        # after the sweep: it overwrites the direction the sweep just read
        top, = self.allreduce_scalars(self.update_etas(grads, etas, beta))
        # alpha = top / B(e_new, e_new).  A concave or flat quadratic along eta
        # would walk uphill; top > 0 for a descent direction, so |bottom| keeps
        # the step downhill (no objective evaluation to backtrack against).
        bottom = beta * beta * Qee - 2.0 * beta * Bge + Qgg
        scale = abs(beta * beta * Qee) + abs(2.0 * beta * Bge) + abs(Qgg)
        if not bottom > 1e-6 * scale:
            logger.warning(
                f"iter={i}: non-convex alpha denominator bottom={bottom:.6e} "
                f"from Qgg={Qgg:.6e} Bge={Bge:.6e} Qee={Qee:.6e} beta={beta:.6e}"
                f" -- stepping along |bottom| instead of taking alpha<0")
            bottom = abs(bottom) if bottom != 0.0 else 1e-6 * scale
        return top / bottom, top, bottom

    def update_etas(self, grads, etas, beta):
        """etas <- beta*etas - grads, returning this rank's share of the alpha
        numerator -sum <eta, grad>/rho^2."""
        top = 0.0
        for v in self._var_names:
            if self.rho_sq[v] == 0:     # frozen: its grad and eta stay 0
                continue
            dot = self.linear_redot_batch(etas[v], grads[v], beta, -1)
            if v not in self._replicated or self.rank == 0:
                top -= dot / self.rho_sq[v]
        return top

    def iterate(self, vars, grads, etas, writer=None):
        """Main BH iteration loop. Assumes precalc() has already run."""
        self.time_start = time.time()
        # Positions are frozen while i < pos_start_iter: rho_sq['pos'] = 0 zeroes
        # the position gradient, and etas['pos'] starts at exactly 0, so nothing
        # moves them. At i == pos_start_iter etas['pos'] is still 0, so positions
        # restart on steepest descent whatever beta the other blocks are at.
        rho_sq_pos = self.rho_sq['pos']
        if self.rank == 0 and self.pos_start_iter > self.start_iter:
            logger.info(f'positions frozen until iter {self.pos_start_iter}')
        for i in range(self.start_iter, self.niter):
            self.rho_sq['pos'] = rho_sq_pos if i >= self.pos_start_iter else 0.0
            self.compute_gradient(vars, grads)
            alpha, top, bottom = self.compute_step(vars, grads, etas, i)
            if self.check_approx:
                self.check_approximation(vars, etas, top, bottom, alpha,
                                         i, writer)
            for v in vars:                # var <- var + alpha*eta
                self.linear_batch(vars[v], etas[v], 1, alpha)
            self.log_iter(vars, i, writer)
        self.rho_sq['pos'] = rho_sq_pos   # a run shorter than pos_start_iter

    def log_iter(self, vars, i, writer):
        """Error logging + visualization debug for this iter."""
        self.error_debug(vars, i)
        self.vis_debug(vars, i, writer)

