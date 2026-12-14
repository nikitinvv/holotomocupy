"""Coded aperture: a code plane upstream of the sample, moved between frames::

    illum_t = D_c( prb * S_{cpos_t}(code) )
    d_t     = K| D( illum_t * exp(i S_{pos_t}(proj_t)) ) |^2

D_c propagates code -> sample over z1 (z1 - z1_code) / z1_code, at the sample
voxel (Fresnel scaling for the point source at the focus), so the code lives
on the sample-plane grid, ncode x ncode.  Two levels go on top of F3, with
x = [prb, proj, pos, code, cpos]:

    F4  [prb, proj, pos, cs]          -> [D_c(prb * cs), proj, pos]
    F5  [prb, proj, pos, code, cpos]  -> [prb, proj, pos, W S_cpos(code)]

W S_cpos is CodeWindow.  RecCoded is holotomography with the code moved per
angle (one distance); RecNFPCoded is near-field ptychography with the code
moved and the sample fixed (rho[pos] = 0) or moving.  See docs/source/coded.md.
"""
import h5py
import numpy as np
import cupy as cp
import cupyx.scipy.fft as cufft
from mpi4py import MPI

from .propagation import Propagation
from .shift_fft import ShiftFFT
from .rec_mpi import Rec
from .rec_nfp_mpi import RecNFP
from .utils import apply_args, reprod, timer
from .logger_config import logger


# Window sample (y, x) of frame t reads code[base + y - off_y, base + x - off_x]
# (periodic, like the whole-plane FFT shift), times the edge taper.
_GATHER = '''
    int x = i % nw, y = (i / nw) % nw, t = i / (nw * nw);
    int gy = (base + y - off[2 * t]) % nc;      if (gy < 0) gy += nc;
    int gx = (base + x - off[2 * t + 1]) % nc;  if (gx < 0) gx += nc;
'''
_gather = cp.ElementwiseKernel(
    'raw complex64 code, raw int32 off, raw float32 tap, int32 nc, int32 nw, int32 base',
    'complex64 out',
    _GATHER + 'out = code[gy * (long long)nc + gx] * (tap[y] * tap[x]);',
    'coded_gather')

# Its adjoint.  Windows overlap, hence atomicAdd.
_scatter = cp.ElementwiseKernel(
    'complex64 w, raw int32 off, raw float32 tap, int32 nc, int32 nw, int32 base',
    'raw complex64 out',
    _GATHER + '''
    complex<float> v = w * (tap[y] * tap[x]);
    float* p = reinterpret_cast<float*>(&out[gy * (long long)nc + gx]);
    atomicAdd(p, v.real());
    atomicAdd(p + 1, v.imag());
    ''',
    'coded_scatter')


def window_pad(n, frac):
    """Smallest pad >= frac*n making the window n + 2 pad cuFFT-fast."""
    m = cufft.next_fast_len(n + 2 * int(np.ceil(frac * n)))
    while (m - n) % 2:
        m = cufft.next_fast_len(m + 1)
    return (m - n) // 2


def _taper(m, pad):
    """Raised cosine over the outer pad samples, 1 inside: damps the ringing
    off the window's hard edge (the fork measured 9.2e-4 -> 2.0e-4)."""
    t = np.ones(m, dtype='float32')
    ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(pad) + 0.5) / pad))
    t[:pad], t[m - pad:] = ramp, ramp[::-1]
    return cp.asarray(t)


class CodeWindow:
    """S_cpos(code) for a batch of frames, each from its own window of the
    code plane.

    The integer part off = round(cpos) is carried exactly by the gather, so
    only the residual cpos - off is FFT-interpolated, on an n + 2 pad window
    instead of the whole ncode plane.  This approximates the whole-plane shift
    (taper, truncated sinc tail), but scatter is the exact adjoint of gather,
    so the derivatives are those of the windowed operator.  off must not move
    while objectives are compared: freeze() once per run, drift() after."""

    def __init__(self, n, ncode, pad_frac=0.125, nchunk=None, fused=True):
        self.pad = window_pad(n, pad_frac)
        self.n, self.ncode, self.nwin = n, ncode, n + 2 * self.pad
        if self.nwin > ncode or (ncode - n) % 2:
            raise ValueError(f"ncode={ncode} must be >= the window {self.nwin} "
                             f"and differ from n={n} by an even number")
        if self.pad <= n // 16:
            raise ValueError(f"code_pad_frac={pad_frac}: pad {self.pad} leaves no room "
                             f"for drift beyond the n/16 = {n // 16} taper margin")
        # zero offset = the window centred on the plane
        self.base = (ncode - self.nwin) // 2
        self.shift = ShiftFFT(n, self.nwin, n, self.nwin, nchunk, fused=fused)
        self.tap = _taper(self.nwin, self.pad)
        self.off = self.off_chunk = None

    def _launch(self, kernel, a, out):
        kernel(a, self.off_chunk, self.tap, np.int32(self.ncode),
               np.int32(self.nwin), np.int32(self.base), out)
        return out

    def freeze(self, cpos):
        """Pin the integer offsets at round(cpos) [frames, 2]."""
        self.off = cp.rint(cp.asarray(cpos)).astype('int32')
        reach = int(cp.abs(self.off).max()) + self.nwin // 2 if self.off.size else 0
        if reach > self.ncode // 2:
            logger.warning(f"code windows reach {reach} px from the centre of a "
                           f"{self.ncode} code plane and wrap around it")
        return self.off

    def drift(self, cpos):
        """Largest abs(cpos - off), and the most the pad absorbs (the fork's
        margin: keep the taper ramp n/16 clear of the read region)."""
        d = float(cp.abs(cp.asarray(cpos) - self.off).max()) if self.off.size else 0.0
        return d, self.pad - self.n // 16

    def select(self, off_chunk=None):
        """The frames gather/scatter/resid act on: this chunk's rows of off,
        or every frame (None)."""
        self.off_chunk = self.off if off_chunk is None else off_chunk

    def gather(self, code):
        out = cp.empty((len(self.off_chunk), self.nwin, self.nwin), dtype='complex64')
        return self._launch(_gather, cp.ascontiguousarray(code), out)

    def scatter(self, w):
        out = cp.zeros((self.ncode, self.ncode), dtype='complex64')
        return self._launch(_scatter, cp.ascontiguousarray(w), out)

    def resid(self, cpos):
        return cpos - self.off_chunk.astype('float32')


class CodeToDetector:
    """D o D_c for the probe-fit term: the flat is the direct beam, so the probe,
    defined at the code plane, reaches the detector with no code and no sample."""

    def __init__(self, prop, prop_code):
        self.prop, self.prop_code = prop, prop_code

    def D(self, u, j):
        return self.prop.D(self.prop_code.D(u, 0), j)

    def DT(self, g, j):
        return self.prop_code.DT(self.prop.DT(g, j), 0)


class CodedLevels:
    """F4, F5 and the run-level code handling.  Mix in before the solver:
    class RecCoded(CodedLevels, Rec); each coded solver has its own sweeps.
    Config keys: z1_code (focus to code, m; negative is accepted), ncode,
    code_pad_frac (0.125)."""

    _nlevels    = 6
    cwin_offset = None   # [1, frames, 2] code window offsets, set by freeze_code

    def __init__(self, args):
        apply_args(self, args, code_pad_frac=0.125)
        for key in ('z1_code', 'ncode'):
            if not hasattr(self, key):
                raise ValueError(f"coded aperture needs config key {key!r}")
        super().__init__(args)
        z1 = float(np.atleast_1d(self.z1)[0])
        voxelsize = self.detector_pixelsize * z1 / self.focustodetectordistance
        self.distance_code = z1 * (z1 - self.z1_code) / self.z1_code
        self.cl_prop_code = Propagation(self.nprb, self.nprb, self.nchunk, 1,
                                        1.24e-09 / self.energy, voxelsize,
                                        np.array([self.distance_code]), fused=self.fused)
        self.cl_code = CodeWindow(self.nprb, self.ncode, self.code_pad_frac,
                                  self.nchunk, self.fused)
        if hasattr(self, 'cl_prb_term'):
            self.cl_prb_term.cl_prop = CodeToDetector(self.cl_prop, self.cl_prop_code)
        if self.rank == 0:
            logger.warning(f"coded: ncode={self.ncode}, window {self.cl_code.nwin} "
                           f"(pad {self.cl_code.pad}), code->sample "
                           f"{self.distance_code:.4e} m at the sample voxel")

    def alloc_arrays(self):
        super().alloc_arrays()
        nc, nt = self.ncode, self.local_ntheta
        self.vars['code'] = cp.ones((1, nc, nc), dtype='complex64')
        self.vars['cpos'] = cp.zeros((1, nt, 2), dtype='float32')
        for ge in self.grads, self.etas:     # empty in Rec's gen mode
            if ge:
                ge['code'] = cp.zeros((1, nc, nc), dtype='complex64')
                ge['cpos'] = cp.zeros((1, nt, 2), dtype='float32')

    # ---- run-level state ----------------------------------------------

    def freeze_code(self, cpos):
        """Pin the code windows at round(cpos) [1, frames, 2]; BH, gen_data and
        a drifted compute_gradient call this before any sweep."""
        self.cwin_offset = self.cl_code.freeze(cpos[0])[None]

    def precalc(self, vars):
        super().precalc(vars)
        self.freeze_code(vars['cpos'])

    def compute_gradient(self, vars, grads):
        d, lim = self.cl_code.drift(vars['cpos'][0])
        d = self.cl_mpi.comm.allreduce(d, op=MPI.MAX)
        if d > lim:
            # the windowed operator moves slightly, so CG restarts (etas = 0 -> beta = 0)
            self.freeze_code(vars['cpos'])
            for e in self.etas.values():
                e[:] = 0
            if self.rank == 0:
                logger.warning(f"cpos drifted {d:.2f} px > {lim} px: code windows "
                               f"refrozen, CG restarted")
        super().compute_gradient(vars, grads)

    def gradients(self, vars, grads):
        super().gradients(vars, grads)
        grads['code'][:] = cp.asarray(self.allreduce(grads['code'].get()))

    def gen_data(self, vars, out):
        self.freeze_code(vars['cpos'])
        super().gen_data(vars, out)

    def vis_debug(self, vars, i, writer=None):
        super().vis_debug(vars, i, writer)
        # Rec's schedule; a resumed run does not overwrite the checkpoint it read
        if (self.checkpoint_step == -1 or i % self.checkpoint_step
                or (i == self.start_iter and i > 0)):
            return
        path = getattr(writer, 'h5_dir', None) or getattr(self, 'path_out', None)
        if path:
            self.write_code(vars, f"{path}/code_{i:04}.h5")

    def write_code(self, vars, path):
        """code and every rank's cpos (frame order) to one h5 file."""
        parts = self.cl_mpi.comm.gather(vars['cpos'][0].get(), root=0)
        if self.rank == 0:
            with h5py.File(path, 'w') as f:
                f.create_dataset('code', data=vars['code'][0].get())
                f.create_dataset('cpos', data=np.concatenate(parts))
            logger.info(f"code checkpoint -> {path}")

    # ---- F4: [prb, proj, pos, cs] -> [D_c(prb * cs), proj, pos] -----------

    def F4(self, x):
        prb, proj, pos, cs = x
        return [self.cl_prop_code.D(prb * cs, 0), proj, pos]

    def dF4(self, x, y, return_x=True):
        prb, _, _, cs = x
        y0 = [self.cl_prop_code.D(y[0] * cs + prb * y[3], 0), y[1], y[2]]
        return (self.F4(x), y0) if return_x else y0

    def d2F_dF4(self, x, y, z, w):
        prb, _, _, cs = x
        u = 2 * y[0] * y[3] if y is z else y[0] * z[3] + z[0] * y[3]
        if w[0] is not None:
            u = u + w[0] * cs
        if w[3] is not None:
            u = u + prb * w[3]
        return [self.cl_prop_code.D(u, 0), w[1], w[2]]

    def gF4(self, x, y):
        prb, _, _, cs = self.apply_F_from(x, 5)
        t = self.cl_prop_code.DT(y[0], 0)
        gprb = t * cp.conj(cs)           # per frame, like gF1
        t *= cp.conj(prb)
        return [gprb, y[1], y[2], t]

    # ---- F5: [prb, proj, pos, code, cpos] -> [prb, proj, pos, W S_cpos(code)]

    def _win(self, code):
        """gather(code), memoized per chunk like apply_F_from: the sweeps ask
        for the same windows several times."""
        key = ('win', id(code))
        cache = self.__dict__.setdefault('_apply_F_cache', {})
        if key not in cache:
            cache[key] = self.cl_code.gather(code)
        return cache[key]

    def _shift_args(self, x):
        # raw windows serve as coefficients: the code's ShiftFFT has no prefilter
        code, cpos = x[3], x[4]
        return self._win(code), self.cl_code.resid(cpos), self.cl_code.shift.unit_mag(len(cpos))

    def F5(self, x):
        c, r, m = self._shift_args(x)
        return [x[0], x[1], x[2], self.cl_code.shift.curlySc(c, r, m)]

    def dF5(self, x, y, return_x=True):
        c, r, m = self._shift_args(x)
        y0 = [y[0], y[1], y[2], self.cl_code.shift.dcurlySc(c, r, m, self._win(y[3]), y[4])]
        return (self.F5(x), y0) if return_x else y0

    def d2F_dF5(self, x, y, z, w):
        c, r, m = self._shift_args(x)
        s = self.cl_code.shift
        # coefficients crossed, as in F3 (see ShiftFFT.d2curlySc)
        u = s.d2curlySc(c, r, m, self._win(z[3]), y[4], self._win(y[3]), z[4])
        if w[3] is not None:
            u = u + s.dcurlySc(c, r, m, self._win(w[3]), w[4])
        return [w[0], w[1], w[2], u]

    def gF5(self, x, y):
        c, r, m = self._shift_args(x)
        dw, gcpos = self.cl_code.shift.dcurlySadjc(c, r, m, y[3])
        return [y[0], y[1], y[2], self.cl_code.scatter(dw), gcpos]


class RecCoded(CodedLevels, Rec):
    """Holotomography with a code moved per angle, one distance.
    Variables (order of rho): obj, prb, pos, code, cpos."""

    _var_names  = Rec._var_names + ('code', 'cpos')
    _replicated = Rec._replicated + ('code',)

    def __init__(self, args):
        if args.ndist != 1:
            raise ValueError("RecCoded takes one distance (the code-sample "
                             "distance would change with z1)")
        super().__init__(args)

    # ---- Rec's sweeps at the one distance, x = [prb, proj, pos, code, cpos] ----

    def value_local(self, v):
        out = cp.zeros(1, dtype='float32')

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _value(self, out, proj, pos, cpos, data, mask, demag, cwin_offset, prb, code):
            self._distance(0, mask, demag)
            self.cl_code.select(cwin_offset)
            y = self.apply_F_from([prb[0], self._coeff(proj), pos, code[0], cpos], 1)
            out += self.F0(y, data)

        _value(self, out, v['proj'], v['pos'][0], v['cpos'][0], self.data[0],
               self.mask_1d[0], self.eff_demag[0], self.cwin_offset[0], v['prb'], v['code'])
        self._set_mask()
        return out[0]

    @timer
    def gradient_local(self, v, grads):
        grads['prb'][:] = 0
        grads['code'][:] = 0

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=5)
        def _grad(self, gproj, gpos, gcpos, gprb, gcode,
                  proj, pos, cpos, data, mask, demag, cwin_offset, prb, code):
            self._distance(0, mask, demag)
            self.cl_code.select(cwin_offset)
            y = self.gradient_chain([prb[0], self._coeff(proj), pos, code[0], cpos], data)
            gprb[0] += y[0].sum(0) * self.rho_sq['prb']
            gproj[:] = y[1] * self.rho_sq['obj']
            gpos[:] = y[2] * self.rho_sq['pos']
            gcode[0] += y[3] * self.rho_sq['code']
            gcpos[:] = y[4] * self.rho_sq['cpos']
            if self.shift_type == 'cubic':
                gproj[:] = self.cl_shift.coeff(gproj)

        _grad(self, grads['proj'], grads['pos'][0], grads['cpos'][0], grads['prb'], grads['code'],
              v['proj'], v['pos'][0], v['cpos'][0], self.data[0], self.mask_1d[0],
              self.eff_demag[0], self.cwin_offset[0], v['prb'], v['code'])
        self._set_mask()

    @timer
    def hessian3_local(self, v, g, e):
        out = cp.zeros(3, dtype='float32')

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _hess3(self, out, xproj, gproj, eproj, xpos, gpos, epos, xcpos, gcpos, ecpos,
                   data, mask, demag, cwin_offset, xprb, gprb, eprb, xcode, gcode, ecode):
            self._distance(0, mask, demag)
            self.cl_code.select(cwin_offset)
            out += self.hessian_sweep(
                [xprb[0], self._coeff(xproj), xpos, xcode[0], xcpos],
                [gprb[0], self._coeff(gproj), gpos, gcode[0], gcpos],
                [eprb[0], self._coeff(eproj), epos, ecode[0], ecpos], data)

        _hess3(self, out, v['proj'], g['proj'], e['proj'],
               v['pos'][0], g['pos'][0], e['pos'][0], v['cpos'][0], g['cpos'][0], e['cpos'][0],
               self.data[0], self.mask_1d[0], self.eff_demag[0], self.cwin_offset[0],
               v['prb'], g['prb'], e['prb'], v['code'], g['code'], e['code'])
        self._set_mask()
        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def intensity(self, v, out):
        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _fwd(self, out, proj, pos, cpos, mask, demag, cwin_offset, prb, code):
            self._distance(0, mask, demag)
            self.cl_code.select(cwin_offset)
            y = self.apply_F_from([prb[0], self._coeff(proj), pos, code[0], cpos], 1)
            out[:] = self._blur(reprod(y, y))

        _fwd(self, out[0], v['proj'], v['pos'][0], v['cpos'][0], self.mask_1d[0],
             self.eff_demag[0], self.cwin_offset[0], v['prb'], v['code'])
        self._set_mask()


class RecNFPCoded(CodedLevels, RecNFP):
    """Near-field ptychography with a moving code; rho[pos] = 0 keeps the
    sample fixed.  Variables (order of rho): proj, prb, pos, code, cpos."""

    _var_names  = RecNFP._var_names + ('code', 'cpos')
    _replicated = RecNFP._replicated + ('code',)

    # ---- RecNFP's sweeps, x = [prb, proj, pos, code, cpos] -----------------------

    def value_local(self, v):
        out = cp.zeros(1, dtype='float32')

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _value(self, out, pos, cpos, data, mask, cwin_offset, prb, proj, code):
            self._chunk(mask)
            self.cl_code.select(cwin_offset)
            y = self.apply_F_from([prb[0], self._proj_frames(proj, len(pos)), pos,
                                   code[0], cpos], 1)
            out += self.F0(y, data)

        _value(self, out, v['pos'][0], v['cpos'][0], self.data[0], self.mask_1d[0],
               self.cwin_offset[0], v['prb'], v['proj'], v['code'])
        self._set_mask()
        return out[0]

    @timer
    def gradient_local(self, v, grads):
        grads['prb'][:] = 0
        grads['proj'][:] = 0
        grads['code'][:] = 0

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=5)
        def _grad(self, gpos, gcpos, gprb, gproj, gcode,
                  pos, cpos, data, mask, cwin_offset, prb, proj, code):
            self._chunk(mask)
            self.cl_code.select(cwin_offset)
            y = self.gradient_chain([prb[0], self._proj_frames(proj, len(pos)), pos,
                                     code[0], cpos], data)
            gprb[0] += y[0].sum(0) * self.rho_sq['prb']
            gproj += y[1].sum(0) * self.rho_sq['proj']
            gpos[:] = y[2] * self.rho_sq['pos']
            gcode[0] += y[3] * self.rho_sq['code']
            gcpos[:] = y[4] * self.rho_sq['cpos']

        _grad(self, grads['pos'][0], grads['cpos'][0], grads['prb'], grads['proj'], grads['code'],
              v['pos'][0], v['cpos'][0], self.data[0], self.mask_1d[0], self.cwin_offset[0],
              v['prb'], v['proj'], v['code'])
        self._set_mask()
        if self.shift_type == 'cubic':
            grads['proj'][:] = self.cl_shift.coeff(grads['proj'])

    @timer
    def hessian3_local(self, v, g, e):
        out = cp.zeros(3, dtype='float32')

        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _hess3(self, out, xpos, gpos, epos, xcpos, gcpos, ecpos, data, mask, cwin_offset,
                   xprb, gprb, eprb, xproj, gproj, eproj, xcode, gcode, ecode):
            self._chunk(mask)
            self.cl_code.select(cwin_offset)
            n = len(xpos)
            out += self.hessian_sweep(
                [xprb[0], self._proj_frames(xproj, n), xpos, xcode[0], xcpos],
                [gprb[0], self._proj_frames(gproj, n), gpos, gcode[0], gcpos],
                [eprb[0], self._proj_frames(eproj, n), epos, ecode[0], ecpos], data)

        _hess3(self, out, v['pos'][0], g['pos'][0], e['pos'][0],
               v['cpos'][0], g['cpos'][0], e['cpos'][0], self.data[0], self.mask_1d[0],
               self.cwin_offset[0], v['prb'], g['prb'], e['prb'], v['proj'], g['proj'], e['proj'],
               v['code'], g['code'], e['code'])
        self._set_mask()
        h = out.get()
        return float(h[0]), float(h[1]), float(h[2])

    def intensity(self, v, out):
        @self.gpu_batch(axis_out=0, axis_inp=0, nout=1)
        def _fwd(self, out, pos, cpos, mask, cwin_offset, prb, proj, code):
            self._chunk(mask)
            self.cl_code.select(cwin_offset)
            y = self.apply_F_from([prb[0], self._proj_frames(proj, len(pos)), pos,
                                   code[0], cpos], 1)
            out[:] = self._blur(reprod(y, y))

        _fwd(self, out[0], v['pos'][0], v['cpos'][0], self.mask_1d[0], self.cwin_offset[0],
             v['prb'], v['proj'], v['code'])
        self._set_mask()
