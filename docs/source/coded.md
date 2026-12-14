# Coded aperture

A coded aperture (a random binary mask) sits between the focus and the sample
and is moved between frames. Its near-field speckle gives every frame a
different illumination, which is what lets a single distance carry the
information several distances would. `holotomocupy.coded` adds it to both
solvers:

| class | frames | variables (order of `rho`) |
|---|---|---|
| `RecCoded` | angles, one distance | obj, prb, pos, code, cpos |
| `RecNFPCoded` | scan positions | proj, prb, pos, code, cpos |

`RecNFPCoded` with `rho[pos] = 0` is the moving code over a fixed sample;
non-zero lets the sample move too.

## Forward model

    illum_t = D_c( prb * S_{cpos_t}(code) )
    d_t     = K | D( illum_t * exp(i S_{pos_t}(proj_t)) ) |^2

`prb` is the beam at the code plane. `D_c` propagates code to sample over

    z_c = z1 (z1 - z1_code) / z1_code

at the sample voxel: for a point source at the focus, Fresnel scaling turns
the cone-beam propagation over `z1 - z1_code` into a plane-wave one over `z_c`
on the sample-plane grid (the code's own pixels times `z1 / z1_code`). The code
therefore lives on the sample-plane grid, `ncode x ncode`, and `z1_code < 0` is
accepted as a number; AtomiumS2's `-17.75e-3` was set empirically. A second
code behind the sample (the 32-ID setup) is not supported.

As cascade levels, appended on top of F3 with `x = [prb, proj, pos, code, cpos]`:

    F5  [prb, proj, pos, code, cpos]  ->  [prb, proj, pos, W S_cpos(code)]
    F4  [prb, proj, pos, cs]          ->  [D_c(prb * cs), proj, pos]
    F3 ... F0                              unchanged

F4 is F1 with the code propagator and the illumination now per frame, so the
probe's gradient sums over frames there instead of in F1. Nothing else in the
cascade changed. Each coded solver writes its own sweeps over the frames
(`value_local`, `gradient_local`, `hessian3_local`, `intensity`), the parent's
at one distance with two more inputs: the code, shared and summed over chunks,
and `cpos`, per frame. Per chunk the sweep also selects the code windows at the
frozen window offsets `cwin_offset` (`cl_code.select`). The per-frame arrays (data, mask,
`cwin_offset`) and every variable except `proj` (`prb`, `pos`, `code`, `cpos`)
carry a leading distance axis, `[ndist, ntheta, ...]`, with ndist = 1 for NFP
and for the coded solvers, so NFP, holotomography and the coded solvers share
one layout.

## The windowed code shift

The code plane is several times the detector, but a frame reads only an
`nprb x nprb` patch of it. `CodeWindow` gathers each frame's own window of
`nprb + 2 pad` (pad = `code_pad_frac * nprb`, rounded to a cuFFT-fast size)
around the integer offset `off = round(cpos)`, so the integer part of the
shift is exact and free and only the residual `cpos - off` is interpolated by
the FFT shift. The window edge carries a raised-cosine taper against ringing.

This is an approximation of the whole-plane shift (measured 2e-6 at integer
shifts and 1.6e-3 rms at sub-pixel ones on a 32 px window, in
`tests/unit/test_coded.py`), but scatter is the exact adjoint of gather, so the
gradient and Hessian are those of the windowed operator and BH stays
consistent. `off` is frozen once per run (`precalc`, `gen_data`); if `cpos`
then drifts past `pad - nprb/16`, the windows are refrozen and CG restarts
from steepest descent, since the operator it was conjugating against moved.

The code shift is always the windowed FFT shift; the sample's `shift_type`
(`fft` or `cubic`) is independent of it. `lam_prbfit` fits the direct beam,
no code and no sample, `K|D D_c prb|^2`, since the probe is defined at the code
plane; `lam_prbfit = 1/ntheta` weighs it like one frame.
`RecCoded` takes one distance, since moving the sample along the beam would
change the code-sample distance as well.

## Config keys

| key | meaning |
|---|---|
| `z1_code` | focus to code, m |
| `ncode` | code plane size, px at the sample voxel; `ncode - nprb` even |
| `code_pad_frac` | window pad as a fraction of `nprb` (0.125); must exceed 1/16, the taper margin |

`vars['code']` (`1 x ncode x ncode`, complex) and `vars['cpos']` (`1 x frames
x 2`, [row, col] px) are set by the caller like the other variables; the
leading axis is the one distance, as for `prb` and `pos`. Each checkpoint step
also writes `code_NNNN.h5` (code and every rank's `cpos`, without that axis)
beside the checkpoint.

## Examples

* `demo/03_coded_nfp.{ipynb,py}` and `demo/04_coded_holo.{ipynb,py}`: synthetic,
  one GPU (notebooks) or more (scripts).
* `experimental/AtomiumS2_coded/`: the coded fork's ID16A AtomiumS2 driver
  (`rec_with_ca.py`, bins 2/1/0 in one job) moved onto `RecCoded`.
