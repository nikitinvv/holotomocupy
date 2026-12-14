# unit — is the installation sound, and are the operators right?

```bash
./run.sh                 # everything: 177 checks, ~2 min on one GPU
./run.sh operators       # one file
NP=4 ./run.sh mpi        # the MPI part on 4 ranks
```

No pytest, no new dependency: each file is a script that prints one `PASS` or
`FAIL` line per check and exits non-zero if any failed. The functions are
named `test_*` and use plain `assert`, so pytest collects them too if you have
it.

| file | checks |
|---|---|
| [`test_env.py`](test_env.py) | every import, a visible CUDA device, a kernel that compiles and runs, MPI, parallel HDF5, which FFT backend resolved |
| [`test_operators.py`](test_operators.py) | adjointness of `Tomo.fwd/adj` (both `nd`), `Shift.S/Sadj`, `ShiftFFT`, `Propagation.D/DT`, the PSF blur; `ShiftFFT` against `Shift`; `FBP(R u)` against `u` |
| [`test_derivatives.py`](test_derivatives.py) | Taylor tests on the data misfit `F0` alone — first derivative order 2, second order 3 — for both models with and without the blur; `<gF0, y> == dF0[y]`; Hessian symmetry and its sign at the solution |
| [`test_cascade.py`](test_cascade.py) | the levels above F0 — `F1` probe × propagate, `F2` exp(i psi), `F3` shift at a fixed demagnification — in composition: `<gF chain, y> == dF chain[y]` per variable, and dF, d2F against central differences |
| [`test_coded.py`](test_coded.py) | the coded aperture: `CodeWindow` vs the whole-plane shift, gather vs scatter, and `RecCoded` / `RecNFPCoded` gradient, Hessian and polarization through the production sweeps |
| [`test_mpi.py`](test_mpi.py) | `MPIClass.redist` both directions and round-trip, `Tomo` and `Lamino` on N ranks (NCCL) == 1 rank, the allreduce helpers, a parallel HDF5 write/read, one device per rank |

## What the tests are actually checking

**Adjointness.** `<A u, v> == <u, A* v>` for random `u`, `v`. It costs two
operator calls and catches a missing conjugate, a transposed index or a wrong
normalisation — none of which a forward-only check can see. Tolerance 1e-5
relative, which is what float32 FFTs and the NUFFT gather give.

**Taylor order, not residual size.** An exact first derivative makes the
linear model's residual fall as `h²`; an exact second derivative makes the
quadratic model's fall as `h³`. The measured log-log slope is the test, since
a wrong sign or a missing factor of 2 drops it to 1 while leaving any single
residual plausible. The amplitude model needs larger steps than the intensity
one — its misfit is ~20× smaller, so its `h³` term reaches float32 rounding
sooner.

**The cascade is tested in composition, not level by level.** `test_cascade.py`
calls the production per-chunk pieces (`apply_F_from`, `gradient_chain`,
`hessian_sweep`, `_distance`, `_coeff`), so what runs is the production chain; a
direction that moves only `prb`, only `obj` or only `pos` then names the level
that broke. `gF3` returns the un-prefiltered `Deltapsi`, so the caller applies
`cl_shift.coeff` once, as `gradient_local` does after the last distance.

**The cascade's derivatives are checked by central differences, not by a
Taylor-order fit.** In float32 the window between a pre-asymptotic top step
and rounding is about one octave of `h` on this nonlinear chain, so a fitted
slope passed or failed depending on the random seed (the old fit failed at
seeds 6-8). `(f(x+hy) - f(x-hy))/2h` and `(f(x+hy) + f(x-hy) - 2f)/h²` are
compared with dF and d2F at the best of five steps, to 1% plus the
`FLOOR/h` (`FLOOR/h²`) a difference quotient cannot resolve; seeds 5-12 all
pass with the worst case at 4% of its tolerance.

**Coded aperture.** `test_coded.py` checks `CodeWindow` against the
whole-plane FFT shift (exact at integer shifts, 1.6e-3 rms at subpixel ones on
a 32 px window), gather against scatter, and `RecCoded` / `RecNFPCoded`
through their production sweeps with nchunk below the frame count: gradient
and Hessian against central differences per variable, and B(g, e) by
polarization, which is where swapped shift coefficients would show.

**Residuals at float32 rounding are not failures.** Once a Taylor residual
reaches ~1e-7 of the objective it stops falling, and fitting a slope through
that flat tail reads as low order. `order()` drops those points and reports
`inf` when none are left, which the output marks as `(at float32 rounding)`.

**FBP is checked up to a constant.** The ramp filter removes the zero
frequency, so `FBP(R u)` matches `u` in shape (correlation > 0.999) but not in
offset. Comparing the raw fields would fail for a reason that is not a bug.

`HTC_PYTHON`, `MPIRUN`, `NP` and `HTC_SCRATCH` override the interpreter, the
launcher, the rank count and the scratch directory.
