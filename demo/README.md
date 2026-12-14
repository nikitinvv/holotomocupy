# demo — the pipeline end to end on synthetic data

Five reconstructions, entirely synthetic, each small enough to run on one GPU
in minutes. No beamline data, no mounted filesystems: the phantom and the probe
are built here, the data are simulated with the same forward model the solver
inverts, and the truth is kept so every number can be checked.

| | notebook (1 GPU) | script (N GPUs) | what it does |
|---|---|---|---|
| step 0 | [`01_nfp_probe.ipynb`](01_nfp_probe.ipynb) | [`01_nfp_probe.py`](01_nfp_probe.py) | probe retrieval by near-field ptychography from a Siemens star, `npos` scan positions |
| step 6 | [`02_holotomography.ipynb`](02_holotomography.ipynb) | [`02_holotomography.py`](02_holotomography.py) | holotomography of a 3-D phantom, 4 distances |
| coded NFP | [`03_coded_nfp.ipynb`](03_coded_nfp.ipynb) | [`03_coded_nfp.py`](03_coded_nfp.py) | a coded aperture moved over a fixed Siemens star: projection, probe, code and code positions |
| coded holo | [`04_coded_holo.ipynb`](04_coded_holo.ipynb) | [`04_coded_holo.py`](04_coded_holo.py) | holotomography, one distance, the code moved at every angle: object, probe, positions, code and code positions |
| coded holo-laminography | [`05_coded_hololamino.ipynb`](05_coded_hololamino.ipynb) | [`05_coded_hololamino.py`](05_coded_hololamino.py) | demo 4 with the rotation axis tilted (`lamino_angle`, 360° scan) and a flat chip (gates, four Cu layers, W vias): the laminography operator in place of the Radon transform |

```bash
jupyter lab                            # then open either notebook
./run.sh 01_nfp_probe.py               # 1 GPU
./run.sh 02_holotomography.py          # 1 GPU
./run_mpi.sh 4 02_holotomography.py    # 4 GPUs
./run.sh 02_holotomography.py --n 256 --ntheta 360 --niter 257
./run.sh 03_coded_nfp.py
./run_mpi.sh 4 04_coded_holo.py
./run_mpi.sh 4 05_coded_hololamino.py --lamino_angle 20
```

The notebooks and the scripts build the same data — both import
[`phantoms.py`](phantoms.py) — so a notebook is the readable version of the
script next to it and they can be compared directly.

## What is skipped, and why

A real run starts at raw detector frames and goes through `steps15.py`:
EDF→HDF5, outlier removal, shift bookkeeping, multi-distance back-projection,
Paganin+FBP. None of that applies here — there are no files to convert and no
shifts to look up, so the demo calls `gen_data` to produce the intensities
directly and starts the solver from zero. Everything downstream of that is the
production code path: `RecNFP` and `Rec` are the same classes
`experimental/*/step0.py` and `step6.py` use, with the same config fields,
and they write the same checkpoints, TIFFs and `conv.csv` into `demo_out/`.

## Measured

| run | GPU | `shift_type` | result |
|---|---|---|---|
| `01_nfp_probe.py` (n 512, 16 positions, 257 iters) | Quadro RTX 8000 | `cubic` | positions 0.951 → **0.031 px**, corr **0.961** |
| `01_nfp_probe.py`, flat fitted (`lam_prbfit = 1/npos`), rho `1,1,0.05` | A100 | `fft` | positions 0.951 → **0.102 px**, corr **0.988** (Paganin start), 24 s |
| `02_holotomography.py` (n 128, 180 angles, 4 distances, 100 iters) | Quadro RTX 8000 | `cubic` | positions 0.248 → **0.048 px**, object corr **0.978** |
| `02_holotomography.py`, rho `1,0.05,0.1` | **A100-40GB** | `fft` | positions 0.248 → **0.019 px**, object corr **0.979**, 50 s |
| `02_holotomography.py` | Quadro RTX 8000 | `fft` | **crashes** at iter ~26, see below |
| `03_coded_nfp.py` (n 512, 16 code positions, 1025 iters, intensity model), rho `1,2,0,2,0.1` | A100 | `fft` | code positions 0.238 → **0.012 px**, code error 14.3%, proj corr **0.943**, 1 min |
| `04_coded_holo.py` (n 256, 540 angles, 513 iters, intensity model), rho `1,0.25,0.05,0.25,0.025` | A100 | `fft` | sample positions 0.257 → **0.090 px**, code positions 0.244 → **0.028 px**, code error 12.3%, object corr **0.749** (per-slab means, script; zero start, one distance), 13 min |
| `05_coded_hololamino.py` (n 256, 360 angles over 360°, lamino_angle 30°, 513 iters, intensity model), rho `1,0.0625,0.05,0.0625,0.025` | A100 | `fft` | sample positions 0.259 → **0.116 px**, code positions 0.241 → **0.010 px**, code error 15.5%, object corr **0.783** over the chip slab, 8 min |

### `shift_type`: `fft` vs `cubic`

`ShiftFFT` is now a complete drop-in -- `Sback` / `coeff_back` / `curlySback`
exist, so the Paganin stitch no longer has to fall back to `Shift`, and the
chirp-z path (magnification != 1, which every multi-distance call takes) is
correct and tested (`tests/unit/test_shift_derivatives.py`,
`tests/shift/test_square_mag.py`).

Two things still argue for `cubic` here:

* **cost.** On the chirp-z path ShiftFFT is 7-30x slower than the B-spline
  gather and needs 8-16x the scratch, because every call runs ~3 FFTs per axis
  of a padded grid instead of one gather.
* **this GPU.** With four distances the chirp-z path dies on the Quadro RTX
  8000 in this box with `CUDA_ERROR_ILLEGAL_ADDRESS` inside
  `_chirpz_lastaxis`, at iteration ~26.  The same commit, same config, runs
  all 100 iterations clean on an A100-40GB and lands at 0.052 px, so the
  failure is the card, not the algorithm.

`SHIFT` at the top of [`02_holotomography.py`](02_holotomography.py) is the one
line to change.

Measured on NFP (single distance, so `m = 1` and no chirp-z):

| `shift_type` | Paganin start corr | final corr | final position error |
|---|---|---|---|
| `cubic` | 0.807 | **0.961** | **0.031 px** |
| `fft` | 0.345 | 0.511 | 0.103 px |

The `fft` number is the same with `--paganin 0`, so that cost is `fft` itself,
not the start.

The `pos abs error` the solver logs during BH is measured from the **starting
guess**, so it grows as the refinement works; the line printed at the end is
the distance to the truth, which is the one to read.

## The pieces

- [`phantoms.py`](phantoms.py) — `siemens_star`, `star_projection`,
  `phantom3d` (nested cube frames, rotated off-axis so no edge lines up with
  the grid, then low-passed) and `id16a_probe` (the measured probe from
  `../data/prb_id16a`, cropped and normalised), `coded_aperture` (random
  binary cells, softened edges, as a transmission).
- [`run.sh`](run.sh) / [`run_mpi.sh`](run_mpi.sh) — set `PYTHONPATH`, pick the
  env, keep the cuPy cache off `/tmp`. `DEMO_PYTHON` overrides the interpreter,
  `MPIRUN` the launcher.
- [`bind.sh`](bind.sh) — one GPU per rank, round-robin over the node.

### Coded aperture

Both coded demos use a 2048² cone-beam geometry (33.35 keV, the code upstream
of the focus) binned to `--n`, with the code's cell size and the position
ranges binned with it. They start from the code *design* with 70% of the true
phase, a flat probe, a zero object and code positions off by up to 0.5 px (no
Paganin start: with a code in the beam every frame has its own, unknown,
illumination). The NFP demo also fits the flat, the direct beam with no code
and no sample, at `lam_prbfit = 1/nframes`, the weight of one frame.

Code errors are measured over the part of the plane the windows read, after
the best complex scale (`prb * a`, `code / a` give the same data); position
errors after removing the common offset (a common code shift is a
translation of the code).

Each demo's default rho is the best of a sweep at its default size (times
and numbers in the table above are from the notebooks):

* NFP (`01`): rho[prb] in 0.5-8 and rho[pos] in 0.05-0.1. `1,1,0.05` gave the
  best positions at the same corr; rho[prb] 8 drops corr to 0.95.
* holotomography (`02`): rho[pos] 0.02 → 0.1 cut the position error from
  0.052 to 0.019 px. At 0.4 the positions diverge.
* coded NFP (`03`): rho[prb] = rho[code] in 1-4. `1,2,0,2,0.1` gave the best
  proj corr, 0.944, against 0.928 at 1 and 0.933 at 4.
* coded holotomography (`04`): one knob at a time around
  `1,0.25,0.05,0.25,0.05`. Only rho[cpos] mattered: corr 0.694 at 0.1, 0.721
  at 0.05, 0.727 at 0.025 and 0.0125 (per-slab means), and a collapse to 0.33
  at 0, where the code positions stay wrong. The sample positions improve
  little at any rho: one distance and a moving code leave them weakly
  determined.
* coded holo-laminography (`05`): from demo 4's rho, rho[prb] = rho[code]
  0.5 → 0.03 on an earlier smooth slab gave corr 0.734, 0.798, 0.848, 0.875
  and 0.866: 0.0625 is best. On the chip, 0.125, 0.0625 and 0.03 gave 0.715,
  0.737 and 0.700 (script metric), so 0.0625 stays. rho[cpos] and rho[pos]
  barely moved it.

All demos use the intensity misfit (`model=intensity`, the package default).
The coded sweeps above were run with the amplitude misfit; under intensity the
same rho stays best (03 at 513 iterations: rho[cpos] 0.05-0.2 within 0.002 in
proj corr, rho[prb] = rho[code] 1 and 4 at 0.927 and 0.889 against 0.931; 05:
rho[prb] = rho[code] 0.125 at 0.713 against 0.737), but it takes
about twice the iterations to reach the same result: 03 needs 1025 (513 gave
proj corr 0.931, code positions 0.017 px) and 05 needs 513 (257 gave corr 0.715,
code error 17.1%). 04 runs at n 256 with 540 angles (3x180, about the angular
Nyquist of a 384 object): per-slab corr 0.683, 0.749 and 0.793 at 257, 513 and
1025 iterations; rho[cpos] 0.05 gave the same 0.748 as 0.025.

See `docs/source/coded.md` for the model.

