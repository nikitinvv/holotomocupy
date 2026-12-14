# Laminography

`lamino_angle` (degrees) replaces the Radon transform in `Rec` (and so in
`RecCoded`) with the laminography operator of `holotomocupy.lamino`. The rest
of the model is unchanged. The angle is the tilt of the rotation axis away
from perpendicular to the beam; `0` (the default) keeps `Tomo`, which streams
the object from host memory and needs only chunk-sized GPU memory (and is the
only one with `tomo_method=dr1`). The lamino operator keeps the slab on the
GPU (see MPI and memory below).

```ini
lamino_angle=20        # config_step6.conf; needs tomo_method=init
```

## Operator

By the Fourier slice theorem, each projection's 2-D spectrum is a plane
through the object's 3-D spectrum, tilted by the laminography angle. With
`phi = 90 - lamino_angle` the angle between the rotation axis (z) and the
beam, detector frequency `(ku, kv)` at rotation angle `theta` sits at

    kz = kv sin(phi)
    kx = ku cos(theta) + kv cos(phi) sin(theta)
    ky = -ku sin(theta) + kv cos(phi) cos(theta)

`kz` depends on `kv` alone, so the 3-D USFFT splits into three passes:

| pass | what | shape |
|---|---|---|
| G1 | 1-D USFFT along z, per (y, x) column | (nz, ny, nx) -> (deth, ny, nx) |
| G2 | 2-D USFFT in (y, x), per detector row | -> (ntheta, deth, detw) |
| F2 | centred inverse 2-D FFT, per angle | -> projections |

Each USFFT works in three steps:
1. Divide by the Gaussian's transform.
2. Zero-pad and FFT.
3. Gather the non-Cartesian samples with a Gaussian of half-width `m` (4 at
   accuracy 1e-3, as in `Tomo`).

The adjoints are not the obvious scatters:
- **G1^H** is written as a gather over the samples whose stencil covers each
  cell. `kz` is monotone in the row index, so no atomics are needed.
- **G2^H** gives each CUDA block (one warp) one 32 x 32 tile of the padded
  spectrum and one detector row. The samples of one angle lie on a line, so
  the ones whose stencil meets the tile form an interval, found analytically.
  The lanes spread one sample's 81 taps at a time into the tile in shared
  memory, and the block writes its own tile: no sort, no index, no atomics.
  Occupancy limits this kernel. One warp per block with an unpadded tile was
  2.5x faster than four warps with bank-conflict padding.
- **Exactness:** sample frequencies are computed with round-to-nearest
  intrinsics, so the forward gathers and the adjoints choose the same
  stencils and `L^H` is the exact adjoint.

The conventions follow `Tomo` (`init`):
- rotation axis and detector centre at `(n-1)/2`;
- samples outside the spectrum square set to zero;
- the same `1/sqrt(n ntheta)` scale.

So the operator at 0 tilt reproduces `Tomo.R`, to the USFFT accuracy (`Rec`
uses `Tomo` itself there), and `Rec`'s `norm_const` and `rho` carry over.

## MPI and memory

Each pass needs a different axis whole, so the data moves between block
decompositions with three all-to-alls:

    obj z-slab -T1-> y-slab -G1-> -T2-> row-slab -G2-> -T3-> theta-slab -F2-> proj

The obj and projection partitions are `Rec`'s own, so `vars['obj']` and
`vars['proj']` are passed straight in. On one rank the transposes disappear.
Every send block of T2 and T3 is contiguous. The receiver keeps one block per
source rank, and G2 and F2 assemble them on the GPU.

The whole pipeline stays on the GPU. `obj` goes up once and the projections
come back once; the three passes and the transposes run on two GPU buffers per
rank, each the larger of its volume and projection slabs; no pinned host
transposition buffer is allocated (the tomography operator, `Tomo`, keeps
one). In `Rec` both are `cl_tomo`, picked by `lamino_angle`, with the same
`fwd(obj, proj)` / `adj(proj, obj)`. The transposes are NCCL send/recv between GPU buffers (NVLink in a
node, the NCCL network plugin across nodes). Ranks that share a GPU (NCCL
refuses them) move the same blocks through pinned host memory with MPI
instead; the startup log says which (`transport nccl | mpi-host`).

Memory per rank: the two buffers, `8 nzobj nobj max(nobj, ntheta) / P` bytes
each, plus about 2 GB of FFT scratch. If that does not fit, `Lamino` stops with
a `MemoryError` naming the size: use more ranks. There is no streaming
fallback. An earlier version streamed every pass through host memory; host
memory bandwidth capped it at 4-5x slower, so it was removed.

### Speed

Both operators at nz = ny = nx = deth = detw = n = 1024, ntheta = 1024,
lamino_angle 20. `Tomo` went through `Rec`'s path (`@gpu_batch` plus the
theta/z redistribution, then on the host; it is NCCL now). Seconds on A100s in
one node:

| | L | L^H | Tomo R | Tomo R^H |
|---|---|---|---|---|
| 1 GPU | 1.26 | 1.76 | 1.95 | 2.67 |
| 4 GPUs | 0.39 | 0.54 | 0.81 | 0.93 |

At 4 GPUs:
- each transpose takes 9 ms;
- obj H2D and the projections D2H take 0.09 and 0.13 s;
- the passes take G1 0.02/0.04, G2 0.11/0.24 and F2 0.01 s (forward/adjoint).

On Polaris (4 A100-40GB per node, Slingshot), lamino_angle 20, ntheta = n:

| n | ranks | buffers per GPU | L | L^H | one transpose | Tomo R | Tomo R^H |
|---|---|---|---|---|---|---|---|
| 2048 | 8 (2 nodes) | 17 GB | 3.01 | 3.72 | 0.58 | 4.74 | 3.84 |
| 2048 | 40 (10 nodes) | 3.3 GB | 0.92 | 1.10 | 0.22 | 1.11 | 0.91 |
| 4096 | 40 (10 nodes) | 25.8 GB | 7.47 | 9.49 | 1.78 | 10.2 | 6.6 |

Tomo at n = 4096 varied 2.6x between runs (26.6 / 20.6 s in another), so
treat it as noisy.

NCCL runs over the libfabric plugin with GPUDirect RDMA. Across nodes, the
transposes are bound by the network (each rank sends about its whole buffer
through its share of the node's NIC, ~7 GB/s per GPU), so they dominate at
large n: 5.3 of the 7.5 s of L at n = 4096. The NCCL settings (plugin, `NCCL_NET`, the
libfabric variables) are in `experimental/polaris_env.sh`; without them NCCL
falls back to sockets.

In `Rec` (holotomography, 4 distances, n 384, 720 angles, 4 GPUs), one BH
iteration without a checkpoint takes:

| Radon operator | s per iteration |
|---|---|
| `Tomo` | 2.08 |
| lamino 0° | 1.88 |
| lamino 20° | 1.89 |

Tomo and lamino 0° reach the same error, 1.011e-3, after 17 iterations.

## Limits

- The object is `nzobj x nobj x nobj` and the projections `nzobj x nobj`, as
  in holotomography. A thin slab still needs the full `nzobj`. `Lamino` itself
  takes separate `n0` and `deth`; `Rec` does not use that yet.
- No FBP. Start from zero or from an external `init_vol`. The demos'
  Paganin+FBP start is tomography-only.
- Laminography needs a full 360° scan.

## Tests

- `tests/unit/test_lamino.py`:
  - L against a direct evaluation of the Fourier-slice sum (30°, 60°, 90°);
  - against `Tomo.R` at 90°;
  - the adjoint, with a mask;
  - chunk-size independence;
  - `adj` leaving its input untouched.
- `tests/unit/test_mpi.py`:
  - distributed `Lamino` equal to the single-rank result, including a rank
    with no angles (NCCL when every rank has its own GPU, host MPI when they
    share one).
