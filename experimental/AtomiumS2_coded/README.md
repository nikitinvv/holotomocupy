# AtomiumS2, coded aperture

Holotomography of AtomiumS2 (ID16A, 33.35 keV, 7200 angles, one distance) with
a coded aperture upstream of the sample, moved to a new random position at
every angle.

`rec_with_ca.py`, `config.py`, `prun_with_ca.sh`, `set_affinity_gpu_polaris.sh`
and `poly_shifts/correct3d_extra.txt` are the coded fork's
(`~/holotomo-coded-atomiums2`), with the driver moved onto
`holotomocupy.coded.RecCoded`. Coarse to fine in one job, as there:

```bash
qsub prun_with_ca.sh        # Polaris: bins 2,1,0, 1025/257/257 iterations
mpirun -np 4 ../../demo/bind.sh python rec_with_ca.py --bins 2 --niters 129 \
    --nchunk 16 --angsub 1 --rho 1.0,0.0075,0.16,0.015,0.02 --path_out <dir>
```

`config.py` picks the data root by machine (`/eagle`, the ESRF visitor tree, or
`/data3/vnikitin/ca/AtomiumS2/`).

## What changed from the fork

| fork | here | why |
|---|---|---|
| `--method CG_*/LBFGS_*`, `cl.CG()` / `cl.LBFGS()` | `cl.BH(writer)` | BH is the solver in this package |
| `--shift_type` | removed | the sample shift takes the package default (fft); the code shift is always windowed FFT |
| data `sqrt(pdata)` | intensity, `model='amplitude'` | the same misfit; the package takes intensities |
| `pos_code` | `cpos` | package name |
| `resume_NNNN.h5` | `bin{BIN}/checkpoints/checkpoint_NNNN.h5` + `code_NNNN.h5` | Writer's checkpoints |
| `--update_rho` → fork search | → `estimate_rho` (`rho_search`) | package search |
| `--init_pos` | dropped | needed the fork's resume-file attributes |
| obj_init pasted at `obj[:nz, :n, :n]` | centred in the `nobj` grid | see below |

**obj_init is centred.** `obj_init.npy` (s2e_paganin_init.ipynb) is the FBP of
Paganin projections shifted by -pos_obj, i.e. on the detector-sized grid with
the rotation axis at its centre. In the `n + n/4` object grid that centre is
the grid centre, not the corner. Measured at bin 2 (720 angles): starting
objective 9.48e-3 with a zero object, 9.10e-3 centred, 1.016e-2 in the corner.
Every flip or transpose of the volume is worse than the centred one, and
`+theta` is right: our Radon matches the fork's at `+theta` (correlation 0.954)
up to a 0.15-1.2 px angle-dependent rotation-centre difference.

**Not run here.** Only a 5-iteration bin-2 smoke test of an earlier driver
was run on this data, and with obj_init that test jumped from 7.8e-3 to 0.90
at iteration 1 before recovering (0.27 at iteration 4), while the zero-object
start descended (9.5e-3 to 2.4e-3). The object explains only ~4% of the
starting misfit, so the illumination (probe, code, code positions) dominates
the first steps; the fork's rho may want revisiting under BH, which has no
line search.

`z1_code = -17.75e-3` m is the fork's, set empirically for a sharp code; see
`docs/source/coded.md` for the geometry.
