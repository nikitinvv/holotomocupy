import os

# Detect system — /eagle is the ALCF Eagle filesystem (Polaris); /gpfs/jazzy is the
# ESRF visitor filesystem (id16a). Neither path exists on the local APS workstation.
_ON_POLARIS = os.path.exists('/eagle')
_ON_ESRF    = os.path.exists('/gpfs/jazzy/data/visitor/ls3231')

_ESRF_PREFIX = '/gpfs/jazzy/data/visitor/ls3231/id16a/viktor/AtomiumS2_coded'

# ── Processed data ─────────────────────────────────────────────────────────────
if _ON_POLARIS:
    DATA_ROOT = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/AtomiumS2_new'
elif _ON_ESRF:
    DATA_ROOT = f'{_ESRF_PREFIX}/AtomiumS2'
else:
    DATA_ROOT = '/data3/vnikitin/ca/AtomiumS2/'

WITH_CA      = f'{DATA_ROOT}/with_ca'
WITHOUT_CA   = f'{DATA_ROOT}/without_ca'
CONVENTIONAL = f'{DATA_ROOT}/conventional'
EXP_ROOT     = f'{DATA_ROOT}/experiments'

# ── Raw beamline data (read-only) ──────────────────────────────────────────────
if _ON_POLARIS:
    RAW_NFP_CA   = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/raw/code2um_nfp18x18_01'
    RAW_HT_CA    = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/raw/AtomiumS2_codedht_random_007nm'
    RAW_NFP_NOCA = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/raw/AtomiumS2_HT_007nm_NFP_1_'
    RAW_HT_NOCA  = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/raw/AtomiumS2_HT_007nm_1_'
    RAW_HT_CONV  = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/raw/AtomiumS2_HT_007nm_'
elif _ON_ESRF:
    RAW_NFP_CA   = f'{_ESRF_PREFIX}/raw/code2um_nfp18x18_01'
    RAW_HT_CA    = f'{_ESRF_PREFIX}/raw/AtomiumS2_codedht_random_007nm'
    RAW_NFP_NOCA = f'{_ESRF_PREFIX}/raw/AtomiumS2_HT_007nm_NFP_1_'
    RAW_HT_NOCA  = f'{_ESRF_PREFIX}/raw/AtomiumS2_HT_007nm_1_'
    RAW_HT_CONV  = f'{_ESRF_PREFIX}/raw/AtomiumS2_HT_007nm_'
else:
    RAW_NFP_CA   = '/data3/vnikitin/ca/SiemensLH/code2um_nfp18x18_01'
    RAW_HT_CA    = '/data3/vnikitin/ca/raw/AtomiumS2_codedht_random_007nm'
    RAW_NFP_NOCA = '/data3/vnikitin/ca/raw/AtomiumS2_HT_007nm_NFP_1_'
    RAW_HT_NOCA  = '/data3/vnikitin/ca/raw/AtomiumS2_HT_007nm_1_'
    RAW_HT_CONV  = '/data3/vnikitin/ca/raw/AtomiumS2_HT_007nm_'

# RAW_HT_CONV is both the base folder and a prefix:
#   Base folder (rhapp.mat, correct_correct3D.txt): f'{RAW_HT_CONV}/'
#   Per-distance folder k (k=0..ndist-1):           f'{RAW_HT_CONV}{k+1}_'
RAW_HT_CONV_SCAN = 'AtomiumS2_HT_007nm'  # base name for the output HDF5 file

# ── External files ─────────────────────────────────────────────────────────────
if _ON_POLARIS:
    CORRECTION_FILE = '/eagle/APS_IRI/vnikitin/AtomiumS2_coded/raw/correct_correct3D.txt'
elif _ON_ESRF:
    CORRECTION_FILE = f'{_ESRF_PREFIX}/raw/correct_correct3D.txt'
else:
    CORRECTION_FILE = '/data3/vnikitin/ca/raw/AtomiumS2_HT_007nm_/correct_correct3D.txt'

# Extra drift from poly_shifts/find_shifts.py, ADDED to /exchange/shifts_cor by
# rec_with_ca.py.  Three columns: theta_deg, vertical, horizontal -- the pair in
# shifts_cor's own [row, col] order, in UNBINNED object pixels, one row per scan
# angle.  rec_with_ca.py checks the angle column against /exchange/theta and
# refuses the file if it disagrees.
#
# None = no extra correction, which is the default and the previous behaviour.
# Point it at the correct3d_extra.txt of the run you want, e.g.
#   f'{EXP_ROOT}/with_ca/shifts/correct3d_extra.txt'
CORRECTION_EXTRA_FILE = None
