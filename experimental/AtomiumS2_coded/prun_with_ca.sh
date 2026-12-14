#!/bin/bash
#PBS -A 17445
#PBS -l select=10:system=polaris
#PBS -l place=scatter
#PBS -l filesystems=home:grand:eagle
#PBS -l walltime=1:00:00
#PBS -N holotomo_coded
#PBS -q debug-scaling
#PBS -j oe

# The rest is an example of how an MPI job might be set up
echo Working directory is $PBS_O_WORKDIR
cd $PBS_O_WORKDIR

echo Jobid: $PBS_JOBID
echo Running on host `hostname`
echo Running on nodes `cat $PBS_NODEFILE`

NNODES=`wc -l < $PBS_NODEFILE`
NRANKS=4           # Number of MPI ranks per node
NTHREADS=4
NDEPTH=8
export NTOTRANKS=$(( NNODES * NRANKS ))

echo "NUM_OF_NODES=${NNODES}  TOTAL_NUM_RANKS=${NTOTRANKS}  RANKS_PER_NODE=${NRANKS}"

#https://docs.alcf.anl.gov/polaris/data-science/python/
module use /soft/modulefiles;  module load conda; conda activate base
CONDA_NAME=$(echo ${CONDA_PREFIX} | tr '\/' '\t' | sed -E 's/mconda3|\/base//g' | awk '{print $NF}')
VENV_DIR="/home/vvnikitin/venvs/${CONDA_NAME}"
# mkdir -p "${VENV_DIR}"
# python -m venv "${VENV_DIR}" --system-site-packages
source "${VENV_DIR}/bin/activate"

export MATHDX_ROOT=/eagle/APS_IRI/vnikitin/nvidia/nvidia-mathdx-25.12.1-cuda12/nvidia/mathdx/25.12
mpiexec -n ${NTOTRANKS} --ppn ${NRANKS} --depth=${NDEPTH} --cpu-bind depth --env OMP_NUM_THREADS=${NTHREADS} ./set_affinity_gpu_polaris.sh python rec_with_ca.py \
        --bins 2,1,0 \
        --niters 1025,257,257 \
        --nchunk 16,8,2 \
        --angsub 1,1,1 \
        --ang_offset 0 \
        --rho 1.0,0.0075,0.16,0.015,0.02 \
        --rho_update_niter 16 \
        --lam_laplacian 8e-5,4e-5,0 \
        --correction_extra poly_shifts/correct3d_extra.txt \
        --path_out /eagle/APS_IRI/vnikitin/AtomiumS2_coded/AtomiumS2_new/experiments/with_ca 
        #--update_rho \