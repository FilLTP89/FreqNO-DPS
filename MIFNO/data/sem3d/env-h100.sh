# SEM3D GPU environment on the Jean Zay H100 partition (same versions as $WORK/hkt/scripts/env-a100.sh)
module purge
module load arch/h100
module load cuda/12.8.0
module load nvidia-compilers/25.11
module load openmpi/4.1.8-cuda
module load hdf5/1.14.5-mpi-cuda
module load fftw/3.3.10-mpi-cuda
module load cmake
