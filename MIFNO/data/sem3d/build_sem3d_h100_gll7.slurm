#!/bin/bash
#SBATCH --job-name=build_h100_gll7
#SBATCH --account=odr@cpu
#SBATCH --partition=compil
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# SEM3D OpenACC build for H100 (cc90) with GLL orders up to 7: as build_sem3d_h100.slurm except OPT_MAX_GLL.
set -e
source /lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/data/sem3d/env-h100.sh
B=$WORK/build/openacc/release-2025-rf-h100-gll7
mkdir -p $B && cd $B
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="-tp haswell" -DCMAKE_CXX_FLAGS="-tp haswell" \
      -DCMAKE_Fortran_FLAGS="-tp haswell -Minfo=accel -gpu=cc90,O2,lineinfo" \
      -DOPT_CPML=OFF -DOPT_MPI=ON -DOPT_OPENACC=ON -DOPT_RF=ON -DOPT_VEC=32 \
      -DOPT_MAX_GLL=7 -DOPT_MIN_GLL_OPT=5 -DOPT_MAX_GLL_OPT=7 \
      $WORK/SEM > cmake.log 2>&1
make -j 16 > make.log 2>&1
ls -la SEM3D/sem3d.exe MESH/mesher randomField/randomField
