#!/bin/bash
#SBATCH --job-name=build_gll7
#SBATCH --account=odr@cpu
#SBATCH --partition=compil
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# SEM3D OpenACC build for A100 (cc80) with GLL orders up to 7 (release-2025-rf allows at most 5).
# Same sources ($WORK/SEM, untouched) and options as release-2025-rf except OPT_MAX_GLL. Used as the fine-resolution
# reference of the rise-time pilot (ngll = 7 on the same 300 m mesh).
set -e
source $WORK/hkt/scripts/env-a100.sh
B=$WORK/build/openacc/release-2025-rf-gll7
mkdir -p $B && cd $B
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="-tp zen2" -DCMAKE_CXX_FLAGS="-tp zen2" \
      -DCMAKE_Fortran_FLAGS="-tp zen2 -Minfo=accel -gpu=cc80,O2,lineinfo" \
      -DOPT_CPML=OFF -DOPT_MPI=ON -DOPT_OPENACC=ON -DOPT_RF=ON -DOPT_VEC=32 \
      -DOPT_MAX_GLL=7 -DOPT_MIN_GLL_OPT=5 -DOPT_MAX_GLL_OPT=7 \
      $WORK/SEM > cmake.log 2>&1
make -j 16 > make.log 2>&1
ls -la SEM3D/sem3d.exe MESH/mesher randomField/randomField
