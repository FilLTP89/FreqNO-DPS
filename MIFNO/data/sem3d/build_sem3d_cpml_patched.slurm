#!/bin/bash
#SBATCH --job-name=build_cpml
#SBATCH --account=odr@cpu
#SBATCH --partition=compil
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
# (source: patched copy $WORK/build/SEM_src_cpml) SEM3D OpenACC build identical to $WORK/build/openacc/release-2025-rf except OPT_CPML=ON
# (convolutional PML: the classic PML of the default build blows up after ~6 s in some samples).
set -e
source $WORK/hkt/scripts/env-a100.sh
B=$WORK/build/openacc/release-2025-cpml-a100
mkdir -p $B && cd $B
cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="-tp zen2" -DCMAKE_CXX_FLAGS="-tp zen2" \
      -DCMAKE_Fortran_FLAGS="-tp zen2 -Minfo=accel -gpu=cc80,O2,lineinfo" \
      -DOPT_CPML=ON -DOPT_MPI=ON -DOPT_OPENACC=ON -DOPT_RF=ON -DOPT_VEC=32 \
      -DOPT_MAX_GLL=5 -DOPT_MIN_GLL_OPT=5 -DOPT_MAX_GLL_OPT=7 \
      $WORK/build/SEM_src_cpml > cmake.log 2>&1
make -j 16 > make.log 2>&1
ls -la SEM3D/sem3d.exe MESH/mesher randomField/randomField
