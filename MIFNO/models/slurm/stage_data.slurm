#!/bin/bash
#SBATCH --job-name=hemews_stage
#SBATCH --account=odr@cpu
#SBATCH --partition=prepost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH --output=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/yuw/upz57sx/FreqNO-DPS/MIFNO/logs/slurm/%x_%j.out

# Copy HEMEWS3D from STORE (fsstor, slow from compute nodes) to SCRATCH once.
# Does nothing when the SCRATCH copy already holds as many files as the source.
set -euo pipefail
SRC=/lustre/fsstor/projects/rech/yuw/commun/HEMEWS3D
DST=${HEMEWS_SCRATCH:-$SCRATCH/HEMEWS3D}
mkdir -p "$DST"

for split in train val test; do
    d=HEMEWS3D_S32_Z32_T320_fmax5_rot0_${split}
    n_src=$(ls "$SRC/$d" | wc -l)
    n_dst=$( (ls "$DST/$d" 2>/dev/null || true) | wc -l)
    if [ "$n_src" -eq "$n_dst" ]; then
        echo "$d: already staged ($n_dst files)"
        continue
    fi
    echo "$d: staging $n_src files ($n_dst present)"
    # 8 parallel rsync streams over the file list
    mkdir -p "$DST/$d"
    (cd "$SRC/$d" && ls | xargs -P 8 -n 500 sh -c 'rsync -a --ignore-existing "$@" '"$DST/$d/"' ' _)
    n_dst=$(ls "$DST/$d" | wc -l)
    [ "$n_src" -eq "$n_dst" ] || { echo "$d: incomplete copy ($n_dst/$n_src)"; exit 1; }
    echo "$d: done"
done
du -sh "$DST"
