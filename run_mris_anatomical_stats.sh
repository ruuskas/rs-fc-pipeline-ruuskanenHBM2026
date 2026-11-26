#!/bin/bash
#SBATCH --job-name=mri_stats
#SBATCH --time=0:05:00
#SBATCH --mem=20G
#SBATCH --array=0-63
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/nbe/restmeg/santeri/slurm_logs/mri_stats-_%A_%a.out

ml purge
ml freesurfer/7.4.1

SUBJECTS_DIR="/m/nbe/scratch/restmeg/data/camcan-bids/derivatives/recon"

export SUBJECTS_DIR="$SUBJECTS_DIR"
cd "$SUBJECTS_DIR" || exit 1

subjects=(sub-CC*)
n_subjects=${#subjects[@]}

CHUNKSIZE=10
n=$SLURM_ARRAY_TASK_ID

indices=$(seq $((n*CHUNKSIZE)) $(((n+1)*CHUNKSIZE - 1)))

for i in $indices
do
  if [[ "$i" -ge "$n_subjects" ]]
  then
    exit 0
  else
    subj=${subjects[$i]}
    srun mris_anatomical_stats -a "$subj"/label/lh.aparc_nimeg.annot -t "$subj"/surf/lh.thickness \
     -f "$subj"/stats/lh.aparc_nimeg.stats "$subj" lh

    srun mris_anatomical_stats -a "$subj"/label/rh.aparc_nimeg.annot -t "$subj"/surf/rh.thickness \
     -f "$subj"/stats/rh.aparc_nimeg.stats "$subj" rh
  fi
done