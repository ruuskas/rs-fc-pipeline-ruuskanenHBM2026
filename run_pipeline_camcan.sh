#!/bin/bash
#SBATCH --job-name=connectivity_pipeline
#SBATCH --time=5:00:00
#SBATCH --mem=30G
#SBATCH --array=0-624
#SBATCH --cpus-per-task=4
#SBATCH --output=/scratch/nbe/restmeg/santeri/slurm_logs/connectivity_pipeline-_%A_%a.out

INPUT_DIR=/scratch/nbe/restmeg/data/camcan-bids/rawdata
OUTPUT_DIR=/scratch/nbe/restmeg/data/camcan-bids/processed
RECON_DIR=/scratch/nbe/restmeg/data/camcan-bids/derivatives/recon
DERIVATIVES_DIR=/scratch/nbe/restmeg/data/camcan-bids/derivatives
PIPELINE_PATH=/scratch/nbe/restmeg/santeri/finidb-connectivity-pipeline

ml purge
source "$PIPELINE_PATH"/.venv/bin/activate  # created with `uv sync`

# Limit the minimum size of a disk-mapped array
export MNE_MEMMAP_MIN_SIZE=10M
# Set the MNE parallel cache location
export MNE_CACHE_DIR=/dev/shm

cd "$INPUT_DIR" || exit 1

subjects=(sub-CC*)
n_subjects=${#subjects[@]}

cd "$PIPELINE_PATH" || exit 1

CHUNKSIZE=1
n=$SLURM_ARRAY_TASK_ID

indices=$(seq $((n*CHUNKSIZE)) $(((n+1)*CHUNKSIZE - 1)))

for i in $indices
do
  if [[ "$i" -ge "$n_subjects" ]]
  then
    exit 0
  else
    subj=${subjects[$i]##*-}
    mkdir -p "$OUTPUT_DIR"/analysis/sub-"$subj"
    echo "Starting analysis for subject $subj."
    srun python -m connectivity_pipeline "$INPUT_DIR" "$OUTPUT_DIR" participant \
    --participant_label "$subj" --skip_bids_validator --derivatives_dir "$DERIVATIVES_DIR" \
    --recon_dir "$RECON_DIR" --overwrite > "$OUTPUT_DIR"/analysis/sub-"$subj"/pipeline_log_"$(date +%Y%m%d_%H%M%S)"_"$SLURM_ARRAY_JOB_ID"_"$n".log
  fi
done
