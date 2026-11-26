#!/bin/bash
#SBATCH --job-name=group_analysis_freqs_fband
#SBATCH --time=30:00:00
#SBATCH --mem-per-cpu=30G
# The array range must be 0-(len(FBANDS)*len(METHODS)-1), see FBANDS and METHODS in group_config.py.
#SBATCH --array=0-13
#SBATCH --output=/scratch/nbe/restmeg/santeri/slurm_logs/group_analysis_freqs_fband-%A_%a.out
#SBATCH --error=/scratch/nbe/restmeg/santeri/slurm_logs/group_analysis_freqs_fband-%A_%a.err

# The uv environment of this repository (created with `uv sync`); submit from the repository root.
source .venv/bin/activate

echo "Running group analysis for task $SLURM_ARRAY_TASK_ID"
srun python group_analysis_freqs_fband.py band --task-id "$SLURM_ARRAY_TASK_ID"
