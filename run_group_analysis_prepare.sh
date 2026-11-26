#!/bin/bash
#SBATCH --job-name=group_analysis_prepare
#SBATCH --time=30:00:00
#SBATCH --mem=30G
#SBATCH --output=/scratch/nbe/restmeg/santeri/slurm_logs/group_analysis_prepare-%j.out
#SBATCH --error=/scratch/nbe/restmeg/santeri/slurm_logs/group_analysis_prepare-%j.err

# Band-independent group analysis steps. Must finish before run_group_analysis_freqs_fband.sh starts;
# use submit_group_analysis.sh to submit both with the right dependency.

# The uv environment of this repository (created with `uv sync`); submit from the repository root.
source .venv/bin/activate

srun python group_analysis_freqs_fband.py prepare
