#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --mem=8G
#SBATCH --output='/scratch/nbe/restmeg/data/code/camcan2bids_%j.out'

source ../.venv/bin/activate  # created with `uv sync` in the repository root

srun python3 camcan2bids.py