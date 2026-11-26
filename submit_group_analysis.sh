#!/bin/bash
# Submit the group analysis: the prepare job first, then the per-band array once it succeeds.
set -euo pipefail
cd "$(dirname "$0")"
prepare_id=$(sbatch --parsable run_group_analysis_prepare.sh)
echo "Submitted prepare job $prepare_id"
sbatch --dependency=afterok:"$prepare_id" run_group_analysis_freqs_fband.sh
