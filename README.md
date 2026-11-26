# Resting-state functional connectivity analysis pipeline for MEG data in BIDS format.

### Description

This repository contains a pipeline for estimating source-space functional connectivity from 
resting-state MEG data in BIDS format. The pipeline is implemented in Python, 
and it uses MNE-Python and FreeSurfer for source reconstruction.

The pipeline is designed to be run on a high-performance computing cluster, and it can be run in 
parallel for multiple participants. The pipeline here is customized for the Cam-CAN dataset 
(Taylor et al., NeuroImage 2017), which is publicly available upon request from the 
Cambridge Centre for Ageing and Neuroscience (Cam-CAN) website: 
https://camcan-archive.mrc-cbu.cam.ac.uk/dataaccess/.

The code in this repository can be used to reproduce the results of Ruuskanen et al., 
Human Brain Mapping 2026, and it can also be adapted for other datasets in BIDS format.

## Citation
If you use this code in your research, please cite the following paper:

Ruuskanen, S., et al. (2026). Frequency-Resolved Cortical Functional Connectivity Across the Adult Lifespan. Human Brain Mapping, 47(4), e70484. https://doi.org/10.1002/hbm.70484


### Installation

The following software is required:

- FreeSurfer
- [uv](https://docs.astral.sh/uv/)

Install the Python environment (Python 3.11 and the exact package versions in `uv.lock`) into
`.venv` in the repository root. It uses the versions reported in the paper: MNE-Python 1.6,
MNE-Connectivity 0.5 and statsmodels 0.14.5.

```
uv sync
```

Then either activate it (`source .venv/bin/activate`) or prefix commands with `uv run`, for
example `uv run python -m connectivity_pipeline ...`. The SLURM scripts activate `.venv`.

### Reproducing Ruuskanen et al. (2026)

The analysis has three stages: the participant-level pipeline (one job per participant), the
group-level analysis and the figures. The shell scripts are SLURM batch scripts written for the
Aalto Triton cluster (`ml` modules, `/scratch/nbe/restmeg/...` paths). Edit the paths, module
names and log directories in them for your system.

#### 0. Data and configuration

- **Cam-CAN data.** Request the resting-state MEG (raw and MaxFiltered), empty-room recordings,
  T1 images with FreeSurfer reconstructions, and the scored cognitive data (`cc700-scored`)
  from Cam-CAN. Convert the data to BIDS with `camcan2bids/camcan2bids.py` (edit the paths at
  the top of the script; `camcan2bids/camcan2bids.sh` submits it). This produces
  `rawdata/`, `derivatives/maxfilter/` and `derivatives/recon/`.
- **Parcellations.** The `parcellations/` directory contains the fsaverage annotations used
  in the paper: `aparc_sub_nimeg` (448 parcels, used for connectivity) and `aparc_nimeg`
  (90 parcels, used for the results). They are slightly modified versions of the `aparc_sub`
  parcellation (Khan et al., NeuroImage 2018), as described in the paper. Copy them to the
  FreeSurfer fsaverage label directory:

  ```
  cp parcellations/*.annot <bids_root>/derivatives/recon/fsaverage/label/
  ```

  The pipeline morphs them to each participant.
- **Coregistration.** Head-to-MRI transformations for Cam-CAN are available from
  https://github.com/tbardouille/camcan_coreg (Bardouille et al., NeuroImage 2019). The
  pipeline uses them by default. Clone the repository into the root of this repository:

  ```
  git clone https://github.com/tbardouille/camcan_coreg.git
  ```

  Some participants have no transformation there (9 of the 576 participants in the paper).
  The pipeline stops for these with an error. Create their transformations manually, for
  example with MNE's coregistration GUI:

  ```
  mne coreg -s sub-<label> -d <bids_root>/derivatives/recon \
      --fiff <bids_root>/derivatives/maxfilter/sub-<label>/meg/sub-<label>_task-rest_proc-tsss_meg.fif
  ```

  Save the result as `<bids_root>/processed/analysis/sub-<label>/trans/sub-<label>-trans.fif`,
  then rerun the participant. To read the precomputed transformations from a different
  location, set `coreg_trans_dir` in `connectivity_pipeline/config.py`.
- **Configuration.** The configuration is layered:
  - `connectivity_pipeline/config.py`: participant-level analysis parameters. These are the
    values used in the paper; leave them unchanged to reproduce it.
  - `group_config.py`: data locations (`_PREFIX_CANDIDATES` and the paths derived from it,
    and `COGNITIVE_DIR`), frequency bands, connectivity methods and statistics settings.
  - `plotting/plot_config.py`: figure output directories and figure-specific choices.

  Set the paths in `group_config.py` and `plotting/plot_config.py` to your data locations.

#### 1. Participant-level pipeline

For each participant, the pipeline runs ICA, the noise covariance (from the empty-room
recording), coregistration, epochs, the forward and inverse models, source connectivity (wPLI and AEC at 32
frequencies from 1 to 100 Hz), source power and the head-movement metric. To run one
participant:

```
python -m connectivity_pipeline <bids_root>/rawdata <bids_root>/processed participant \
    --participant_label CC110033 --skip_bids_validator \
    --derivatives_dir <bids_root>/derivatives --recon_dir <bids_root>/derivatives/recon --overwrite
```

To run all participants on a cluster, edit the paths in `run_pipeline_camcan.sh` and submit it
(`sbatch run_pipeline_camcan.sh`). It runs one participant per array task.

Failed participants write a traceback to `../error_logs`.

After the pipeline has finished, compute the cortical thickness of each `aparc_nimeg` parcel
with FreeSurfer (`run_mris_anatomical_stats.sh`). The group analysis reads these
`stats/?h.aparc_nimeg.stats` files.

#### 2. Group-level analysis

The group analysis runs in two stages:

```
python group_analysis_freqs_fband.py prepare           # once
python group_analysis_freqs_fband.py band beta wpli    # per frequency band and method
```

- **`prepare`** excludes participants with missing or invalid results, aggregates the data,
  averages the power over age cohorts and computes the correlation spectra.
- **`band`** runs the per-band analyses: correlations between edges and age/cognition,
  cohort-averaged connectivity and node strength, and parcel-level correlations. There are 7
  bands × 2 methods; `--task-id N` (0–13) selects the band and method from `group_config.py`.

On a cluster, `bash submit_group_analysis.sh` submits the prepare job and then the 14 band
jobs, which start once the prepare job has finished successfully.

All statistics use permutation tests (1000 permutations) with FDR correction. Participants
aged 18–87 are included. Results are written to `processed/averaged/` and
`processed/aggregated/`.

Then create the HTML reports and the thresholded connectivity matrices that Figure 2 uses:

```
python visualize_group_analysis_freqs_fband.py
```

#### 3. Figures

Run the figure scripts from the repository root, after steps 1 and 2:

```
python plotting/plot_fig1_age_histogram.py
python plotting/plot_fig1_elements.py
python plotting/plot_fig2a_empty_circle.py
python plotting/plot_fig2b_circles.py
python plotting/plot_fig2b_glass_brains.py
python plotting/plot_fig3_ns_scatter.py
python plotting/plot_fig4_power.py
python plotting/plot_fig4_graph_strength.py
python plotting/plot_fig5_forcematching.py
python plotting/plot_fig5bc_forcematching.py
```

- **Output.** Figures are written to `FIGURE_DIR` (set in `plotting/plot_config.py`). The
  brain and connectivity-circle figures need a display for 3D rendering (PyVista).
- **Method switch.** Some scripts select the connectivity method with a `method = ...`
  variable at the top (wPLI or AEC). Change it to produce the panels for the other method.
- **Outlier check.** `plotting/plot_fig5a_forcematching_outliers.py` repeats the
  force-matching correlations without outliers. `plot_fig5_forcematching.py` with
  `remove_outliers = True` plots that result.

### References

Ruuskanen, S., et al. (2026). Frequency-Resolved Cortical Functional Connectivity Across the Adult Lifespan. Human Brain Mapping, 47(4), e70484. https://doi.org/10.1002/hbm.70484

Bardouille, T., et al. (2019). Evidence for age-related changes in sensorimotor neuromagnetic responses during cued button pressing in a large open-access dataset. NeuroImage, 193, 25–34. https://doi.org/10.1016/j.neuroimage.2019.02.065

Khan, S., et al. (2018). Maturation trajectories of cortical resting-state networks depend on the mediating frequency band. NeuroImage, 174, 57–68. https://doi.org/10.1016/j.neuroimage.2018.02.018

Taylor, J. R., et al. (2017). The Cambridge Centre for Ageing and Neuroscience (Cam-CAN) data repository: Structural and functional MRI, MEG, and cognitive data from a cross-sectional adult lifespan sample. NeuroImage, 144, 262–269. https://doi.org/10.1016/J.NEUROIMAGE.2015.09.018
