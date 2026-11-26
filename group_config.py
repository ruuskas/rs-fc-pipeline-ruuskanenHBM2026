"""Configuration shared by the group analysis and its visualization.

Used by group_analysis_freqs_fband.py, visualize_group_analysis_freqs_fband.py
and (via plotting/plot_config.py) the figure scripts. Parameters shared with the
participant-level pipeline are taken from connectivity_pipeline/config.py.
"""

import datetime
import logging
import os.path as op

import numpy as np

from connectivity_pipeline import config

############################################################
# Paths

# The first existing location of the restmeg project directory is used.
_PREFIX_CANDIDATES = (
    '/u/12/ruuskas2/unix/restmeg',
    '/m/nbe/scratch/restmeg',
    '/scratch/nbe/restmeg',
    '/Volumes/scratch/nbe/restmeg',
)
PREFIX = next((p for p in _PREFIX_CANDIDATES if op.exists(p)), '/m/nbe/scratch/restmeg')

INPUT_DIR = f'{PREFIX}/data/camcan-bids/rawdata'
DERIVATIVES_DIR = f'{PREFIX}/data/camcan-bids/derivatives'
OUTPUT_DIR = f'{PREFIX}/data/camcan-bids/processed'
RECON_DIR = f'{PREFIX}/data/camcan-bids/derivatives/recon'
AVERAGE_DIR = f'{PREFIX}/data/camcan-bids/processed/averaged'
REPORT_DIR = f'{PREFIX}/data/camcan-bids/processed/reports'
FIGURES_DIR = f'{PREFIX}/data/camcan-bids/processed/figures'
COGNITIVE_DIR = '/m/nbe/scratch/megdwi/cc700-scored'

############################################################
# Parameters shared with the participant-level pipeline

N_CYCLES_STR = config.n_cycles_str
CON_DATA_FBAND = config.con_fbands[0]
FREQS = config.freqs
TASK = config.task
SRC_MODE = config.src_mode
CON_MODE = config.con_mode
PARC = config.parcellation
PARC_VIZ = config.parc_viz
if not PARC_VIZ:
    raise ValueError("The group analysis and figures need the coarse parcellation; set parc_viz in "
                     "connectivity_pipeline/config.py.")

# Aggregated group-level data and the list of excluded subjects.
AGGREGATE_DIR = op.join(OUTPUT_DIR, 'aggregated', f'{SRC_MODE}_{CON_MODE}_{N_CYCLES_STR}_{PARC_VIZ}')
EXCLUDED_SUBJECTS_FNAME = op.join(AVERAGE_DIR, f'{SRC_MODE}_{CON_MODE}_n_cycles_{N_CYCLES_STR}_excluded_subjects.csv')

############################################################
# Group analysis parameters

FBANDS = ['delta', 'theta', 'alpha', 'beta', 'low-gamma', 'gamma', 'high-gamma']
FMIN = (1., 4., 8., 13., 30., 40., 60.)
FMAX = (4., 8., 13., 30., 60., 90., 100.)
METHODS = ['wpli', 'aec']

# Age range of the analysed participants (inclusive), as in the paper.
AGE_MIN = 18
AGE_MAX = 87
# Lower bounds of the ten-year age cohorts: 18-27, ..., 78-87.
AGE_DECADES = np.arange(AGE_MIN, AGE_MAX, 10)

# Results older than this are treated as missing (pipeline did not finish).
PIPELINE_RUN_DATE = datetime.datetime(2024, 9, 25)

# Subjects whose connectivity matrices were judged artefactual on inspection.
ARTEFACTUAL_CONNECTIVITY_MATRICES = []

N_PERMUTATIONS = 1000
ALPHA = 0.05

############################################################
# Miscellaneous

BACKEND = 'pyvista'
LOGGING_LEVEL = logging.INFO
