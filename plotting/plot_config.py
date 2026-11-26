"""Configuration shared by the figure scripts in this directory.

Importing this module puts the repository root on sys.path, so the scripts can
import connectivity_pipeline and the group analysis modules. Data locations and
analysis parameters come from group_config.py; everything defined here is
specific to the figures.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from group_config import (  # noqa: E402 (needs REPO_ROOT on sys.path)
    PREFIX, INPUT_DIR, DERIVATIVES_DIR, OUTPUT_DIR, RECON_DIR, AVERAGE_DIR, COGNITIVE_DIR, AGGREGATE_DIR,
    EXCLUDED_SUBJECTS_FNAME, N_CYCLES_STR, CON_DATA_FBAND, FREQS, TASK, SRC_MODE, CON_MODE, PARC, PARC_VIZ,
    AGE_MIN, AGE_MAX, AGE_DECADES, FBANDS, FMIN, FMAX, N_PERMUTATIONS, BACKEND,
)

############################################################
# Paths

BIDS_DIR = Path(PREFIX) / 'data' / 'camcan-bids'
SUBJECTS_DIR = Path(RECON_DIR)
AGGREGATE_PATH = Path(AGGREGATE_DIR)

FIGURE_ROOT = Path(PREFIX) / 'santeri' / 'figures'
FIGURE_DIR = FIGURE_ROOT / 'publication'  # Final figures and figure panels.
TMP_DIR = FIGURE_ROOT / 'tmp'  # Intermediate files used while building figures.

############################################################
# Appearance

STYLE_FILE = REPO_ROOT / 'plotting' / 'connectivitystyle.mplstyle'
CM = 1 / 2.54  # Inches per centimetre, for figure sizes given in cm.

############################################################
# Figure contents

# Frequency bands shown in the per-band figures (low-gamma and high-gamma are not plotted).
PLOT_FBANDS = ('delta', 'theta', 'alpha', 'beta', 'gamma')
FBAND_LIMITS = {fband: (fmin, fmax) for fband, fmin, fmax in zip(FBANDS, FMIN, FMAX)}

# Seed for the random horizontal jitter of integer ages in scatter plots.
JITTER_SEED = 0

# Participant used for the single-subject example panels in Figure 1.
EXAMPLE_SUBJECT = 'sub-CC120208'

# Connectivity method, band and node measure used in the force-matching figures (Figure 5).
FORCEMATCHING_METHOD = 'wpli'
FORCEMATCHING_FBAND = 'beta'
FORCEMATCHING_FMIN = 13.
FORCEMATCHING_FMAX = 30.
DEGREE_MODE = 'strength'
