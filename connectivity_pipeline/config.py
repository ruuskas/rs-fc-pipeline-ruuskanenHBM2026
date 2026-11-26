"""Set the configuration parameters for the analysis."""

import os.path as op

import numpy as np


#########################################################
# Set error log file.
error_log_dir = '../error_logs'

#########################################################
# BIDS parameters.

task = 'rest'

sessions = None

runs = None

acq = None

proc = None

rec = None

space = None

# Analysis for other kinds than MEG is not yet supported.
kind = 'meg'

# Set to 'tsss' or 'sss' accordingly (used to define maxfiltered filenames).
mf_type = 'tsss'

############################################################
# Coregistration

# Directory of precomputed head-to-MRI transformations (<subject>-trans.fif). By default, the
# 'trans' folder of https://github.com/tbardouille/camcan_coreg (Bardouille & Bailey, 2019)
# cloned into the repository root. Set to None to use only transformations already in
# <output_dir>/analysis/<subject>/trans/<subject>-trans.fif.
coreg_trans_dir = op.join(op.dirname(op.dirname(op.abspath(__file__))), 'camcan_coreg', 'trans')

############################################################
# Source space parameters

spacing = 'ico4'

conductivity = [0.3]

lambda2 = 0.1111111111111111

mindist = 5

loose = 0.2

depth = 0.8

method = 'dSPM'

src_mode = 'mean_flip'

cov_method = 'empirical'  # note, 'empirical' was used for Ruuskanen et al. (2026)

############################################################
# PSD parameters

n_fft = 4096

overlap = 0.5

############################################################
# ICA parameters

ica_method = 'fastica'

ica_fmin = 1.

ica_fmax = 100.

ica_n_components = 0.95

ica_decim = None

ica_exclude = ('ecg', 'eog')  # Components to exclude, 'eog' and/or 'ecg'.

############################################################
# Rejection parameters

reject = dict(mag=10e-12, grad=10000e-13)  # Reject data segments based on max PTP amplitude

flat = dict(mag=5e-15, grad=1e-13)  # Reject data segments based on min PTP amplitude

############################################################
# Connectivity parameters

n_jobs = 4  # should not be larger than the number of available processors

epoch_dur = 30.

epoch_overlap = 0.

n_epochs = 10

fmin = (1.,)

fmax = (100.,)

freqs = np.geomspace(1, 100, 32)

n_cycles = 5

n_cycles_str = '5'

faverage = False

sm_times = 0

decim = 4

padding = 0.

con_fbands = ['broad']

con_methods = ['aec', 'wpli']  # ['wpli', 'ciplv', 'pli', 'plv', 'aec']

con_mode = 'cwt_morlet'

parcellation = 'aparc_sub_nimeg' #'Schaefer2018_400Parcels_7Networks_order'

parc_viz = 'aparc_nimeg'

# Proportion of edges to keep in the graph for degree calculation.
threshold_prop = 0.2
