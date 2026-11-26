"""Analyze confounds."""

import os.path as op

import mne
import numpy as np

from .filenames import FileNames
from ..utils import clear_directory


def analyze_confounds(filenames: FileNames, overwrite: bool = True):
    """Run confounds analysis."""
    if overwrite:
        clear_directory(filenames.confounds_dir)
    _compute_head_movement_metric(filenames)


def _compute_head_movement_metric(filenames: FileNames):
    """Compute the norm of the variances of the CHPI channels for a measurement."""
    if not op.exists(filenames.chpi_norm):
        raw = mne.io.read_raw_fif(filenames.raw_mf)
        chpi_channels = raw.get_data(picks=['chpi'])
        chpi_channels = chpi_channels[:, chpi_channels[0, :] > 0]
        chpi_variance = np.var(chpi_channels, axis=1)
        chpi_variance_norm = np.linalg.norm(chpi_variance)
        with open(filenames.chpi_norm, 'w') as f:
            f.write(f'{chpi_variance_norm}')
