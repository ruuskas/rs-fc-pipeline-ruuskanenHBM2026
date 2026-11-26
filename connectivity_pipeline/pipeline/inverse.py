"""Inverse solution."""

import os.path as op

import mne

from .filenames import FileNames
from .. import config
from ..utils import clear_directory


def compute_inverse_operator(filenames: FileNames, overwrite: bool = False):
    """Compute minimum norm inverse operator."""
    if overwrite:
        clear_directory(filenames.inv_dir)
    if not op.exists(filenames.inv):
        raw = mne.io.read_raw_fif(filenames.raw_mf)
        cov = mne.read_cov(filenames.cov)
        fwd = mne.read_forward_solution(filenames.fwd)
        with open(filenames.cov.replace('.fif', '_info_rank.txt'), 'r') as f:
            info_rank = int(f.read())
        with open(filenames.cov.replace('.fif', '_cov_rank.txt'), 'r') as f:
            cov_rank = int(f.read())
        data_info_rank = mne.compute_rank(raw, rank='info')['meg']
        data_info_rank = data_info_rank - len(mne.preprocessing.read_ica(filenames.ica).exclude)
        data_cov = mne.compute_raw_covariance(raw,
                                              rank=dict(meg=data_info_rank))
        data_rank = mne.compute_rank(data_cov, rank=None, info=raw.info)['meg']
        rank = min(cov_rank, info_rank, data_rank, data_info_rank)
        rank = dict(meg=rank)
        inv = mne.minimum_norm.make_inverse_operator(raw.info,
                                                     fwd,
                                                     cov,
                                                     loose=config.loose,
                                                     depth=config.depth,
                                                     rank=rank)
        mne.minimum_norm.write_inverse_operator(filenames.inv, inv)
        with open(op.join(filenames.output_dir, 'inverse_operator_rank.csv'),
                  'a') as f:
            f.write(f"{filenames.subject},{info_rank},{cov_rank},{data_info_rank},{data_rank},{rank['meg']}\n")
