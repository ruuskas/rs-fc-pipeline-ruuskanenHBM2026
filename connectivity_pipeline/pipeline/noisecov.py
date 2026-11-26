"""Noise covariance."""

import mne
import numpy as np

from ..utils import find_emptyroom
from ..utils import clear_directory
from .. import config


def compute_noise_covariance(filenames, subject, session=None, overwrite=False):
    if overwrite:
        clear_directory(filenames.cov_dir)
    try:
        cov = mne.read_cov(filenames.cov)
        print('Noise covariance matrix already exists')
    except OSError:
        print("Computing noise covariance...")
        er_fpath = find_emptyroom(filenames.bids_root,
                                  filenames.derivatives_dir,
                                  subject,
                                  session)
        if not er_fpath:
            raise ValueError('No empty room file found')
        raw = mne.io.read_raw_fif(er_fpath, preload=True)
        raw.filter(l_freq=config.ica_fmin,
                   h_freq=config.ica_fmax,
                   n_jobs=config.n_jobs)
        raw.notch_filter(freqs=np.arange(50, 251, 50), n_jobs=config.n_jobs)
        ica = mne.preprocessing.read_ica(filenames.ica)
        ica.apply(raw)
        info_rank = mne.compute_rank(raw, rank='info')['meg']
        info_rank = info_rank - len(ica.exclude)
        cov = mne.compute_raw_covariance(raw,
                                         reject=config.reject,
                                         flat=config.flat,
                                         n_jobs=config.n_jobs,
                                         rank=info_rank,
                                         method=config.cov_method)
        cov.save(filenames.cov)
        cov_rank = mne.compute_rank(cov, rank=None, info=raw.info)['meg']
        with open(filenames.cov.replace('.fif', '_info_rank.txt'), 'w') as f:
            f.write(str(info_rank))
        with open(filenames.cov.replace('.fif', '_cov_rank.txt'), 'w') as f:
            f.write(str(cov_rank))
        print("Noise covariance matrix saved.")