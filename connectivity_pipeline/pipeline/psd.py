"""Compute source power spectral density (PSD)."""

import mne
import numpy as np

from .. import config
from .filenames import FileNames
from ..utils import clear_directory, make_lookup_table
from .visualize import visualize_psd


def compute_source_psd(filenames: FileNames, visualize: bool = False,
                       overwrite: bool = False):
    """Compute source power spectral density for a subject."""
    if overwrite:
        clear_directory(filenames.psd_dir)
    try:
        print('Checking if PSD exists...')
        np.load(filenames.psd(mode=config.con_mode,
                n_cycles_str=config.n_cycles_str,
                parcellation=config.parcellation))
    except OSError:
        print('PSD not found. Computing PSD...')

        info = mne.io.read_info(filenames.raw_mf)
        label_ts = np.load(filenames.label_timecourse(config.src_mode,
                                                      config.parcellation))
        tfr = mne.time_frequency.tfr_array_morlet(label_ts,
                                                  info['sfreq'],
                                                  freqs=config.freqs,
                                                  n_cycles=config.n_cycles,
                                                  output='avg_power',
                                                  decim=config.decim,
                                                  n_jobs=config.n_jobs)
        psd = np.mean(tfr, axis=-1)
        psd_fname = filenames.psd(config.con_mode,
                                  config.n_cycles_str,
                                  config.parcellation)
        np.save(psd_fname, psd)

        if config.parc_viz:
            lookup_table = make_lookup_table(parc_from=config.parcellation,
                                             parc_to=config.parc_viz,
                                             subjects_dir=filenames.recon_dir)
            psd_viz = np.array([np.mean(psd[lookup], axis=0) for lookup in lookup_table])
            psd_viz_fname = filenames.psd(mode=config.con_mode,
                                          n_cycles_str=config.n_cycles_str,
                                          parcellation=config.parc_viz)
            np.save(psd_viz_fname, psd_viz)

    if visualize:
        psd = np.load(filenames.psd(mode=config.con_mode,
                                    n_cycles_str=config.n_cycles_str,
                                    parcellation=config.parcellation))
        # Plot the PSD averaged over parcels.
        visualize_psd(psd.mean(axis=0), config.freqs, filenames.psd_fig, filenames.subject)
