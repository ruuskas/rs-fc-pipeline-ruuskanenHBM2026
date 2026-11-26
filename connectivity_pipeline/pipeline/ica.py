"""Independent Component Analysis artefact removal.

Adapted from Itälinna, V. (2021). Detecting mild traumatic brain injury from
MEG data using normative modelling and machine learning. Master's thesis. Aalto University.
"""

import os

import mne
from mne.preprocessing import (ICA, create_eog_epochs, create_ecg_epochs)
import numpy as np

from .. import config
from .filenames import FileNames
from ..utils import clear_directory


def compute_ica(filenames: FileNames, visualize: bool = False,
                overwrite: bool = False, task: str = 'rest', show: bool = False):
    """Compute Independent Components and apply artefact removal to data.

    :param filenames: FileNames object containing relevant paths.
    :param overwrite: (Optional) Overwrite existing results.
    :param task: (Optional) Task name. Default: 'rest'.
    :param show: (Optional) Show ICA analysis results mne.Report in browser.
    """
    # Clear directory if overwrite is set.
    if overwrite:
        clear_directory(filenames.ica_dir)

    # Read raw data and check if ICA results exist.
    raw = mne.io.read_raw_fif(filenames.raw_mf)
    try:
        ica = mne.preprocessing.read_ica(filenames.ica)
        print("Successfully loaded ICA from file.")
    except OSError:
        print("Computing ICA...")
        raw.load_data()
        ica = _fit_ica(raw,
                       fmin=config.ica_fmin,
                       fmax=config.ica_fmax,
                       n_components=config.ica_n_components,
                       method=config.ica_method,
                       decim=config.ica_decim,
                       reject=None,
                       flat=None)
        ecg_inds, ecg_scores, eog_inds, eog_scores = _get_excludes(ica, raw)
        print("ECG ICs:", ecg_inds)
        print("EOG ICs:", eog_inds)

        if ecg_inds is not None and len(ecg_inds) == 0:
            print("No ECG matches found!")
            with open(os.path.join(filenames.ica_dir, 'no_ecg_matches2.txt'), 'a+') as f:
                f.write(filenames.subject + ' ' + task + '\n')
        if eog_inds is not None and len(eog_inds) == 0:
            print("No EOG matches found!")
            with open(os.path.join(filenames.ica_dir, 'no_eog_matches2.txt'), 'a+') as f:
                f.write(filenames.subject + ' ' + task + '\n')

        n_max_ecg, n_max_eog = 2, 2

        if ecg_inds is not None and len(ecg_inds) > n_max_ecg:
            ecg_inds = ecg_inds[:n_max_ecg]
        if eog_inds is not None and len(eog_inds) > n_max_eog:
            eog_inds = eog_inds[:n_max_eog]

        if visualize:
            report_fname = os.path.join(filenames.ica_dir,
                                        f'{filenames.subject}-{task}-ica-report.html')
            figs, captions = _plot_ica_results(ica,
                                               raw,
                                               ecg_inds,
                                               ecg_scores,
                                               eog_inds,
                                               eog_scores,
                                               show=show)
            _create_report(filenames.subject,
                           task,
                           filenames.raw_mf,
                           report_fname,
                           figs,
                           captions)

        if 'ecg' in config.ica_exclude and 'eog' in config.ica_exclude:
            ica.exclude = ecg_inds + eog_inds
        elif 'ecg' in config.ica_exclude:
            ica.exclude = ecg_inds
        elif 'eog' in config.ica_exclude:
            ica.exclude = eog_inds

        ica.save(filenames.ica, overwrite=overwrite)

    if not os.path.exists(filenames.ica_recon_raw) or overwrite:
        raw.load_data()
        raw.filter(l_freq=config.ica_fmin, h_freq=config.ica_fmax, n_jobs=config.n_jobs)
        raw.notch_filter(freqs=np.arange(50, 251, 50), n_jobs=config.n_jobs)
        raw = ica.apply(raw, exclude=ica.exclude)
        raw.save(filenames.ica_recon_raw, overwrite=overwrite)


def _fit_ica(raw, fmin=1., fmax=40., tmin=0.0, tmax=None, n_components=0.95,
             method='fastica', max_iter=200, decim=None, reject=None, flat=None):
    """Filter data and fit the ICA model."""
    filt_raw = raw.copy()
    filt_raw.crop(tmin=tmin, tmax=tmax)
    filt_raw.filter(l_freq=fmin, h_freq=fmax, n_jobs=config.n_jobs)
    filt_raw.notch_filter(freqs=np.arange(50, 251, 50), n_jobs=config.n_jobs)

    ica = ICA(n_components=n_components, method=method, max_iter=max_iter, random_state=97)
    # pick only MEG channels
    picks = mne.pick_types(filt_raw.info, meg=True, eeg=False, eog=False,
                           stim=False, exclude='bads')
    ica.fit(filt_raw, picks=picks, decim=decim, reject=reject, flat=flat)
    return ica


def _get_excludes(ica, raw, ecg_method='ctps'):
    """Identify bad components by analyzing latent sources."""
    print("Looking for bad components by ECG..")
    ecg_inds, ecg_scores = ica.find_bads_ecg(raw, method=ecg_method)
    print("ECG IC:", ecg_inds)
    try:
        eog_inds, eog_scores = ica.find_bads_eog(raw)
    except RuntimeError as e:
        print('Error with EOG detection, msg: {}'.format(e))
        eog_inds, eog_scores = [], None
    return ecg_inds, ecg_scores, eog_inds, eog_scores


def _plot_ica_results(ica, raw, ecg_inds, ecg_scores, eog_inds, eog_scores,
                      t_offset=100., show=False):
    """Assess component selection and unmixing quality by visualization."""
    raw_crop = raw.copy()
    raw_crop = raw_crop.load_data().crop(tmin=t_offset)
    figs = []
    captions = []

    # ===== Plot scores ===== #
    title = 'ICA scores, %s'

    if ecg_scores is not None and len(ecg_scores) > 0:
        fig_ecg_scores = ica.plot_scores(ecg_scores,
                                         exclude=ecg_inds,
                                         title=title % 'ecg',
                                         labels='ecg',
                                         show=show)
        figs.append(fig_ecg_scores)
        captions.append('ICA component "ECG match" scores')

    if eog_scores is not None and len(eog_scores) > 0:
        fig_eog_scores = ica.plot_scores(eog_scores, exclude=eog_inds,
                                         title=title % 'eog',
                                         labels='eog',
                                         show=show)
        figs.append(fig_eog_scores)
        captions.append('ICA component "EOG match" scores')

    # ===== Plot sources ===== #
    title = 'Sources related to %s artifacts (red)'

    if ecg_scores is not None and len(ecg_scores) > 0:
        ecg_show_picks = np.abs(ecg_scores).argsort()[::-1][:5]
        for i in ecg_inds:
            if i not in ecg_show_picks:
                ecg_show_picks = np.insert(ecg_show_picks, 0, i)[:-1]
    else:
        ecg_show_picks = None
    ica.exclude = ecg_inds
    fig_ecg_sources = ica.plot_sources(raw_crop,
                                       picks=ecg_show_picks,
                                       title=title % 'ecg',
                                       show=show)
    figs.append(fig_ecg_sources)
    captions.append('ICs applied to raw data, with ECG matches highlighted')

    if eog_scores is not None and len(eog_scores) > 0:
        if np.array(eog_scores).ndim == 2:
            eog_scores = eog_scores[0]
        eog_show_picks = np.abs(eog_scores).argsort()[::-1][:5]
        for i in eog_inds:
            if i not in eog_show_picks:
                eog_show_picks = np.insert(eog_show_picks, 0, i)[:-1]
    else:
        eog_show_picks = None
    ica.exclude = eog_inds
    fig_eog_sources = ica.plot_sources(raw_crop,
                                       picks=eog_show_picks,
                                       title=title % 'eog',
                                       show=show)
    figs.append(fig_eog_sources)
    captions.append('ICs applied to raw data, with EOG matches highlighted')

    # ===== Plot components =====#
    components = ica.plot_components()
    figs.append(components)
    captions.append("ICA components")

    # ===== Plot overlay =====#
    fig_ecg_overlay = ica.plot_overlay(raw_crop, exclude=ecg_inds, show=show)
    figs.append(fig_ecg_overlay)
    captions.append('Overlay of the original signal against the signal with ECG ICs excluded')

    fig_eog_overlay = ica.plot_overlay(raw_crop, exclude=eog_inds, show=show)
    figs.append(fig_eog_overlay)
    captions.append('Overlay of the original signal against the signal with EOG ICs excluded')

    ecg_evoked = create_ecg_epochs(raw).average()
    ecg_evoked.apply_baseline(baseline=(None, -0.2))

    try:
        eog_evoked = create_eog_epochs(raw).average()
        eog_evoked.apply_baseline(baseline=(None, -0.2))
    except RuntimeError:
        eog_evoked = None

    # ===== Plot averaged ECG/EOG epochs ===== #
    ica.exclude = ecg_inds
    fig_ecg_evoked = ica.plot_sources(ecg_evoked, show=show)
    figs.append(fig_ecg_evoked)
    captions.append('ICs applied to the averaged ECG epochs, with ECG matches highlighted')

    if eog_evoked:
        ica.exclude = eog_inds
        fig_eog_evoked = ica.plot_sources(eog_evoked, show=show)
        figs.append(fig_eog_evoked)
        captions.append('ICs applied to the averaged EOG epochs, with EOG matches highlighted')

    return figs, captions


def _create_report(subj, task, raw_fname, report_fname, figs=None, captions=None):
    title = f'ICA results for subject {subj} ({task})'
    report = mne.Report(verbose=True, subject=subj, info_fname=raw_fname, title=title)
    for fig, caption in zip(figs, captions):
        report.add_figure(fig, caption)
    report.save(report_fname, open_browser=False, overwrite=True)
