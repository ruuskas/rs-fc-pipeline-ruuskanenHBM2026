"""Group level connectivity analysis.

Compute averaged connectivity estimates and degree maps over the age cohorts
of the Cam-CAN dataset and create HTML reports.

This script should be used if connectivity was computed at individual
frequencies.
"""

import argparse
import logging
import os
import os.path as op
import sys
import time
from typing import List, Union, Tuple, Iterable
import traceback

from bids import BIDSLayout
import mne
from mne import SourceEstimate
import numpy as np
from numpy import ndarray
import pandas as pd
from statsmodels.stats import multitest
import xarray as xr

from connectivity_pipeline.pipeline.filenames import FileNames
from connectivity_pipeline.pipeline.pipeline_error import PipelineResultsError
from pearsonr_permutation_test import pearsonr_permutation_test
from group_config import (INPUT_DIR, DERIVATIVES_DIR, OUTPUT_DIR, RECON_DIR, AVERAGE_DIR, COGNITIVE_DIR,
                          AGGREGATE_DIR, EXCLUDED_SUBJECTS_FNAME, N_CYCLES_STR, CON_DATA_FBAND, FREQS, SRC_MODE,
                          CON_MODE, PARC_VIZ, FBANDS, FMIN, FMAX, METHODS, AGE_MIN, AGE_MAX, AGE_DECADES,
                          PIPELINE_RUN_DATE,
                          ARTEFACTUAL_CONNECTIVITY_MATRICES, N_PERMUTATIONS, LOGGING_LEVEL)


logging.basicConfig(level=LOGGING_LEVEL)


def load_subjects(age_min: int = AGE_MIN, age_max: int = AGE_MAX, exclude_subjects: list = ()) -> (List[str], List[int]):
    """Load all subjects that belong to the given age cohort."""
    participants_fname = op.join(INPUT_DIR, 'participants.tsv')
    participants = pd.read_csv(participants_fname, sep='\t')
    participants = participants[(participants['age'] >= age_min) & (participants['age'] <= age_max) &
                                ~(participants['participant_id'].isin(exclude_subjects))]
    subjects = participants['participant_id'].to_numpy(dtype=str)
    ages = participants['age'].to_numpy(dtype=int)
    return subjects, ages


def average_connectivity(subjects: List[str], filenames_list: List[FileNames], method: str, parc: str,
                         fband: str, fmin: float, fmax: float) -> (ndarray, List[str]):
    """Average connectivity matrices across subjects."""
    cons, subjects_con = [], []
    for subject, filenames in zip(subjects, filenames_list):
        freq_mask = (FREQS >= fmin) & (FREQS <= fmax)
        filename = filenames.connectivity('matrix', method, CON_MODE, CON_DATA_FBAND, FREQS[0], FREQS[-1], N_CYCLES_STR,
                                          parc, src_mode=SRC_MODE)
        try:
            cons.append(np.load(filename)[:, :, freq_mask].mean(axis=-1))
            if subject not in subjects_con:
                subjects_con.append(subject)
        except OSError:
            raise PipelineResultsError(f"No connectivity matrix found for subject {subject} at {filename}.")
    avg_con = np.mean(cons, axis=0)
    return avg_con, subjects_con


def average_degree(subjects: List[str], filenames_list: List[FileNames], method: str, parc: str, fband: str,
                   fmin: float, fmax: float, kind: str = 'degree') -> (SourceEstimate, List[str]):
    """Average degree maps across subjects."""
    degrees, subjects_degrees = [], []
    for subject, filenames in zip(subjects, filenames_list):
        freq_mask = (FREQS >= fmin) & (FREQS <= fmax)
        filename = filenames.connectivity(kind, method, CON_MODE, CON_DATA_FBAND, FREQS[0], FREQS[-1], N_CYCLES_STR,
                                          parc, fsaverage=True, src_mode=SRC_MODE)
        try:
            degrees.append(np.load(filename)[:, freq_mask].mean(axis=-1))
            if subject not in subjects_degrees:
                subjects_degrees.append(subject)
        except OSError:
            raise PipelineResultsError(f"No degree map found for subject {subject} at {filename}.")
    avg_degree = np.mean(degrees, axis=0)
    return avg_degree, subjects_degrees


def average_psd(subjects: List[str], filenames_list: List[FileNames]) -> (SourceEstimate, List[str]):
    """Average PSD source estimates across subjects."""
    subjects_psd = []
    psds = []
    for subject, filenames in zip(subjects, filenames_list):
        try:
            psds.append(get_psd(filenames))
            subjects_psd.append(subject)
        except ValueError:
            raise PipelineResultsError(f"An issue with PSD for subject {subject} at "
                                       f"{filenames.psd(CON_MODE, N_CYCLES_STR, PARC_VIZ)} occurred. "
                                       f"Traceback: {traceback.format_exc()}")
    avg_psd = np.mean(psds, axis=0)
    return avg_psd, subjects_psd


def get_degree_stc(filenames: FileNames, fband: str, fmin, fmax, method: str, parc: str,
                   strength: bool = False) -> Union[SourceEstimate, None]:
    """Find a degree or strength SourceEstimate for a subject."""
    freq_mask = (FREQS >= fmin) & (FREQS <= fmax)
    if strength:
        filename = filenames.connectivity('strength', method, CON_MODE, CON_DATA_FBAND, FREQS[0], FREQS[-1],
                                          N_CYCLES_STR,
                                          parc, fsaverage=True, src_mode=SRC_MODE)
    else:
        filename = filenames.connectivity('degree', method, CON_MODE, CON_DATA_FBAND, FREQS[0], FREQS[-1], N_CYCLES_STR,
                                          parc, fsaverage=True, src_mode=SRC_MODE)
    try:
        degrees = np.load(filename)
    except OSError:
        raise PipelineResultsError(f"No degree file found at {filename}.")
    return degrees[:, freq_mask].mean(axis=-1)


def get_psd(filenames: FileNames, fmin=None, fmax=None) -> Union[SourceEstimate, None]:
    """Find a PSD source estimate."""
    try:
        psd = np.load(filenames.psd(CON_MODE, N_CYCLES_STR, PARC_VIZ))
    except OSError:
        raise PipelineResultsError(f"No PSD SourceEstimate found at {filenames.psd(CON_MODE, N_CYCLES_STR, PARC_VIZ)}.")
    if fmin is not None and fmax is not None:
        freq_mask = (FREQS >= fmin) & (FREQS <= fmax)
        psd = psd[:, freq_mask].mean(axis=-1)
    return psd


def get_interhemispheric_connectivity(filenames: FileNames, method: str, fband: str, fmin: float, fmax: float,
                                      parc: str) -> Union[float, ndarray]:
    """Compute the interhemispheric connectivity from a connectivity matrix."""
    freq_mask = (FREQS >= fmin) & (FREQS <= fmax)
    fname = filenames.connectivity('matrix', method, CON_MODE, CON_DATA_FBAND, np.min(FREQS), np.max(FREQS),
                                   N_CYCLES_STR, parc, fsaverage=True, src_mode=SRC_MODE)
    try:
        con = np.load(fname)
        if np.isnan(con).any():
            raise PipelineResultsError(f'Connectivity matrix {fname} contains NaNs.')
        if np.isinf(con).any():
            raise PipelineResultsError(f'Connectivity matrix {fname} contains Infs.')
        hemi_split = con.shape[0] // 2
        return np.mean(con[hemi_split:, :hemi_split, freq_mask])
    except OSError:
        raise PipelineResultsError(f"No connectivity matrix found at {fname}.")


def get_connectivity_fband(filenames: FileNames, method: str, fband: str, fmin: float, fmax: float,
                           parc: str) -> ndarray:
    """Find the average connectivity score for a participant within a frequency band."""
    freq_mask = (FREQS >= fmin) & (FREQS <= fmax)
    fname = filenames.connectivity('matrix',
                                   method,
                                   CON_MODE,
                                   CON_DATA_FBAND,
                                   FREQS[0],
                                   FREQS[-1],
                                   N_CYCLES_STR,
                                   parc,
                                   fsaverage=True,
                                   src_mode=SRC_MODE)
    con = np.load(fname)[:, :, freq_mask].mean(axis=-1)

    if np.isnan(con).any():
        raise PipelineResultsError(f'Connectivity matrix at {fname} contains NaNs')
    if np.isinf(con).any():
        raise PipelineResultsError(f'Connectivity matrix at {fname} contains Infs')
    return con


def get_connectivity_indices(indices: Tuple[ndarray], filenames: FileNames, method: str, fband: str, fmin: float,
                             fmax: float, parc: str) -> ndarray:
    """Find the average connectivity score for a participant within a frequency band at specific indices."""
    con = get_connectivity_fband(filenames, method, fband, fmin, fmax, parc)
    return con[indices]


def get_anatomical_stats(filenames: FileNames, stat: str):
    """Read cortical thickness from FreeSurfer stats file."""
    lh_stats_fn = op.join(filenames.recon_dir, filenames.subject, 'stats', f'lh.{PARC_VIZ}.stats')
    rh_stats_fn = op.join(filenames.recon_dir, filenames.subject, 'stats', f'rh.{PARC_VIZ}.stats')
    try:
        columns = pd.read_table(lh_stats_fn, sep=r"\s+", header=59, engine='python').columns[2:]
        lh_stats = pd.read_csv(lh_stats_fn, sep=r"\s+", header=None, skiprows=60, names=columns, engine='python')
        rh_stats = pd.read_csv(rh_stats_fn, sep=r"\s+", header=None, skiprows=60, names=columns, engine='python')
        return np.concatenate((lh_stats[stat], rh_stats[stat]))
    except OSError:
        raise PipelineResultsError(f"An error occurred while loading anatomical stats file {lh_stats_fn}.")


def get_cognitive_score(subject: str, score: str) -> float:
    """Read cognitive scores from CamCAN summary files."""
    if score == 'benton':
        fname = op.join(COGNITIVE_DIR, 'BentonFaces', 'release001', 'summary', 'BentonFaces_summary.txt')
    elif score == 'cattell':
        fname = op.join(COGNITIVE_DIR, 'Cattell', 'release001', 'summary', 'Cattell_summary.txt')
    elif score == 'vstm':
        fname = op.join(COGNITIVE_DIR, 'VSTMcolour', 'release001', 'summary', 'VSTMcolour_summary.txt')
    elif score == 'rtsimple':
        fname = op.join(COGNITIVE_DIR, 'RTsimple', 'release001', 'summary', 'RTsimple_summary.txt')
    elif score == 'rtchoice':
        fname = op.join(COGNITIVE_DIR, 'RTchoice', 'release001', 'summary', 'RTchoice_summary.txt')
    elif score == 'motor':
        fname = op.join(COGNITIVE_DIR, 'MotorLearning', 'release001', 'summary', 'MotorLearning_summary.txt')
    elif score == 'force':
        fname = op.join(COGNITIVE_DIR, 'ForceMatching', 'release001', 'summary', 'ForceMatching_summary.txt')
    else:
        raise ValueError(f"Invalid score {score} specified.")

    df = pd.read_table(fname, sep="\t", header=8, index_col=0)
    subj_id = subject.split('-')[1]

    try:
        if score in ['benton', 'cattell']:
            score = float(df.loc[subj_id, 'TotalScore'])
        elif score == 'vstm':
            score = np.mean([float(df.loc[subj_id, f'Prcsn_ss{run}']) for run in range(1, 5)])
        elif score in ['rtsimple']:
            score = float(df.loc[subj_id, 'RTmean'])
        elif score in ['rtchoice']:
            score = float(df.loc[subj_id, 'RTmean_all'])
        elif score == 'motor':
            score = float(df.loc[subj_id, 'LateExposureTrajectoryErrorMean'])
        elif score == 'force':
            score = float(df.loc[subj_id, 'FingerOverCompensationMean'])
        else:
            raise ValueError(f"Invalid score {score} specified.")
    except KeyError:
        logging.warning(f"Did not find {score} score for subject {subject}, returning NaN")
        return np.nan

    return score


def average_connectivity_and_degree_over_cohorts(layout: BIDSLayout, method: str, fband: str, fmin: float, fmax: float,
                                                 strength: bool = False,
                                                 exclude_subjects: list = ()):
    """Average connectivity and degree/strength and save the results."""
    logging.info(f"Generating averaged results for {fband} band, {PARC_VIZ} parcellation, {method} method ...")
    start_time = time.time()
    age_cohorts = []
    age_cohort_subjects = []

    mode = 'strength' if strength else 'degree'
    avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-connectivity-measures',
                      f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{mode}')
    os.makedirs(avg_dir, exist_ok=True)

    for age_min in AGE_DECADES:
        age_max = age_min + 9
        logging.info(f"Processing age group {age_min}-{age_max} ...")
        subjects, _ = load_subjects(age_min, age_max, exclude_subjects=exclude_subjects)
        subjects.sort()
        age_cohorts.append((age_min, age_max))

        filenames_list = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                    subject.split('-')[-1], layout=layout) for subject in subjects]

        averaged_connectivity, subjects_con = average_connectivity(subjects, filenames_list, method,
                                                                   f'{PARC_VIZ}_averaged',
                                                                   fband, fmin, fmax)
        averaged_degree, subjects_degree = average_degree(subjects, filenames_list, method, PARC_VIZ, fband, fmin, fmax,
                                                          kind=mode)

        if subjects_degree != subjects_con:
            raise RuntimeError("Missing connectivity matrix or degree map, subject lists not equal.")
        age_cohort_subjects.append(subjects_con)

        averaged_connectivity_fname = op.join(
            avg_dir,
            f'connectivity-matrix_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_averaged_age_{age_min}-{age_max}.npy')
        np.save(averaged_connectivity_fname, averaged_connectivity)

        averaged_degree_fname = op.join(avg_dir,
                                        f'{mode}-map_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_age_{age_min}-{age_max}')
        np.save(averaged_degree_fname, averaged_degree)

    logging.info(f"Results generated in {time.time() - start_time:.1f} seconds.")


def average_psd_over_cohorts(layout: BIDSLayout, fbands: Iterable[str], fmins: Iterable[float], fmaxs: Iterable[float],
                             exclude_subjects: list = ()):
    """Average power spectral density over cohorts and save the results."""
    logging.info(f"Generating averaged results for PSD ...")
    start_time = time.time()
    age_cohorts = []
    age_cohort_subjects = []

    for age_min in AGE_DECADES:
        age_max = age_min + 9
        logging.info(f"Processing age group {age_min}-{age_max} ...")
        subjects, _ = load_subjects(age_min, age_max, exclude_subjects=exclude_subjects)
        subjects.sort()
        age_cohorts.append((age_min, age_max))

        filenames_list = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                    subject.split('-')[-1], layout=layout) for subject in subjects]

        averaged_psd, subjects_psd = average_psd(subjects, filenames_list)
        age_cohort_subjects.append(subjects_psd)

        avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-power', f'{SRC_MODE}')
        os.makedirs(avg_dir, exist_ok=True)
        averaged_psd_fname = op.join(
            avg_dir, f'avg_power_{SRC_MODE}_{PARC_VIZ}_age_{age_min}-{age_max}')
        np.save(averaged_psd_fname, averaged_psd)

        for fband, fmin, fmax in zip(fbands, fmins, fmaxs):
            avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-power', f'{SRC_MODE}', f'{fband}_band')
            os.makedirs(avg_dir, exist_ok=True)
            averaged_psd_fname = op.join(
                avg_dir, f'avg_power_{SRC_MODE}_{fband}_{PARC_VIZ}_age_{age_min}-{age_max}')
            np.save(averaged_psd_fname, averaged_psd[:, (FREQS >= fmin) &
                                                        (FREQS <= fmax)])

    logging.info(f"Results generated in {time.time() - start_time:.1f} seconds.")


def regression_analysis(layout: BIDSLayout, method: str, fband: str, fmin: float, fmax: float,
                        strength: bool = False, exclude_subjects: list = ()):
    """Run regression analysis on key metrics."""
    logging.info(f"Running regression analysis for {method}, {fband} band ...")
    start_time = time.time()

    mode = 'strength' if strength else 'degree'
    reg_dir = op.join(AVERAGE_DIR, 'regression-analysis',
                      f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{mode}')
    os.makedirs(reg_dir, exist_ok=True)

    subjects, ages = load_subjects(exclude_subjects=exclude_subjects)

    labels = mne.read_labels_from_annot('fsaverage', parc=PARC_VIZ, subjects_dir=RECON_DIR, sort=False)
    labels = list(filter(lambda label: 'unknown' not in label.name and 'Background' not in label.name, labels))
    label_names = [label.name for label in labels]

    filenames_subjects = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                    subject.split('-')[-1], layout=layout) for subject in subjects]

    logging.info(f'Running regression analysis on {len(filenames_subjects)} subjects ...')

    n_labels, n_subjects = len(labels), len(subjects)

    # Set up arrays for the data.
    label_powers = np.zeros((n_labels, n_subjects))
    label_degrees = np.zeros((n_labels, n_subjects))
    label_cortical_thickness = np.zeros((n_labels, n_subjects))

    # Find the data.
    for subj_index, (subject, filenames) in enumerate(zip(subjects, filenames_subjects)):
        psd = get_psd(filenames, fmin=fmin, fmax=fmax)
        label_powers[:, subj_index] = psd
        degrees = get_degree_stc(filenames, fband, fmin, fmax, method, PARC_VIZ, strength=strength)
        if np.isnan(degrees).any():
            raise PipelineResultsError(f"The degrees for subject {subject} contain NaNs.")
        label_degrees[:, subj_index] = degrees
        label_cortical_thickness[:, subj_index] = get_anatomical_stats(filenames, 'ThickAvg')

    # Get cognitive scores
    cognitive_score_names = ['cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']
    cognitive_scores = {score: np.array([get_cognitive_score(subject, score) for subject in subjects])
                        for score in cognitive_score_names}

    logging.info(f"     Finding the data took {time.time()-start_time:.1f} seconds.")
    reg_start_time = time.time()

    # Compute the correlations.
    variable_pairs = [('power', 'degree'), ('age', 'degree'), ('age', 'power'),
                      ('age', 'ct'), ('degree', 'ct'), ('power', 'ct')]
    for score in cognitive_score_names:
        variable_pairs.append((score, 'degree'))
        variable_pairs.append((score, 'ct'))
        variable_pairs.append((score, 'power'))

    correlation_results = [pd.DataFrame(columns=['pearsonr_linear', 'pearsonr_linear_p',
                                                 'pearsonr_quadratic', 'pearsonr_quadratic_p'],
                                        index=label_names, dtype=float) for _ in range(len(variable_pairs))]
    partial_correlation_results = [pd.DataFrame(columns=['pearsonr_linear', 'pearsonr_linear_p',
                                                         'pearsonr_quadratic', 'pearsonr_quadratic_p'],
                                                index=label_names, dtype=float) for _ in range(len(variable_pairs))]

    for lab_index, label in enumerate(labels):
        map_vars = {
            'power': label_powers[lab_index, :],
            'degree': label_degrees[lab_index, :],
            'age': ages,
            'ct': label_cortical_thickness[lab_index, :]
        } | cognitive_scores
        for i, (xname, yname) in enumerate(variable_pairs):
            x = map_vars[xname]
            y = map_vars[yname]
            correlation_results[i].loc[label.name] = correlate(x, y)
            if xname != 'age' and yname != 'age':
                partial_correlation_results[i].loc[label.name] = correlate(x, y, partial=ages)

    for res_df, (xname, yname) in zip(correlation_results, variable_pairs):
        for coef in ['pearsonr_linear', 'pearsonr_quadratic']:
            pvals = res_df[f'{coef}_p'].to_numpy()
            rejected, corrected_pvalue = multitest.fdrcorrection(pvals, alpha=0.05, method='indep')
            res_df.insert(len(res_df.columns), f'rejected_{coef}', rejected)
            res_df.insert(len(res_df.columns), f'corrected_pvalue_{coef}', corrected_pvalue)
        res_df.to_csv(op.join(reg_dir, f'{xname}_{yname}_corr_labels.csv'))
    for res_df, (xname, yname) in zip(partial_correlation_results, variable_pairs):
        if xname == 'age' or yname == 'age':
            continue
        for coef in ['pearsonr_linear', 'pearsonr_quadratic']:
            pvals = res_df[f'{coef}_p'].to_numpy()
            rejected, corrected_pvalue = multitest.fdrcorrection(pvals, alpha=0.05, method='indep')
            res_df.insert(len(res_df.columns), f'rejected_{coef}', rejected)
            res_df.insert(len(res_df.columns), f'corrected_pvalue_{coef}', corrected_pvalue)
        res_df.to_csv(op.join(reg_dir, f'{xname}_{yname}_partial_age_corr_labels.csv'))

    inter_hemi_con = np.array([get_interhemispheric_connectivity(filenames, method, fband, fmin, fmax,
                                                                 PARC_VIZ + '_averaged')
                               for filenames in filenames_subjects])
    correlate(ages, inter_hemi_con, resultpath=op.join(reg_dir, 'age_inter_hemi_con_corr.csv'))

    logging.info(f"     Computing the correlations took {time.time() - reg_start_time:.1f} seconds.")
    logging.info(f"Regression analysis finished in {time.time() - start_time:.1f} seconds.")


def correlate(predictor: ndarray, response: ndarray,
              resultpath: str = None, partial: ndarray = None):
    """Compute linear and quadratic correlations and (optionally) save results."""

    nanmask = ~(np.isnan(predictor) | np.isnan(response))
    predictor = predictor[nanmask]
    response = response[nanmask]
    partial = partial[nanmask] if partial is not None else None
    pearsonr_linear, _, _, _, pearsonr_linear_p = pearsonr_permutation_test(
        predictor, response, order='linear', n_permutations=N_PERMUTATIONS, partial=partial,
        bootstrap=False)
    pearsonr_quadratic, _, _, _, pearsonr_quadratic_p = pearsonr_permutation_test(
        predictor, response, order='quadratic', n_permutations=N_PERMUTATIONS, partial=partial,
        bootstrap=False)

    if resultpath:
        results = pd.DataFrame(data={'pearsonr_linear': [pearsonr_linear],
                                     'pearsonr_linear_p': [pearsonr_linear_p],
                                     'pearsonr_quadratic': [pearsonr_quadratic],
                                     'pearsonr_quadratic_p': [pearsonr_quadratic_p]})
        results.to_csv(resultpath)
    return pearsonr_linear, pearsonr_linear_p, pearsonr_quadratic, pearsonr_quadratic_p


def connections_largest_shift(layout: BIDSLayout, method: str, fband: str, fmin: float, fmax: float,
                              exclude_subjects: list = ()):
    """Find the connections that change most in aging."""
    logging.info(f"Finding connections with largest shift for {method}, {fband} band ...")

    start_time = time.time()
    shift_dir = op.join(AVERAGE_DIR, 'largest-shift',
                        f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}')
    os.makedirs(shift_dir, exist_ok=True)
    subjects, ages = load_subjects(exclude_subjects=exclude_subjects)

    filenames_subjects = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                    subject.split('-')[-1], layout=layout) for subject in subjects]

    logging.info(f'Finding connections with largest shift for {len(filenames_subjects)} subjects ...')
    con = np.asarray([get_connectivity_fband(filenames, method, fband, fmin, fmax, parc=f'{PARC_VIZ}_averaged')
                      for filenames in filenames_subjects])
    n_labels = con.shape[-1]
    indices_y, indices_x = np.tril_indices(n_labels, k=-1)

    # Find cognitive scores
    cognitive_score_names = ['cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']
    cognitive_scores = {score: np.array([get_cognitive_score(subject, score) for subject in subjects])
                        for score in cognitive_score_names}
    independent_vars = cognitive_scores | {'age': ages}

    for partial_name, partial in [('', None), ('age', ages)]:
        for iv_name, iv in independent_vars.items():
            if iv_name == partial_name:
                continue
            nanmask = ~np.isnan(iv)
            iv = iv[nanmask]
            pearsonr_linear = np.zeros((n_labels, n_labels))
            pearsonr_linear_p = np.zeros((n_labels, n_labels))
            pearsonr_quadratic = np.zeros((n_labels, n_labels))
            pearsonr_quadratic_p = np.zeros((n_labels, n_labels))

            for idx_y, idx_x in zip(indices_y, indices_x):
                r_lin, _, _, _, p_lin = pearsonr_permutation_test(iv, con[nanmask, idx_y, idx_x], order='linear',
                                                                  n_permutations=N_PERMUTATIONS,
                                                                  partial=partial[nanmask] if partial is not None else None,
                                                                  bootstrap=False)
                pearsonr_linear[idx_y, idx_x] = r_lin
                pearsonr_linear_p[idx_y, idx_x] = p_lin

                r_quadratic, _, _, _, p_quadratic = pearsonr_permutation_test(iv, con[nanmask, idx_y, idx_x], order='quadratic',
                                                                              n_permutations=N_PERMUTATIONS,
                                                                              partial=partial[nanmask] if partial is not None else None,
                                                                              bootstrap=False)
                pearsonr_quadratic[idx_y, idx_x] = r_quadratic
                pearsonr_quadratic_p[idx_y, idx_x] = p_quadratic

            pearsonr_linear_rejected = np.zeros((n_labels, n_labels))
            pearsonr_linear_p_corrected = np.zeros((n_labels, n_labels))
            pearsonr_linear_rejected[indices_y, indices_x], pearsonr_linear_p_corrected[indices_y, indices_x] = multitest.fdrcorrection(
                pearsonr_linear_p[indices_y, indices_x], alpha=0.05, method='indep')

            pearsonr_quadratic_rejected = np.zeros((n_labels, n_labels))
            pearsonr_quadratic_p_corrected = np.zeros((n_labels, n_labels))
            (pearsonr_quadratic_rejected[indices_y, indices_x],
             pearsonr_quadratic_p_corrected[indices_y, indices_x]) = multitest.fdrcorrection(
                pearsonr_quadratic_p[indices_y, indices_x], alpha=0.05, method='indep')

            shift_data_dict = {
                    'pearsonr_linear': (['y', 'x'], pearsonr_linear),
                    'pearsonr_linear_pvalue': (['y', 'x'], pearsonr_linear_p),
                    'pearsonr_linear_pvalue_corrected': (['y', 'x'], pearsonr_linear_p_corrected),
                    'pearsonr_linear_rejected': (['y', 'x'], pearsonr_linear_rejected),
                    'pearsonr_quadratic': (['y', 'x'], pearsonr_quadratic),
                    'pearsonr_quadratic_pvalue': (['y', 'x'], pearsonr_quadratic_p),
                    'pearsonr_quadratic_pvalue_corrected': (['y', 'x'], pearsonr_quadratic_p_corrected),
                    'pearsonr_quadratic_rejected': (['y', 'x'], pearsonr_quadratic_rejected)
                }
            shift_data = xr.Dataset(
                shift_data_dict,
                coords={
                    'node_y': (['y'], np.arange(n_labels)),
                    'node_x': (['x'], np.arange(n_labels)),
                }
            )
            partial_title = f'_partial_{partial_name}' if partial is not None\
                else ''
            shift_data.to_netcdf(op.join(shift_dir, f'shift_data_{iv_name}{partial_title}.nc'))
    logging.info(f"Finished finding connections with largest shift in {time.time() - start_time:.1f} seconds.")


def aggregate_data(layout: BIDSLayout, exclude_subjects: list = ()):
    """Gather data from invidual subjects and make dataframes and arrays containing all subjects as follows.

    DataFrames:
    For each connectivity method, graph strength n_subjects x n_frequencies,
    for each connectivity method, graph strength in somatomotor area n_subjects x n_frequencies
    Arrays:
    For each connectivity method and frequency band, connectivity n_subjects x n_labels x n_labels
    """

    aggregate_dir = AGGREGATE_DIR
    os.makedirs(aggregate_dir, exist_ok=True)

    subjects, ages = load_subjects(exclude_subjects=exclude_subjects)
    labels = mne.read_labels_from_annot('fsaverage', parc=PARC_VIZ, subjects_dir=RECON_DIR,
                                        sort=False)
    labels = [label for label in labels if 'unknown' not in label.name and 'Background' not in label.name]

    filenames_subjects = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                    subject.split('-')[-1], layout=layout, src_mode=SRC_MODE, mode=CON_MODE,
                                    parcellation=PARC_VIZ, n_cycles_str=N_CYCLES_STR) for subject in subjects]
    print("Aggregating connectivity metrics...")
    for method in METHODS:
        print(f"Processing {method} connectivity matrices...")
        con_dir = op.join(aggregate_dir, method)
        os.makedirs(con_dir, exist_ok=True)

        gs_all = np.zeros((len(subjects), len(FREQS)))
        connectivity = {fband: np.zeros((len(subjects), len(labels), len(labels))) for fband in FBANDS}
        for subj_idx, fn in enumerate(filenames_subjects):
            con = np.load(fn.connectivity('matrix', method, CON_MODE, CON_DATA_FBAND, FREQS[0], FREQS[-1],
                                          N_CYCLES_STR, f'{PARC_VIZ}_averaged', src_mode=SRC_MODE))
            for fband_idx, fband in enumerate(FBANDS):
                freq_mask = (FREQS >= FMIN[fband_idx]) & (FREQS <= FMAX[fband_idx])
                connectivity[fband][subj_idx] = con[..., freq_mask].mean(axis=-1)

            node_strength = np.mean(con + con.transpose((1, 0, 2)), axis=0)
            gs_all[subj_idx] = np.mean(node_strength, axis=0)
        for fband, fmin, fmax in zip(FBANDS, FMIN, FMAX):
            cons_fname = op.join(con_dir, f'{method}_{fband}_{fmin}-{fmax}Hz_connectivity.npy')
            np.save(cons_fname, connectivity[fband])

        gs_all = pd.DataFrame(data=gs_all, index=subjects, columns=FREQS)
        gs_all.to_csv(op.join(con_dir, f'{method}_gs_all.csv'))
    del connectivity

    psds = np.array([np.load(fn.psd(CON_MODE, N_CYCLES_STR, PARC_VIZ)) for fn in filenames_subjects])
    psd_dir = op.join(aggregate_dir, 'psd')
    os.makedirs(psd_dir, exist_ok=True)
    psds_fname = op.join(psd_dir, 'psd_all.npy')
    np.save(psds_fname, psds)

    mean_psd = psds.mean(axis=1)  # Average across channels
    mean_psd = pd.DataFrame(data=mean_psd, index=subjects, columns=FREQS)
    mean_psd_fname = op.join(psd_dir, 'mean_psd.csv')
    mean_psd.to_csv(mean_psd_fname)

    included_subjects = pd.DataFrame(data={'subject': subjects, 'age': ages})
    included_subjects.to_csv(op.join(aggregate_dir, 'included_subjects.csv'))


def save_anat_behav_metrics(layout: BIDSLayout, exclude_subjects: list = ()):
    """Save mean cortical thickness and cognitive scores of the included subjects."""
    aggregate_dir = AGGREGATE_DIR
    os.makedirs(aggregate_dir, exist_ok=True)
    subjects, ages = load_subjects(exclude_subjects=exclude_subjects)
    filenames_subjects = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                    subject.split('-')[-1], layout=layout) for subject in subjects]
    avg_cortical_thickness = np.array([np.mean(get_anatomical_stats(filenames, 'ThickAvg'))
                                       for filenames in filenames_subjects])
    cognitive_score_names = ['cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']
    cognitive_scores = {score: np.array([get_cognitive_score(subject, score) for subject in subjects])
                        for score in cognitive_score_names}
    anat_behav_metrics = pd.DataFrame(index=subjects, data=dict(
        age=ages,
        ct=avg_cortical_thickness) | cognitive_scores)
    anat_behav_metrics.to_csv(op.join(aggregate_dir, 'aggregated_anat_behav_data.csv'))


def compute_correlation_spectra(methods, order='linear'):
    aggregate_dir = AGGREGATE_DIR
    corr_dir = op.join(aggregate_dir, 'correlation_spectra')
    os.makedirs(corr_dir, exist_ok=True)

    # Load variables
    participants = pd.read_csv(op.join(aggregate_dir, 'included_subjects.csv'))
    data = {}
    data['age'] = participants['age']
    data['psd'] = pd.read_csv(op.join(aggregate_dir, 'psd', 'mean_psd.csv'), index_col=0)
    for method in methods:
        data[f'gs_{method}'] = pd.read_csv(op.join(aggregate_dir, method, f'{method}_gs_all.csv'), index_col=0)
    freqs = data['psd'].columns.to_numpy()

    cognitive_score_names = ['cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']
    anat_behav_data = pd.read_csv(op.join(aggregate_dir, 'aggregated_anat_behav_data.csv'), index_col=0)
    data['ct'] = anat_behav_data['ct']
    for score in cognitive_score_names:
        data[score] = anat_behav_data[score]

    # Define variable pairs
    pairs = [('age', 'psd'), ('ct', 'psd')]
    univariate_vars = cognitive_score_names + ['age', 'ct']

    for method in methods:
        pairs.append(('age', f'gs_{method}'))
        pairs.append(('psd', f'gs_{method}'))
        pairs.append(('ct', f'gs_{method}'))

    for score in cognitive_score_names:
        pairs.append([score, 'psd'])
        for method in methods:
            pairs.append((score, f'gs_{method}'))

    for x, y in pairs:
        spectra = pd.DataFrame(index=freqs, columns=['r_obs', 'r_obs_ci0', 'r_obs_ci1', 'r_surrogate_mean',
                                                     'r_surrogate_ci0', 'r_surrogate_ci1', 'p'], dtype=float)

        for f, freq in enumerate(freqs):
            var_x = data[x] if x in univariate_vars else data[x].iloc[:, f]
            var_y = data[y] if y in univariate_vars else data[y].iloc[:, f]
            var_x = var_x.to_numpy()
            var_y = var_y.to_numpy()
            nanmask = ~(np.isnan(var_x) | np.isnan(var_y))
            var_x = var_x[nanmask]
            var_y = var_y[nanmask]
            (r_obs,
             r_obs_ci,
             r_surrogate_mean,
             r_surrogate_ci,
             p) = pearsonr_permutation_test(var_x, var_y, order=order, n_permutations=N_PERMUTATIONS)
            spectra.iat[f, 0] = r_obs
            spectra.iat[f, 1] = r_obs_ci[0]
            spectra.iat[f, 2] = r_obs_ci[1]
            spectra.iat[f, 3] = r_surrogate_mean
            spectra.iat[f, 4] = r_surrogate_ci[0]
            spectra.iat[f, 5] = r_surrogate_ci[1]
            spectra.iat[f, 6] = p
        rejected, corrected_p = multitest.fdrcorrection(spectra['p'], alpha=0.05)
        spectra['corrected_p'] = corrected_p
        spectra['rejected'] = rejected
        spectra.to_csv(op.join(corr_dir, f'{x}_{y}_{order}.csv'))


def find_excluded_subjects(layout: BIDSLayout) -> pd.DataFrame:
    """Check the validity of each subject's results and return the subjects to exclude with reasons."""
    subjects, ages = load_subjects()
    logging.info(f"Found {len(subjects)} subjects.")
    exclude_subjects = set()
    for subject, age in zip(subjects, ages):
        filenames = FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR, subject.split('-')[-1],
                              layout=layout)
        if not op.exists(filenames.chpi_norm) or op.getmtime(filenames.chpi_norm) < time.mktime(
                PIPELINE_RUN_DATE.timetuple()):
            logging.warning(f"Head movement metric file does not exist for subject {subject} of age {age}"
                            f" (pipeline did not finish).")
            exclude_subjects.add((subject, 'pipeline_did_not_finish'))
        for method in METHODS:
            try:
                con = np.load(filenames.connectivity('matrix', method, CON_MODE, CON_DATA_FBAND, FREQS[0], FREQS[-1],
                                                     N_CYCLES_STR, f'{PARC_VIZ}_averaged', src_mode=SRC_MODE))
            except FileNotFoundError:
                exclude_subjects.add((subject, 'connectivity_matrix_does_not_exist'))
                logging.warning(f"Connectivity matrix file does not exist for subject {subject} of age {age}")
                continue
            if np.isnan(con).any():
                exclude_subjects.add((subject, 'connectivity_matrix_contains_nans'))
            if np.isinf(con).any():
                exclude_subjects.add((subject, 'connectivity_matrix_contains_infs'))
        if subject in ARTEFACTUAL_CONNECTIVITY_MATRICES:
            exclude_subjects.add((subject, 'artefactual_connectivity_matrix'))
    for score in ['Cattell', 'BentonFaces', 'VSTMcolour']:
        df = pd.read_table(op.join(COGNITIVE_DIR, score, 'release001', 'summary', f'{score}_summary.txt'),
                           header=8, sep='\t', index_col=0)
        for subject in subjects:
            if subject.split('-')[1] not in df.index:
                exclude_subjects.add((subject, f'no_{score}_score'))

    exclude_subjects, exclude_reasons = list(zip(*exclude_subjects)) if exclude_subjects else ([], [])
    logging.info(f'Excluding {len(set(exclude_subjects))} subjects.')
    exclude_ages = [ages[list(subjects).index(subject)] for subject in exclude_subjects]
    return pd.DataFrame(data={'subject': exclude_subjects, 'reason': exclude_reasons,
                              'age': exclude_ages}).sort_values('subject')


def run_prepare(layout: BIDSLayout):
    """Run the band-independent steps. Run once, before the per-band jobs."""
    start_time = time.time()
    logging.info("Checking validity of the data...")
    exclude_table = find_excluded_subjects(layout)
    exclude_table.to_csv(EXCLUDED_SUBJECTS_FNAME)
    exclude_subjects = exclude_table['subject'].to_list()
    logging.info(f'Finished checking validity of the data in {time.time() - start_time:.0f} seconds.')

    logging.info("Making aggregate matrices...")
    aggregate_data(layout, exclude_subjects=exclude_subjects)

    logging.info("Averaging PSD over cohorts ...")
    average_psd_over_cohorts(layout, FBANDS, FMIN, FMAX, exclude_subjects=exclude_subjects)

    logging.info("Saving anatomical and behavioral metrics ...")
    save_anat_behav_metrics(layout, exclude_subjects=exclude_subjects)

    logging.info("Computing correlation spectra...")
    for order in ['linear', 'quadratic']:
        compute_correlation_spectra(METHODS, order=order)


def run_band(layout: BIDSLayout, method: str, fband: str, fmin: float, fmax: float, strength: bool):
    """Run the steps specific to one frequency band and connectivity method."""
    fname = EXCLUDED_SUBJECTS_FNAME
    if not op.exists(fname):
        raise FileNotFoundError(f"{fname} not found. Run the 'prepare' stage first.")
    exclude_subjects = pd.read_csv(fname)['subject'].to_list()

    if PARC_VIZ:
        logging.info("Finding connections with largest shift ...")
        connections_largest_shift(layout, method, fband, fmin, fmax, exclude_subjects=exclude_subjects)

        logging.info("Averaging connectivity over cohorts ...")
        average_connectivity_and_degree_over_cohorts(layout, method, fband, fmin, fmax, strength=strength,
                                                     exclude_subjects=exclude_subjects)

    logging.info("Running regression analysis ...")
    regression_analysis(layout, method, fband, fmin, fmax, strength=strength,
                        exclude_subjects=exclude_subjects)


def parse_band_args(band_parser: argparse.ArgumentParser, args: argparse.Namespace) -> Tuple[str, float, float, str]:
    """Resolve the band stage arguments to (fband, fmin, fmax, method) using FBANDS, FMIN, FMAX and METHODS."""
    if args.task_id is not None:
        if args.fband is not None or args.method is not None:
            band_parser.error('give either fband and method, or --task-id, not both')
        n_tasks = len(FBANDS) * len(METHODS)
        if not 0 <= args.task_id < n_tasks:
            band_parser.error(f'--task-id must be in 0-{n_tasks - 1}, got {args.task_id}')
        method = METHODS[args.task_id // len(FBANDS)]
        band_idx = args.task_id % len(FBANDS)
    else:
        if args.fband is None or args.method is None:
            band_parser.error('give either fband and method, or --task-id')
        if args.fband not in FBANDS:
            band_parser.error(f'unknown frequency band {args.fband!r}, choose from {FBANDS}')
        if args.method not in METHODS:
            band_parser.error(f'unknown method {args.method!r}, choose from {METHODS}')
        method = args.method
        band_idx = list(FBANDS).index(args.fband)
    return FBANDS[band_idx], FMIN[band_idx], FMAX[band_idx], method


def main():
    """Group level analysis.

    Run the 'prepare' stage once, then one 'band' job per frequency band and method.
    """
    parser = argparse.ArgumentParser(
        description='Create group-level connectivity statistics of the Cam-CAN dataset.')
    subparsers = parser.add_subparsers(dest='stage', required=True)
    subparsers.add_parser('prepare', help='Exclude subjects, aggregate data, average PSD and compute correlation '
                                          'spectra. Run once before the band jobs.')
    band_parser = subparsers.add_parser('band', help='Run the analysis for one frequency band and method. Give '
                                                     'either fband and method, or --task-id.')
    band_parser.add_argument('fband', nargs='?', help=f'Name of the frequency band, one of {FBANDS}')
    band_parser.add_argument('method', nargs='?', help=f'Name of the connectivity method, one of {METHODS}')
    band_parser.add_argument('--task-id', type=int,
                             help=f'Index N in 0-{len(FBANDS) * len(METHODS) - 1} (e.g. $SLURM_ARRAY_TASK_ID), '
                                  f'mapped to method METHODS[N // {len(FBANDS)}] and band FBANDS[N %% {len(FBANDS)}]')
    band_parser.add_argument('--degree', help='Use degree instead of node strength for analysis.',
                             action='store_true', default=False)
    args = parser.parse_args()
    if args.stage == 'band':
        args.fband, args.fmin, args.fmax, args.method = parse_band_args(band_parser, args)
        logging.info(f"Band stage: {args.fband} ({args.fmin}-{args.fmax} Hz), {args.method}")

    os.makedirs(AVERAGE_DIR, exist_ok=True)

    logging.info("Generating BIDSLayout. This might take a few minutes...")
    start_time = time.time()
    layout = BIDSLayout(INPUT_DIR, derivatives=DERIVATIVES_DIR)
    logging.info(f'Finished generating BIDS layout in {time.time() - start_time:.0f} seconds.')

    try:
        if args.stage == 'prepare':
            run_prepare(layout)
        else:
            run_band(layout, args.method, args.fband, args.fmin, args.fmax, strength=not args.degree)
    except Exception as e:
        logging.error(f"An error occurred during processing: {e}", exc_info=True)
        sys.exit(1)

    logging.info(f"The process took {time.time() - start_time:.0f} seconds.")


if __name__ == '__main__':
    main()
