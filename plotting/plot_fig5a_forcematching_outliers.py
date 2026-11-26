# Import the usual stuff
import os.path as op

from bids import BIDSLayout
import mne
import numpy as np
import pandas as pd
from statsmodels.stats import multitest
from plot_config import (
    AGGREGATE_DIR, AVERAGE_DIR, CON_MODE, DEGREE_MODE, DERIVATIVES_DIR, FORCEMATCHING_FBAND,
    FORCEMATCHING_FMAX, FORCEMATCHING_FMIN, FORCEMATCHING_METHOD, INPUT_DIR, N_CYCLES_STR,
    OUTPUT_DIR, PARC_VIZ, RECON_DIR, SRC_MODE
)

from connectivity_pipeline.pipeline.filenames import FileNames
from group_analysis_freqs_fband import get_degree_stc, correlate


# Load the data

# Calculate the same pearsonr stuff as before

mode = DEGREE_MODE
fband = FORCEMATCHING_FBAND
fmin = FORCEMATCHING_FMIN
fmax = FORCEMATCHING_FMAX
method = FORCEMATCHING_METHOD
reg_dir = op.join(AVERAGE_DIR, 'regression-analysis',
                  f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles'
                  f'_{N_CYCLES_STR}_{mode}')
aggregate_dir = AGGREGATE_DIR
data = pd.read_csv(op.join(aggregate_dir, 'aggregated_anat_behav_data.csv'),
                   index_col=0)
nanmask = pd.isna(data['force'])
data = data[~nanmask]

# Calculate IQR and remove the data points below Q1-1,5IQR and above Q3+1,5IQR
iqr = data['force'].quantile(0.75) - data['force'].quantile(0.25)
outlier_mask = ((data['force'] < data['force'].quantile(0.25) - 1.5 * iqr) |
    (data['force'] > data['force'].quantile(0.75) + 1.5 * iqr))

print(f'Removed {outlier_mask.sum()} outliers based on force data using IQR method.')
data = data[~outlier_mask]

subjects = data.index
layout = BIDSLayout(INPUT_DIR, derivatives=DERIVATIVES_DIR)
filenames_subjects = [FileNames(INPUT_DIR, DERIVATIVES_DIR, RECON_DIR, OUTPUT_DIR,
                                subject.split('-')[-1], layout=layout)
                      for subject in subjects]

# Find the data.
labels = mne.read_labels_from_annot('fsaverage', parc=PARC_VIZ, subjects_dir=RECON_DIR, sort=False)
labels = list(filter(lambda label: 'unknown' not in label.name and 'Background' not in label.name, labels))
label_names = [label.name for label in labels]
label_degrees = np.zeros((len(labels), len(subjects)))
for subj_index, (subject, filenames) in enumerate(zip(subjects, filenames_subjects)):
    degrees = get_degree_stc(filenames, fband, fmin, fmax, method, PARC_VIZ,
                             strength=True)
    label_degrees[:, subj_index] = degrees

correlation_results = pd.DataFrame(columns=['pearsonr_linear',
                                            'pearsonr_linear_p',
                                            'pearsonr_quadratic',
                                            'pearsonr_quadratic_p'],
                                    index=label_names,
                                   dtype=float)
partial_correlation_results = pd.DataFrame(columns=['pearsonr_linear',
                                                    'pearsonr_linear_p',
                                                    'pearsonr_quadratic',
                                                    'pearsonr_quadratic_p'],
                                           index=label_names,
                                           dtype=float)
for lab_index, label in enumerate(labels):
    correlation_results.loc[label.name] = correlate(
        data['force'].to_numpy(),
        label_degrees[lab_index, :])
    partial_correlation_results.loc[label.name] = correlate(
        data['force'].to_numpy(),
        label_degrees[lab_index, :],
        partial=data['age'].to_numpy())

corrected_results = []
for res_df in [correlation_results, partial_correlation_results]:
    for coef in ['pearsonr_linear', 'pearsonr_quadratic']:
        pvals = res_df[f'{coef}_p'].to_numpy()
        rejected, corrected_pvalue = multitest.fdrcorrection(pvals, alpha=0.05,
                                                             method='indep')
        res_df.insert(len(res_df.columns), f'rejected_{coef}', rejected)
        res_df.insert(len(res_df.columns), f'corrected_pvalue_{coef}',
                      corrected_pvalue)
    corrected_results.append(res_df)

corrected_results[0].to_csv(op.join(reg_dir,
                                    f'force_degree_corr_outliers_labels.csv'))
corrected_results[1].to_csv(op.join(reg_dir,
                                    f'force_degree_partial_corr_outliers_labels.csv'))


