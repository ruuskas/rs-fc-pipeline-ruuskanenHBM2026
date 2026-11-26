# Import the usual stuff
import os.path as op

from bids import BIDSLayout
import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats import multitest
from statsmodels.formula.api import ols
from utils import symmetric_perceptual_diverging_stretch, nan_unknowns_in_stc, set_colormap_alpha
from plot_config import (
    AGGREGATE_DIR, AVERAGE_DIR, CM, CON_MODE, DEGREE_MODE, DERIVATIVES_DIR, FIGURE_DIR,
    FORCEMATCHING_FBAND, FORCEMATCHING_FMAX, FORCEMATCHING_FMIN, FORCEMATCHING_METHOD,
    INPUT_DIR, N_CYCLES_STR, OUTPUT_DIR, PARC_VIZ, RECON_DIR, SRC_MODE, STYLE_FILE
)

from connectivity_pipeline.pipeline.filenames import FileNames
from connectivity_pipeline.pipeline.visualize import (
    visualize_source_estimate, numpy_to_stc)
from group_analysis_freqs_fband import get_degree_stc

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)


#Set colormap
cmap = symmetric_perceptual_diverging_stretch(
    plt.cm.PiYG_r,
    gamma=0.55   # smaller = more separation at high end
)
cmap = set_colormap_alpha(cmap, alpha=0.8)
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
participants = pd.read_csv(op.join(INPUT_DIR, 'participants.tsv'),
                           index_col=0, sep='\t')
data['sex'] = participants.loc[data.index, 'sex']

nanmask = pd.isna(data['force'])
data = data[~nanmask]
layout = BIDSLayout(INPUT_DIR, derivatives=DERIVATIVES_DIR)
filenames = [FileNames(INPUT_DIR,
                       DERIVATIVES_DIR,
                       RECON_DIR,
                       OUTPUT_DIR,
                       subject.split('-')[-1],
                       layout=layout) for subject in data.index]

degrees = np.array([get_degree_stc(
    fn,
    fband,
    fmin,
    fmax,
    method,
    PARC_VIZ,
    strength=True
) for fn in filenames])
labels = mne.read_labels_from_annot('fsaverage',
                                    parc=PARC_VIZ,
                                    subjects_dir=RECON_DIR,
                                    sort=False)
labels = list(filter(lambda label: 'unknown' not in label.name
                                   and 'Background' not in label.name, labels))
label_names = [label.name for label in labels]
#%% Run the linear regression degree ~ age + force for every label
hcorr_data = data.copy()
label_results = pd.DataFrame(index=label_names)
for label in label_names:
    label_idx = label_names.index(label)
    hcorr_data['degree'] = degrees[:, label_idx]
    hcorr_data_no_sex = hcorr_data.copy().drop('sex', axis=1)
    hcorr_data_no_sex = ((hcorr_data_no_sex - hcorr_data_no_sex.mean())
                         / hcorr_data_no_sex.std())
    hcorr_data = hcorr_data_no_sex
    hcorr_data['sex'] = data['sex'].copy()

    model = ols("degree ~ age + force",
            data=hcorr_data)
    res = model.fit()
    # print(label_names[label_idx])
    # print(res.summary())
    for var in ['age', 'force']:
        label_results.at[label, f'{var}_coef'] = res.params[var]
        label_results.at[label, f'{var}_tvalue'] = res.tvalues[var]
        label_results.at[label, f'{var}_pvalue'] = res.pvalues[var]

pvals = label_results['age_pvalue'].to_list() + label_results[
    'force_pvalue'].to_list()
rejected, corrected_pvalue = multitest.fdrcorrection(pvals, alpha=0.05)
label_results['age_corrected_pvalue'] = corrected_pvalue[:len(label_results)]
label_results['force_corrected_pvalue'] = corrected_pvalue[len(label_results):]
label_results.to_csv(op.join(reg_dir, 'degree~age+force_labels_reg.csv'))

#%% Find the nodes that have larger correlations between force and degree
# than between age and degree
age_degree_corr = pd.read_csv(op.join(reg_dir,
                                      'age_degree_corr_labels.csv'),
                              index_col=0)
force_degree_corr = pd.read_csv(op.join(reg_dir,
                                      'force_degree_corr_labels.csv'),
                                index_col=0)

larger_corr_force_mask = ((
    force_degree_corr['pearsonr_linear'].abs() > age_degree_corr[
                              'pearsonr_linear'].abs())
                          & (force_degree_corr['rejected_pearsonr_linear']))

larger_corr_force_plot_data = numpy_to_stc(larger_corr_force_mask,
                                           PARC_VIZ,
                                           subjects_dir=RECON_DIR)
larger_corr_force_plot_data = nan_unknowns_in_stc(
    larger_corr_force_plot_data,
    subjects_dir=RECON_DIR,
    parc=PARC_VIZ)
visualize_source_estimate(
    larger_corr_force_plot_data,
    FIGURE_DIR / f'fig5_force_ns_brain_{fband}_force_above_age.svg',
    RECON_DIR,
    'fsaverage',
    colorbar=False,
    backend='pyvistaqt',
    colormap=set_colormap_alpha("RdBu_r", 0.8),
    clim={'kind': 'value', 'pos_lims': [0, 0.5, 1]},
    transparent=False,
    title_fontsize=8,
    colorbar_fontsize=6,
    figsize=(5.93 * CM, 5 * CM),
    alpha=1
)

#%% Find edges that have larger effect size in linear model between force and
# degree vs between age and degree
# plot the following
# a) positive color for edges that have larger effect size in the linear model for force
# b) negative color for edges that have larger effect size in the linear model for age
# c) effect size for force
# d) effect size for age
# in each case only plot the significant nodes


for coef in ['force', 'age']:
    effect_size_stc = numpy_to_stc(
        np.where(label_results[f'{coef}_corrected_pvalue'] < 0.05,
                 label_results[f'{coef}_coef'],
                 np.nan),
        PARC_VIZ,
        subjects_dir=RECON_DIR)
    effect_size_stc = nan_unknowns_in_stc(
        effect_size_stc,
        subjects_dir=RECON_DIR,
        parc=PARC_VIZ)
    visualize_source_estimate(
        effect_size_stc,
        FIGURE_DIR / f'fig5_force_ns_brain_{fband}_effect_size{coef}.svg',
        RECON_DIR,
        'fsaverage',
        colorbar_label='Standardized $\\beta$',
        backend='pyvistaqt',
        colormap=cmap,
        clim=dict(kind='value', pos_lims=[0, 0.18, 0.35]),
        transparent=False,
        title_fontsize=8,
        colorbar_fontsize=6,
        figsize=(5.93 * CM, 5 * CM),
        alpha=1
    )

effect_size_stc_both = numpy_to_stc(
    np.where((label_results['force_coef'].abs() > label_results[
        'age_coef'].abs()) & (label_results['force_corrected_pvalue'] < 0.05),
        1,
        np.nan) +
    np.where((label_results['force_coef'].abs() < label_results[
        'age_coef'].abs()) & (label_results['age_corrected_pvalue'] < 0.05),
        -1,
        np.nan)
    ,
    PARC_VIZ,
    subjects_dir=RECON_DIR
)
effect_size_stc_both = nan_unknowns_in_stc(
    effect_size_stc_both,
    subjects_dir=RECON_DIR,
    parc=PARC_VIZ)

visualize_source_estimate(
    effect_size_stc_both,
    FIGURE_DIR / f'fig5_force_ns_brain_'
                 f'{fband}_force_above_age_multiple_reg.svg',
    RECON_DIR,
    'fsaverage',
    colorbar=False,
    backend='pyvistaqt',
    colormap=cmap,
    clim=dict(kind='value', pos_lims=[0, 0.18, 0.35]),
    transparent=False,
    title_fontsize=8,
    colorbar_fontsize=6,
    figsize=(5.93 * CM, 5 * CM),
    alpha=1
)


