
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from utils import symmetric_perceptual_diverging_stretch, nan_unknowns_in_stc, set_colormap_alpha

from plot_config import (
    AGGREGATE_PATH, AVERAGE_DIR, CM, CON_DATA_FBAND, CON_MODE, DEGREE_MODE, FIGURE_DIR,
    FORCEMATCHING_FBAND, FORCEMATCHING_FMAX, FORCEMATCHING_FMIN, FORCEMATCHING_METHOD, FREQS,
    N_CYCLES_STR, OUTPUT_DIR, PARC_VIZ, SRC_MODE, STYLE_FILE, SUBJECTS_DIR, TASK
)
from connectivity_pipeline.pipeline.visualize import visualize_source_estimate, numpy_to_stc

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)

remove_outliers = False
if remove_outliers:
    outlier_str = '_outliers'
else:
    outlier_str = ''

#Set colormap
cmap = symmetric_perceptual_diverging_stretch(
    plt.cm.PiYG_r,
    gamma=0.55   # smaller = more separation at high end
)
cmap = set_colormap_alpha(cmap, alpha=0.8)

name_to_printname = dict(
        superiorfrontal="Superior frontal gyrus",
        frontalpole="Frontal pole",
        rostralmiddlefrontal="Rostral middle frontal gyrus",
        parsopercularis="Pars opercularis",
        parsorbitalistriangularis="Pars triangularis and orbitalis",
        medialorbitofrontal="Medial orbitofrontal cortex",
        lateralorbitofrontal="Lateral orbitofrontal cortex",
        caudalmiddlefrontal="Caudal middle frontal gyrus",
        insula="Insular cortex",
        precentral="Precentral gyrus",
        postcentral="Postcentral gyrus",
        paracentral="Paracentral lobule",
        rostralanteriorcingulate="Rostral anterior cingulate cortex",
        caudalanteriorcingulate="Caudal anterior cingulate cortex",
        posteriorcingulate="Posterior cingulate cortex",
        isthmuscingulate="Isthmus–cingulate cortex",
        superiortemporal="Superior temporal gyrus",
        middletemporal="Middle temporal gyrus",
        inferiortemporal="Inferior temporal gyrus",
        fusiform="Fusiform gyrus",
        parahippocampal="Parahippocampal gyrus",
        superiorparietal="Superior parietal cortex",
        inferiorparietal="Inferior parietal cortex",
        supramarginal="Supramarginal gyrus",
        precuneus="Precuneus cortex",
        cuneuspericalcarine="Cuneus and pericalcarine cortex",
        lateraloccipital="Lateral occipital cortex",
        lingual="Lingual gyrus"
    )

data = pd.read_csv(AGGREGATE_PATH / "aggregated_anat_behav_data.csv",
                    index_col=0)
nanmask = ~data["force"].isna()
data = data[nanmask]

if remove_outliers:
    iqr = data['force'].quantile(0.75) - data['force'].quantile(0.25)
    outlier_mask = ((data['force'] < data['force'].quantile(0.25) - 1.5 * iqr) |
        (data['force'] > data['force'].quantile(0.75) + 1.5 * iqr))
    data = data[~outlier_mask]
subjects = data.index
force = data["force"]

method = FORCEMATCHING_METHOD


def _freq_str(freq):
    """Format a frequency as in connectivity_pipeline/pipeline/filenames.py."""
    return f'{freq:.3f}'.replace('.', '_')


def strength_map_fname(subject):
    """Path of a subject's fsaverage strength map (see FileNames.connectivity)."""
    return (Path(OUTPUT_DIR) / 'analysis' / subject / 'connectivity' /
            f'{subject}_task-{TASK}_proc-tsss_meg_{SRC_MODE}_strength-map_{method}_{CON_MODE}'
            f'_n-cycles-{N_CYCLES_STR}_{CON_DATA_FBAND}_{_freq_str(FREQS[0])}-{_freq_str(FREQS[-1])}Hz'
            f'_fsaverage_{PARC_VIZ}.npy')


ns = np.array([np.load(strength_map_fname(subject)) for subject in subjects])
ns = ns / ns.shape[1]  # normalize to have strength between zero and one
# ns has shape (n_subjects, n_labels, n_freqs)

fband = FORCEMATCHING_FBAND
fmin = FORCEMATCHING_FMIN
fmax = FORCEMATCHING_FMAX

view = dict(
    lh='dorsal',
    rh='dorsal'
)

reg_dir = (Path(AVERAGE_DIR) / 'regression-analysis' /
           f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{DEGREE_MODE}')
force_degree_corr = pd.read_csv(reg_dir / f'force_degree_corr{outlier_str}_labels.csv',
                                index_col=0,
                                header=0)

force_degree_corr_viz = force_degree_corr["pearsonr_linear"].where(force_degree_corr["rejected_pearsonr_linear"], 0)
force_degree_corr_viz_stc = numpy_to_stc(force_degree_corr_viz.to_numpy(), PARC_VIZ,
                                       subjects_dir=SUBJECTS_DIR)
force_degree_corr_viz_stc = nan_unknowns_in_stc(force_degree_corr_viz_stc,
                                                SUBJECTS_DIR,
                                                subject='fsaverage',
                                                parc=PARC_VIZ)

label_indices = {label: idx for idx, label in enumerate(force_degree_corr.index)}
force_degree_corr = force_degree_corr[force_degree_corr["rejected_pearsonr_linear"]]
force_degree_corr_sorted = force_degree_corr.abs().sort_values(by='pearsonr_linear', ascending=False, inplace=False)

max_corr_labels = []
ylim = None  # y-limits of the first scatter plot, reused for the second one
for hemi, hemi_abbrv in zip (['left', 'right'], ['-lh', '-rh']):
    max_corr_label = next((label for label in force_degree_corr_sorted.index if label.endswith(hemi_abbrv)), None)
    if max_corr_label is None:
        print(f'No significant force-strength correlation in the {hemi} hemisphere; skipping it.')
        continue
    max_corr_labels.append(max_corr_label)
    max_corr_ns = ns[:, label_indices[max_corr_label], (FREQS >= fmin) & (FREQS <= fmax)].mean(axis=-1)

    X = sm.add_constant(force)
    model = sm.OLS(max_corr_ns, X).fit()
    x_pred = np.linspace(min(force), max(force), 1000)
    X_pred = sm.add_constant(x_pred)
    pred = model.get_prediction(X_pred).summary_frame()

    fig, ax = plt.subplots(figsize=(4.5*CM, 4*CM))
    if len(max_corr_label.split('_')) == 2:
        roi_name = f'{name_to_printname[max_corr_label.split("_")[0]].lower()} {max_corr_label.split("_")[1].split("-")[0]}'
    else:
        roi_name = f'{name_to_printname[max_corr_label.split("-")[0]].lower()}'
    ax.set_title(f'{hemi.capitalize()} {roi_name}', fontsize=7, loc='left', pad=5)
    ax.scatter(force, max_corr_ns, marker='o', c='tab:gray', alpha=0.6,
               linewidth=0.25)
    ax.plot(x_pred, model.predict(X_pred), c='tab:blue', linewidth=1.5, alpha=1)
    ax.plot(x_pred, pred['mean_ci_lower'], color='tab:blue', linewidth=0.8,
            alpha=0.6)
    ax.plot(x_pred, pred['mean_ci_upper'], color='tab:blue', linewidth=0.8,
            alpha=0.6)
    ax.set_xticks(np.arange(1, 9, 1))
    ax.set_ylabel('Mean Connectivity', fontsize=6)
    ax.set_xlabel('Mean Overcompensation (N)', fontsize=6)
    # ax.set_yticks([0.1, 0.14, 0.18, 0.22, 0.26])
    # ax.set_yticklabels(['0.10', '0.14', '0.18', '0.22', '0.26'])
    if ylim is None:
        ylim = ax.get_ylim()
    else:
        ax.set_ylim(ylim)
    yminround, ymaxround = np.round(ylim[0] * 0.95, 2), np.round(ylim[1], 2)
    yticks = np.arange(yminround, ymaxround, np.round((ymaxround - yminround) / 5, 2))
    ax.set_yticks(yticks)
    ax.set_xlim([-0.15, 8.2])
    ax.text(0.05, 0.95, s=f'$\\rho=${force_degree_corr.loc[max_corr_label, "pearsonr_linear"]:.2f}, '
                         '$p_{\\text{FDR}}=$'
                         f'{force_degree_corr.loc[max_corr_label, "corrected_pvalue_pearsonr_linear"]:.3f}',
            fontsize=6,
            transform=ax.transAxes)
    #ax.text(0.05, 0.8, s=f'{np.corrcoef(ages, max_corr_ns)[0, 1]:.3f}', fontsize=6, transform=ax.transAxes)
    #ax.set_ylim([0.9 * np.min(y), 1.01 * np.max(y)])
    # ax.legend(bbox_to_anchor=(0.04, 0.97), loc='upper left', borderaxespad=0., framealpha=0)
    fig.tight_layout()
    fig.show()
    fig.savefig(FIGURE_DIR / f'fig5_force_ns_scatter_{hemi}_{max_corr_label}_{fband}{outlier_str}.svg')

    hemi = 'lh' if hemi == 'left' else 'rh'
    brain = force_degree_corr_viz_stc.plot(
        subject='fsaverage',
        surface='inflated',
        hemi=hemi,
        colormap=cmap,
        time_label=None,
        smoothing_steps=0,
        transparent=False,
        alpha=1,
        time_viewer=False,
        subjects_dir=SUBJECTS_DIR,
        views=view[hemi],
        colorbar=False,
        clim=dict(
            kind='value',
            pos_lims=[0, 0.15, 0.25],
        ),
        cortex=[(0.95, 0.95, 0.95), (0.8, 0.8, 0.8)],
        background='w',
        backend='pyvistaqt',
        title='',
        show_traces=False,
    )

    labels = mne.read_labels_from_annot('fsaverage', parc=PARC_VIZ, subjects_dir=SUBJECTS_DIR,
                                        hemi=hemi, sort=False)
    labels_to_highlight = [label for label in labels if label.name in max_corr_labels and hemi in label.name]
    for label in labels_to_highlight:
        brain.add_label(label, color='k', alpha=0.8, borders=3, hemi=hemi)

    img = brain.screenshot()
    nonwhite_pix = (img != 255).any(-1)
    nonwhite_row = nonwhite_pix.any(1)
    nonwhite_col = nonwhite_pix.any(0)
    img = img[nonwhite_row][:, nonwhite_col]
    plt.figure(figsize=(1.8*CM, 2.5*CM))
    plt.imshow(img)
    plt.axis('off')
    plt.savefig(FIGURE_DIR / f'fig5_force_ns_brain_{fband}_{hemi}{outlier_str}.svg')

visualize_source_estimate(
    force_degree_corr_viz_stc,
    FIGURE_DIR / f'fig5_force_ns_brain_{fband}{outlier_str}.svg',
    SUBJECTS_DIR,
    'fsaverage',
    colorbar_label='Pearson $\\rho$',
    backend='pyvistaqt',
    colormap=cmap,
    clim=dict(
        kind='value',
        pos_lims=[0, 0.15, 0.25],
    ),
    transparent=False,
    title_fontsize=8,
    colorbar_fontsize=6,
    figsize=(5.93 * CM, 5 * CM),
    highlight_labels=max_corr_labels,
    alpha=1
)


