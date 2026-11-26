
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from utils import symmetric_perceptual_diverging_stretch, nan_unknowns_in_stc, set_colormap_alpha

from plot_config import (AGGREGATE_PATH, AVERAGE_DIR, CM, CON_DATA_FBAND, CON_MODE, DEGREE_MODE, FBAND_LIMITS,
                         FIGURE_DIR, FREQS, JITTER_SEED, N_CYCLES_STR, OUTPUT_DIR, PARC_VIZ, PLOT_FBANDS, SRC_MODE,
                         STYLE_FILE, SUBJECTS_DIR, TASK)
from connectivity_pipeline.pipeline.visualize import visualize_source_estimate, numpy_to_stc

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)

rng = np.random.default_rng(JITTER_SEED)  # Horizontal jitter of the integer ages in the scatter plots.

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

included_subjects = pd.read_csv(AGGREGATE_PATH / "included_subjects.csv",
                       index_col=0)
ages = included_subjects["age"]
subjects = included_subjects["subject"]

method = 'aec'
method_str = '_aec' if method == 'aec' else ''
# Per-subject strength maps on fsaverage, named as in FileNames.connectivity('strength', ..., fsaverage=True).
fmin_str, fmax_str = (f'{f:.3f}'.replace('.', '_') for f in (FREQS[0], FREQS[-1]))
ns = np.array([np.load(Path(OUTPUT_DIR) / 'analysis' / subject / 'connectivity' /
                       f'{subject}_task-{TASK}_proc-tsss_meg_{SRC_MODE}_strength-map_{method}_{CON_MODE}'
                       f'_n-cycles-{N_CYCLES_STR}_{CON_DATA_FBAND}_{fmin_str}-{fmax_str}Hz_fsaverage_{PARC_VIZ}.npy')
               for subject in subjects])
ns = ns / ns.shape[1]  # normalize to have strength between zero and one
# ns has shape (n_subjects, n_labels, n_freqs)

view = dict(
    delta=dict(
        lh='frontal',
        rh='frontal'
    ),
    theta=dict(
        lh='rostral',
        rh='rostral'
    ),
    alpha=dict(
        lh='ventral' if method == 'wpli' else 'rostral',
        rh='ventral'
    ),
    beta=dict(
        lh='parietal' if method == 'wpli' else 'rostral',
        rh='parietal' if method == 'wpli' else 'rostral'
    ),
    gamma=dict(
        lh='frontal',
        rh='parietal'
    )
)

cmap = symmetric_perceptual_diverging_stretch(
    plt.cm.PiYG_r,
    gamma=0.55   # smaller = more separation at high end
)
cmap = set_colormap_alpha(cmap, alpha=0.8)

for fband in PLOT_FBANDS:
    fmin, fmax = FBAND_LIMITS[fband]

    age_degree_corr = pd.read_csv(Path(AVERAGE_DIR) / 'regression-analysis' /
                                  f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{DEGREE_MODE}' /
                                  'age_degree_corr_labels.csv',
                                  index_col=0, header=0)
    age_degree_corr_viz = age_degree_corr["pearsonr_linear"].where(age_degree_corr["rejected_pearsonr_linear"], 0)
    age_degree_corr_viz_stc = numpy_to_stc(age_degree_corr_viz.to_numpy(), PARC_VIZ,
                                           subjects_dir=SUBJECTS_DIR)
    age_degree_corr_viz_stc = nan_unknowns_in_stc(age_degree_corr_viz_stc, SUBJECTS_DIR)
    label_indices = {label: idx for idx, label in enumerate(age_degree_corr.index)}
    age_degree_corr = age_degree_corr[age_degree_corr["rejected_pearsonr_linear"]]
    age_degree_corr_sorted = age_degree_corr.abs().sort_values(by='pearsonr_linear', ascending=False, inplace=False)


    max_corr_labels = []
    ylim = None  # y-limits of the first scatter plot of this band, shared by both hemispheres.
    for hemi, hemi_abbrv in zip (['left', 'right'], ['-lh', '-rh']):
        max_corr_label = next((label for label in age_degree_corr_sorted.index if label.endswith(hemi_abbrv)), None)
        if max_corr_label is None:
            continue
        max_corr_labels.append(max_corr_label)
        max_corr_ns = ns[:, label_indices[max_corr_label], (FREQS >= fmin) & (FREQS <= fmax)].mean(axis=-1)

        X = sm.add_constant(ages)
        model = sm.OLS(max_corr_ns, X).fit()
        x_pred = np.linspace(min(ages), max(ages), 1000)
        X_pred = sm.add_constant(x_pred)
        pred = model.get_prediction(X_pred).summary_frame()

        fig, ax = plt.subplots(figsize=(4.7*CM, 4*CM))
        if len(max_corr_label.split('_')) == 2:
            roi_name = f'{name_to_printname[max_corr_label.split("_")[0]].lower()} {max_corr_label.split("_")[1].split("-")[0]}'
        else:
            roi_name = f'{name_to_printname[max_corr_label.split("-")[0]].lower()}'
        ax.set_title(f'{hemi.capitalize()} {roi_name}', fontsize=7, loc='left', pad=5)
        ages_plot = ages + rng.uniform(-0.2, 0.2, size=len(ages))
        ax.scatter(ages_plot, max_corr_ns, marker='o', c='tab:gray',
                   alpha=0.6, linewidth=0.25)
        ax.plot(x_pred, model.predict(X_pred), c='tab:blue', linewidth=1.5,
                alpha=1)
        ax.plot(x_pred, pred['mean_ci_lower'], color='tab:blue',
               linewidth=0.8, alpha=0.6)
        ax.plot(x_pred, pred['mean_ci_upper'], color='tab:blue', linewidth=0.8,
               alpha=0.6)
        ax.set_xticks(np.arange(18, 98, 10))
        ax.set_xticklabels(np.arange(18, 98, 10))
        ax.set_ylabel('Mean Connectivity', fontsize=6)
        ax.set_xlabel('Age (y.)', fontsize=6)
        # ax.set_yticks([0.1, 0.14, 0.18, 0.22, 0.26])
        # ax.set_yticklabels(['0.10', '0.14', '0.18', '0.22', '0.26'])
        if ylim is None:
            ylim = ax.get_ylim()
        else:
            ax.set_ylim(ylim)
        yminround, ymaxround = np.round(ylim[0] * 0.95, 2), np.round(ylim[1], 2)
        yticks = np.arange(yminround, ymaxround, np.round((ymaxround - yminround) / 5, 2))
        ax.set_yticks(yticks)
        ax.set_xlim([15, 91])
        ax.text(0.05, 0.95, s=f'$\\rho=${age_degree_corr.loc[max_corr_label, "pearsonr_linear"]:.2f}, '
                             '$p_{\\text{FDR}}=$'
                             f'{age_degree_corr.loc[max_corr_label, "corrected_pvalue_pearsonr_linear"]:.3f}',
                fontsize=6,
                transform=ax.transAxes)
        #ax.text(0.05, 0.8, s=f'{np.corrcoef(ages, max_corr_ns)[0, 1]:.3f}', fontsize=6, transform=ax.transAxes)
        #ax.set_ylim([0.9 * np.min(y), 1.01 * np.max(y)])
        # ax.legend(bbox_to_anchor=(0.04, 0.97), loc='upper left', borderaxespad=0., framealpha=0)
        fig.tight_layout()
        fig.show()
        fig.savefig(FIGURE_DIR / f'fig4{method_str}_ns_scatter_{hemi}'
                                 f'_{max_corr_label}_{fband}.svg')

        hemi = 'lh' if hemi == 'left' else 'rh'

        brain = age_degree_corr_viz_stc.plot(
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
            views=view[fband][hemi],
            colorbar=False,
            clim=dict(
                kind='value',
                #lims=[-np.round(np.max(np.abs(age_degree_corr_viz)), 2),
                #      0,
                #      np.round(np.max(np.abs(age_degree_corr_viz)), 2)],
                pos_lims=[0, 0.2, 0.35]
            ),
            cortex=[(0.95, 0.95, 0.95), (0.8, 0.8, 0.8)],
            background='w',
            backend='pyvistaqt',
            title='',
            show_traces=False,
        )

        if hemi == 'lh' and fband == 'theta':
            brain.show_view(
                roll=-63.353209684547245,
                distance=432.1112365722548,
                azimuth=77.70671597434288,
                elevation=97.01776225320671)
        if hemi == 'rh' and fband == 'theta':
            brain.show_view(
                roll=43.48286131208006,
                distance=432.1112365722519,
                azimuth=98.96491146459299,
                elevation=101.72762339145882)
        if hemi == 'lh' and fband == 'gamma':
            brain.show_view(
                roll=51.447000622383264,
                distance=432.11123657226483,
                azimuth=109.99921923080971,
                elevation=103.34955990220543,)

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
        plt.savefig(FIGURE_DIR / f'fig4{method_str}_ns_brain_{fband}'
                                 f'_{hemi}.svg')
    visualize_source_estimate(
        age_degree_corr_viz_stc,
        FIGURE_DIR / f'fig4{method_str}_ns_brain_{fband}.svg',
        SUBJECTS_DIR,
        'fsaverage',
        colorbar_label='Pearson $\\rho$',
        backend='pyvistaqt',
        colormap=cmap,
        #clim='symmetric',
        clim=dict(
                kind='value',
                #lims=[-np.round(np.max(np.abs(age_degree_corr_viz)), 2),
                #      0,
                #      np.round(np.max(np.abs(age_degree_corr_viz)), 2)],
                pos_lims=[0, 0.2, 0.35]
            ),
        transparent=False,
        title_fontsize=8,
        colorbar_fontsize=6,
        figsize=(5.93 * CM, 5 * CM),
        alpha=1,
        highlight_labels=max_corr_labels
    )


