"""Visualize group level connectivity analysis."""

import argparse
import logging
import os.path as op
import os
import time

import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr

from group_config import (AVERAGE_DIR, RECON_DIR, REPORT_DIR, FIGURES_DIR, AGGREGATE_DIR, N_CYCLES_STR,
                          FREQS, SRC_MODE, CON_MODE, PARC_VIZ, FBANDS, METHODS, AGE_DECADES,
                          ALPHA, LOGGING_LEVEL)
from plotting.plot_config import STYLE_FILE, CM
from connectivity_pipeline.pipeline.visualize import (visualize_connectivity_circular,
                                                      visualize_source_estimate,
                                                      visualize_psd,
                                                      numpy_to_stc)

# Configure seaborn and matplotlib
sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)

logging.basicConfig(level=LOGGING_LEVEL)

VARNAME_TO_TITLE = dict(
    power='Mean PSD',
    degree='Node Strength',
    age='Age',
    ct='Mean Cortical Thickness (mm)',
    graph_strength='Graph Strength',
    head_movement='Head Movement',
    inter_hemi_con='Interhemispheric Connectivity',
    psd='Mean PSD',
    gs_wpli='GS (WPLI)',
    gs_ciplv='GS (ciPLV)',
    gs_pli='GS (PLI)',
    gs_plv='GS (PLV)',
    gs_aec='GS (AEC)',
    pearsonr_linear='Linear Correlation',
    pearsonr_partial='Partial Correlation',
    pearsonr_quadratic='Quadratic Association',
    cattell='Cattell',
    vstm='VSTM',
    benton='Benton',
    rtsimple='Mean RT (s)',
    rtchoice='Mean RT (s)',
    motor='Mean Trajectory Error (deg)',
    force='Mean Overcompensation (N)'
)

FBAND_TO_FREQS = {
    'delta': 'Delta (1–4 Hz)',
    'theta': 'Theta (4–8 Hz)',
    'alpha': 'Alpha (8–13 Hz)',
    'beta': 'Beta (13–30 Hz)',
    'low-gamma': 'Low-gamma (30–60 Hz)',
    'gamma': 'Gamma (40–90 Hz)',
    'high-gamma': 'High-gamma (60–100 Hz)',
}



def visualize_connectivity_shift(method: str, fband: str, independent_variable: str = 'age'):
    print(f"Visualising connectivity shift, {fband} band, {method} ...")
    figures = []
    captions = []
    avg_dir = op.join(AVERAGE_DIR, 'largest-shift', f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}')
    fig_dir = op.join(FIGURES_DIR, 'largest-shift', f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}')
    os.makedirs(fig_dir, exist_ok=True)


    shift_data_fname = op.join(avg_dir, f'shift_data_{independent_variable}.nc')
    shift_data = xr.open_dataset(shift_data_fname)

    if independent_variable != 'age':
        shift_data_partial_fname = shift_data_fname.replace('.nc', '_partial_age.nc')
        shift_data_partial = xr.open_dataset(shift_data_partial_fname)

    for var_name in ['pearsonr_linear', 'pearsonr_partial', 'pearsonr_quadratic']:
        if var_name == 'pearsonr_partial' and independent_variable == 'age':
            continue

        if var_name == 'pearsonr_partial':
            shift_data_use = shift_data_partial
            data = shift_data_use['pearsonr_linear'].to_numpy()
            pvalues = shift_data_use['pearsonr_linear_pvalue'].to_numpy()
            corrected_pvalues = shift_data_use['pearsonr_linear_pvalue_corrected'].to_numpy()
        else:
            shift_data_use = shift_data
            data = shift_data_use[var_name].to_numpy()
            pvalues = shift_data_use[f'{var_name}_pvalue'].to_numpy()
            corrected_pvalues = shift_data_use[f'{var_name}_pvalue_corrected'].to_numpy()
        for correction in ['uncorrected', 'bonferroni', 'fdrbh']:
            if correction == 'uncorrected':
                data_corrected = np.where(
                    (pvalues < ALPHA) & (pvalues > 0), data, 0)
            elif correction == 'bonferroni':
                data_corrected = np.where(
                    (pvalues < ALPHA / (len(np.tril_indices(data.shape[0], k=-1)[0]))) & (pvalues > 0), data, 0)
            elif correction == 'fdrbh':
                data_corrected = np.where(
                    (corrected_pvalues < ALPHA) & (corrected_pvalues > 0), data, 0)
            else:
                raise ValueError(f'Unknown correction: {correction}.')
            n_significant = np.sum(data_corrected != 0)
            if n_significant == 0:
                data_corrected = np.full_like(data_corrected, np.nan)

            fname = op.join(avg_dir, f'{independent_variable}_{var_name}_{correction}.npy')
            np.save(fname, data_corrected)

            if var_name == 'pearsonr_linear' and independent_variable == 'age':
                if fband in ['beta', 'delta']:
                    vmin, vmax = -0.3, 0.3
                else:
                    vmin, vmax = -0.25, 0.25
            elif var_name == 'pearsonr_quadratic' and independent_variable == 'age':
                vmin, vmax = -0.05, 0.05
            else:
                vmin = np.round(-np.max(np.abs(data_corrected)), 2)
                vmax = np.round(np.max(np.abs(data_corrected)), 2)

            if np.isnan(vmin) or np.isnan(vmax):
                vmin, vmax = -0.25, 0.25

            coef_to_label = dict(
                pearsonr_linear="Pearson $\\mathrm{\\rho}$",
                pearsonr_partial="Pearson $\\mathrm{\\rho}$",
                pearsonr_quadratic="$\\mathrm{sign(\\beta_{x^2})R^2}$",
            )

            circle_kwargs = dict(
                parcellation=PARC_VIZ,
                vmin=vmin,
                vmax=vmax,
                colormap='PiYG_r',
                interp_colormap=dict(order=4, diverging=True),
                n_lines=n_significant,
                fontsize_title=8,
                fontsize_colorbar=6,
                colorbar_size=0.35,
                colorbar_label=coef_to_label[var_name],
                node_width=3,
                node_linewidth=0.2,
                linewidth=0.5,
                fontsize_names=5,
                figsize=(4.65 * CM, 4.45 * CM)
            )

            figures.append(visualize_connectivity_circular(
                fname,
                op.join(fig_dir, f'{var_name}_{correction}_{independent_variable}_connectivity.svg'),
                RECON_DIR,
                'fsaverage',
                title=f"{VARNAME_TO_TITLE[var_name]}\n({VARNAME_TO_TITLE[independent_variable]}, {method.upper()})",
                padding=7,
                names='grouped',
                **circle_kwargs
            ))
            visualize_connectivity_circular(
                fname,
                op.join(fig_dir, f'{var_name}_{correction}_{independent_variable}_connectivity_freq_in_title.svg'),
                RECON_DIR,
                'fsaverage',
                title=f"{FBAND_TO_FREQS[fband]}",
                padding=0,
                names=False,
                **circle_kwargs
            )
            visualize_connectivity_circular(
                fname,
                op.join(fig_dir, f'{var_name}_{correction}_{independent_variable}_connectivity_no_title.svg'),
                RECON_DIR,
                'fsaverage',
                title="",
                padding=0,
                names=False,
                **circle_kwargs
            )
            captions.append(f"{method.upper()} ~ {independent_variable}, {var_name}, {correction}, alpha={ALPHA}, vmin={vmin},"
                            f"vmax={vmax}, n_significant_edges={np.sum(data_corrected != 0)}")
    return figures, captions


def significant_str(pvalue):
    if pvalue < 0.001:
        return '***'
    elif pvalue < 0.01:
        return '**'
    elif pvalue < 0.05:
        return '*'
    else:
        return ''

def visualize_averaged_connectivity(method: str, fband: str, strength: bool = True, lobes: bool = False):
    print(f"Visualizing averaged connectivity, {fband} band, {method}...")
    figures = []
    captions = []
    mode = 'strength' if strength else 'degree'
    avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-connectivity-measures',
                      f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{mode}')
    fig_dir = op.join(FIGURES_DIR, 'cohort-averaged-connectivity-measures',
                      f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{mode}')
    os.makedirs(fig_dir, exist_ok=True)
    min_connectivity = np.inf
    max_connectivity = 0
    for age_min in AGE_DECADES:
        age_max = age_min + 9

        if lobes:
            averaged_connectivity_fname = op.join(
                avg_dir, f'connectivity-matrix_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_lobes_age_{age_min}-{age_max}.npy')
        else:
            averaged_connectivity_fname = op.join(
                avg_dir, f'connectivity-matrix_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_averaged_age_{age_min}-{age_max}.npy')
        con = np.load(averaged_connectivity_fname)
        if lobes:
            min_connectivity = value if (value := np.sort(con.flatten())[-30]) < min_connectivity else min_connectivity
        else:
            #min_connectivity = value if (value := np.sort(con.flatten())[
        # -n_lines]) < min_connectivity else min_connectivity
            min_connectivity = value if ((value := np.min(con[con != 0])) <
                                         min_connectivity) else min_connectivity
        max_connectivity = value if (value := np.max(con)) > max_connectivity else max_connectivity

    if method == 'aec':
        vmin = 0
        vmax = 0.15
    else:
        vmin = np.round(min_connectivity, 2)
        vmax = np.round(max_connectivity, 2)

    for age_min in AGE_DECADES:
        age_max = age_min + 9
        averaged_connectivity_fname = op.join(
            avg_dir, f'connectivity-matrix_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_averaged_age_{age_min}-{age_max}.npy')
        n_nodes = np.load(averaged_connectivity_fname, mmap_mode='r').shape[0]
        n_lines = n_nodes * (n_nodes - 1) // 2  # Show all
        averaged_connectivity_fig_fname = op.join(
            fig_dir, f'connectivity-circle_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_averaged_age_{age_min}-{age_max}.svg')
        circle_kwargs=dict(
            parcellation=PARC_VIZ,
            title=f'{age_min}–{age_max} y.',
            vmin=vmin,
            vmax=vmax,
            colormap='magma',
            n_lines=n_lines,
            names=False,
            padding=0,
            fontsize_title=9,
            fontsize_colorbar=6,
            colorbar_size=0.35,
            colorbar_label=method.upper(),
            node_width=3,
            node_linewidth=0.2,
            linewidth=0.5,
            fontsize_names=5
        )
        figures.append(visualize_connectivity_circular(averaged_connectivity_fname,
                                                       averaged_connectivity_fig_fname,
                                                       RECON_DIR,
                                                       'fsaverage',
                                                       figsize=(4.45 * CM, 4.45 * CM),
                                                       **circle_kwargs))
        circle_kwargs.update(dict(colorbar=False, fontsize_title=8))
        visualize_connectivity_circular(averaged_connectivity_fname,
                                        averaged_connectivity_fig_fname.replace('.svg', '_no_title.svg'),
                                        RECON_DIR,
                                        'fsaverage',
                                        figsize=(2.2 * CM, 2.5 * CM),
                                        **circle_kwargs)
        captions.append(f'Age group {age_min}-{age_max}, vmin: {min_connectivity}, vmax: {max_connectivity}')

    # This does not work properly, the plot gets removed from the report too
    # fig = figures[0]
    # fig.axes[0].remove()
    # fig.savefig(averaged_connectivity_fig_fname.replace('.svg', '_colorbar.svg'))

    return figures, captions


def visualize_averaged_degree(method: str, fband: str, strength: bool = True):
    print(f"Visualizing averaged degree, {fband} band, {method}...")
    figures = []
    captions = []
    kind = 'strength' if strength else 'degree'
    avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-connectivity-measures',
                      f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{kind}')
    fig_dir = op.join(FIGURES_DIR, 'cohort-averaged-connectivity-measures',
                      f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{kind}')
    os.makedirs(fig_dir, exist_ok=True)
    min_degree = np.inf
    max_degree = 0
    for age_min in AGE_DECADES:
        age_max = age_min + 9
        average_degree_fname = op.join(avg_dir,
                            f'{kind}-map_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_age_{age_min}-{age_max}.npy')
        average_degree = np.load(average_degree_fname)
        average_degree = average_degree / len(average_degree)
        min_degree = value if (value := np.min(average_degree)) < min_degree else min_degree
        max_degree = value if (value := np.max(average_degree)) > max_degree else max_degree
    clim = {'kind': 'value', 'lims': [min_degree, np.mean([min_degree, max_degree]), max_degree]}
    clim['lims'] = [np.round(value, decimals=3) for value in clim['lims']]

    for age_min in AGE_DECADES:
        age_max = age_min + 9
        average_degree_fname = op.join(avg_dir,
                                       f'{kind}-map_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_age_{age_min}-{age_max}.npy')
        average_degree = np.load(average_degree_fname)
        average_degree = average_degree / len(average_degree)  # Normalize degree/strength by the number of labels
        degree_map_fname = op.join(
            fig_dir, f'{kind}-map_{SRC_MODE}_{CON_MODE}_{fband}_{method}_n_cycles_{N_CYCLES_STR}_{PARC_VIZ}_age_{age_min}-{age_max}.png')
        stc = numpy_to_stc(average_degree, parc=PARC_VIZ, subjects_dir=RECON_DIR)

        figures.append(visualize_source_estimate(stc,
                                                 degree_map_fname,
                                                 RECON_DIR,
                                                 'fsaverage',
                                                 colorbar_label=f"Node {kind.capitalize()}",
                                                 backend='pyvistaqt',
                                                 colormap='magma',
                                                 clim=clim,
                                                 title=f'{age_min}–{age_max} y.',
                                                 transparent=False,
                                                 title_fontsize=8,
                                                 colorbar_fontsize=6,
                                                 figsize=(5.93 * CM, 3.8 * CM)))
        captions.append(f'Age group {age_min}-{age_max}, vmin: {min_degree}, vmax: {max_degree}')
    return figures, captions


def visualize_averaged_power(fband: str, db_trans=True):
    print(f"Visualizing averaged power, {fband} band ...")
    figures = []
    captions = []
    avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-power', f'{SRC_MODE}', f'{fband}_band')
    fig_dir = op.join(FIGURES_DIR, 'cohort-averaged-power', f'{SRC_MODE}', f'{fband}_band')
    os.makedirs(fig_dir, exist_ok=True)
    min_power = np.inf
    max_power = -np.inf
    for age_min in AGE_DECADES:
        age_max = age_min + 9
        avg_power_fname = op.join(avg_dir,
                                  f'avg_power_{SRC_MODE}_{fband}_{PARC_VIZ}_age_{age_min}-{age_max}.npy')
        avg_power = np.load(avg_power_fname)
        avg_power_viz_fname = op.join(avg_dir,
                                      f'avg_power_{SRC_MODE}_{fband}_{PARC_VIZ}_age_{age_min}-{age_max}_viz')
        avg_power = 10 * np.log10(avg_power) if db_trans else avg_power
        min_power = value if (value := np.min(avg_power)) < min_power else min_power
        max_power = value if (value := np.max(avg_power)) > max_power else max_power

        avg_power = numpy_to_stc(avg_power, PARC_VIZ, subjects_dir=RECON_DIR)
        avg_power.save(avg_power_viz_fname, overwrite=True)

    clim = {'kind': 'value', 'lims': [min_power, np.mean([min_power, max_power]), max_power]}
    for age_min in AGE_DECADES:
        age_max = age_min + 9
        avg_power_fname = op.join(avg_dir,
                                  f'avg_power_{SRC_MODE}_{fband}_{PARC_VIZ}_age_{age_min}-{age_max}_viz')
        avg_power_fig_fname = op.join(
            fig_dir, f'avg_power_{SRC_MODE}_{fband}_{PARC_VIZ}_age_{age_min}-{age_max}.png')
        figures.append(visualize_source_estimate(avg_power_fname,
                                                 avg_power_fig_fname,
                                                 RECON_DIR,
                                                 'fsaverage',
                                                 colorbar_label='PSD (dB)' if db_trans else 'PSD (AU)',
                                                 backend='pyvistaqt',
                                                 colormap='magma',
                                                 clim=clim,
                                                 transparent=False,
                                                 title_fontsize=9,
                                                 colorbar_fontsize=6,
                                                 figsize=(5.93 * CM, 3.8 * CM),
                                                 ))
        captions.append(f'Age group {age_min}-{age_max}')
    return figures, captions


def visualize_averaged_psd():
    print("Visualizing averaged PSD ...")
    figures = []
    captions = []
    avg_dir = op.join(AVERAGE_DIR, 'cohort-averaged-power', f'{SRC_MODE}')
    fig_dir = op.join(FIGURES_DIR, 'cohort-averaged-power', f'{SRC_MODE}')
    os.makedirs(fig_dir, exist_ok=True)
    for age_min in AGE_DECADES:
        age_max = age_min + 9
        psd_fname = op.join(avg_dir,
                            f'avg_power_{SRC_MODE}_{PARC_VIZ}_age_{age_min}-{age_max}.npy')
        psd = np.load(psd_fname)
        psd = np.mean(psd, axis=0)  # Average across labels
        psd_fig_fname = op.join(
            fig_dir,  f'psd_{SRC_MODE}_age_{age_min}-{age_max}.png')
        if age_min == AGE_DECADES[0]:
            vmin = np.min(psd)
            vmax = np.max(psd)

        figures.append(visualize_psd(psd,
                                     FREQS,
                                     psd_fig_fname,
                                     'fsaverage',
                                     db_trans=False,
                                     vmin=vmin,
                                     vmax=vmax))
        captions.append(f'Age group {age_min}–{age_max}')
    return figures, captions


def visualize_labelwise_regression(method: str, fband: str, strength: bool = True):
    print(f"Visualizing labelwise regressions, {fband} band, {method}...")
    figures = []
    captions = []
    mode = 'strength' if strength else 'degree'
    reg_dir = op.join(AVERAGE_DIR, 'regression-analysis', f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{mode}')
    fig_dir = op.join(FIGURES_DIR, 'regression-analysis', f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}_{mode}')
    os.makedirs(fig_dir, exist_ok=True)

    variable_pairs = [('power', 'degree'), ('age', 'degree'), ('age', 'power'),
                      ('age', 'ct'), ('degree', 'ct'), ('power', 'ct')]

    cognitive_score_names = ['cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']
    for score in cognitive_score_names:
        variable_pairs.append((score, 'degree'))
        variable_pairs.append((score, 'ct'))
        variable_pairs.append((score, 'power'))

    coefs = dict(
        corr=['pearsonr_linear', 'pearsonr_quadratic'],
        partial_age_corr=['pearsonr_linear']
    )
    coef_to_label = dict(
        pearsonr_linear="Pearson $\\mathrm{\\rho}$",
        pearsonr_quadratic="$\\mathrm{sign(\\beta_{x^2})R^2}$",
    )
    reg_to_title = dict(
        corr="Correlation analysis",
        partial_age_corr="Partial correlation analysis"
    )
    for reg_type in ['corr', 'partial_age_corr']:
        for xname, yname in variable_pairs:
            if reg_type == 'partial_age_corr' and (xname == 'age' or yname == 'age'):
                continue
            reg_data_fname = op.join(reg_dir, f'{xname}_{yname}_{reg_type}_labels.csv')
            reg_data = pd.read_csv(reg_data_fname)
            for coef in coefs[reg_type]:
                print(f"Plotting {reg_type}, {coef}, {reg_data_fname}")
                reg_significant = reg_data[coef].where((reg_data[f'corrected_pvalue_{coef}'] < ALPHA) &
                                                       (reg_data[f'corrected_pvalue_{coef}'] > 0), 0)
                reg_significant_stc = numpy_to_stc(reg_significant.to_numpy(), PARC_VIZ,
                                                   subjects_dir=RECON_DIR)
                reg_significant_stc_fname = reg_data_fname.replace('.csv', f'_{coef}')
                reg_significant_stc.save(reg_significant_stc_fname, overwrite=True)
                reg_fig_fname = op.join(fig_dir, f'{xname}_{yname}_{reg_type}_{coef}.svg')
                if len(np.flatnonzero(reg_significant)) == 0:
                    print("All are zero", reg_data_fname)
                else:
                    figures.append(visualize_source_estimate(reg_significant_stc_fname,
                                                             reg_fig_fname,
                                                             RECON_DIR,
                                                             'fsaverage',
                                                             colorbar_label=coef_to_label[coef],
                                                             backend='pyvistaqt',
                                                             colormap='PiYG_r',
                                                             clim='symmetric',
                                                             transparent=False,
                                                             title_fontsize=8,
                                                             colorbar_fontsize=6,
                                                             figsize=(5.93 * CM, 3.8 * CM),
                                                             ))
                    captions.append(f'ROI-level {reg_to_title[reg_type]}: '
                                    f'{xname} ({VARNAME_TO_TITLE[xname]}) ~ {yname} ({VARNAME_TO_TITLE[yname]})')
    return figures, captions


def visualize_connectivity_heatmap(method: str, fband: str, fmin: float, fmax: float):
    heatmap_dir = op.join(AVERAGE_DIR, 'age-freq-heatmap', f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}')
    fig_dir = op.join(FIGURES_DIR, 'age-freq-heatmap', f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}')
    os.makedirs(fig_dir, exist_ok=True)
    hm = xr.open_dataset(op.join(heatmap_dir, f'heatmap_age_freq_{fmin:.0f}-{fmax:.0f}.nc'))
    fig, ax = plt.subplots(figsize=(7, 5))
    xv, yv = np.meshgrid(hm.age, hm.freq)
    s = ax.pcolormesh(xv, yv, np.log(hm.connectivity.T), shading='gouraud', cmap='Reds')
    ax.set_xlabel('Age (years)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xticks(np.arange(np.min(hm.age), np.max(hm.age), 5))
    for x in [4, 7, 13]:
        ax.hlines(x, np.min(hm.age), np.max(hm.age), color='white', alpha=0.8, linewidth=2.)
    fig.colorbar(s, label='$log_{10}(GS)$')
    ax.set_title(f'{method.upper()}')
    ax.semilogy()
    fig.tight_layout()
    fig.savefig(op.join(fig_dir, f'heatmap_age_freq_{fmin:.0f}-{fmax:.0f}.png'))
    caption = f'Connectivity ({method})'
    return fig, caption


def plot_correlation_spectrum(x, y, order='linear'):
    """Make a correlation spectrum plot between vars x and y."""
    # Read the data
    corr_dir = op.join(AGGREGATE_DIR, 'correlation_spectra')
    data = pd.read_csv(op.join(corr_dir, f'{x}_{y}_{order}.csv'), index_col=0)

    # Make the plot
    # Plot real correlations and surrogates (use blue for real correlations and gray for surrogates)
    # Plot confidence intervals using same color but lower alpha
    # Plot significance markers as necessary
    freqs = data.index.to_numpy()
    fig, ax = plt.subplots(figsize=(5.9*CM, 4.5*CM))
    ax.plot(freqs, data['r_obs'], label='Real', linewidth=1)
    ax.fill_between(freqs, data['r_obs_ci0'], data['r_obs_ci1'], alpha=0.2)
    ax.plot(freqs, data['r_surrogate_mean'], c='tab:gray', label='Surrogate', linewidth=1)
    ax.fill_between(freqs, data['r_surrogate_ci0'], data['r_surrogate_ci1'], color='tab:gray', alpha=0.2)
    ax.semilogx()
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
    ax.set_xticklabels([1, 2, 3, 5, 10, 20, 50, 100])
    ax.set_xlim(left=min(freqs) - 0.1 * min(freqs), right=max(freqs) + 0.1 * max(freqs))
    ax.set_xlabel('Frequency (Hz)')
    if order == 'linear':
        ax.set_ylabel("Pearson $\\rho$")
    elif order == 'quadratic':
        ax.set_ylabel("sign$(\\beta_{x^2})R^2$")

    ax.set_ylim(1.1 * min(data['r_obs_ci0']), 1.1 * max(data['r_obs_ci1']))

    # Add significance markers
    for i in range(len(freqs) - 1):
        if data['corrected_p'].iloc[i] < 0.05 and data['corrected_p'].iloc[i + 1] < 0.05:
            xmax = freqs[i + 1] if i == len(freqs) - 2 else np.mean([freqs[i + 1], freqs[i + 2]])
            xmin = freqs[0] if i == 0 else np.mean([freqs[i], freqs[i - 1]])
            yval = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.06 + ax.get_ylim()[0]
            ax.hlines(yval, xmin, xmax, linewidths=2, colors='k')
    ax.hlines(y=0.15, xmin=0.05, xmax=0.08, linewidths=2, colors='k', transform=ax.transAxes)
    ax.annotate("$\\mathrm{p_{FDR}} < 0.05$", xy=(0.09, 0.13), xycoords='axes fraction',
                xytext=(0.09, 0.13), textcoords='axes fraction')

    ax.legend(loc=(0.65, 0.15), borderaxespad=0., framealpha=0)
    x_name = VARNAME_TO_TITLE[x]
    y_name = VARNAME_TO_TITLE[y]
    ax.set_title(f'{order.capitalize()} correlation\n({x_name}, {y_name})')
    fig.tight_layout()

    # Return the figure and caption
    caption = f'{order.capitalize()} correlation between {x_name} and {y_name}'
    return fig, caption


def visualize_correlation_spectra(report):
    # Create and add a figure to the report corresponding to each pair of correlated variables
    # Define variable pairs
    pairs = [('age', 'psd'), ('ct', 'psd')]
    cognitive_score_names = ['cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']

    for method in METHODS:
        pairs.append(('age', f'gs_{method}'))
        pairs.append(('psd', f'gs_{method}'))
        pairs.append(('ct', f'gs_{method}'))

    for score in cognitive_score_names:
        pairs.append([score, 'psd'])
        for method in METHODS:
            pairs.append((score, f'gs_{method}'))

    correlation_figure_dir = op.join(FIGURES_DIR, 'correlation_spectra',
                                     f'{SRC_MODE}_{CON_MODE}_{N_CYCLES_STR}_{PARC_VIZ}')
    os.makedirs(correlation_figure_dir, exist_ok=True)

    for order in ['linear', 'quadratic']:
        for x, y in pairs:
            fig, caption = plot_correlation_spectrum(x, y, order=order)
            fig_fname = op.join(correlation_figure_dir, f'{x}_{y}_{order}_correlation_spectrum.svg')
            fig.savefig(fig_fname)

            report.add_figure(
                fig,
                caption,
                section=f'Correlation spectrum ({order})',
                tags=[order, x, y]
            )
            plt.close(fig)  # The report has already rendered the figure

    return report

def main():
    parser = argparse.ArgumentParser(
        description='Visualize group-level connectivity statistics of the Cam-CAN dataset.')
    parser.add_argument('--degree', help='Use degree instead of node strength for visualization.', action='store_true',
                        default=False)
    args = parser.parse_args()

    strength = not args.degree
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    start_time = time.time()
    report = mne.Report(title=f'Broadband connectivity results')
    report = visualize_correlation_spectra(report)
    report.save(op.join(REPORT_DIR, f'results_broadband_{SRC_MODE}_{CON_MODE}_n_cycles_{N_CYCLES_STR}.html'), overwrite=True)

    for fband in FBANDS:
        for method in METHODS:
            report = mne.Report(title=f"{fband.capitalize()} band {method} connectivity results.")
            if PARC_VIZ:
                connectivity_figures, connectivity_captions = visualize_averaged_connectivity(method, fband,
                                                                                              strength=strength)
                report.add_figure(connectivity_figures, f'{fband.capitalize()} band connectivity',
                                  caption=connectivity_captions, tags=[f'{method}-avg'])
                del connectivity_figures, connectivity_captions
                plt.close('all')  # The report has already rendered the figures

                independent_variables = ['age'] #'cattell', 'benton', 'vstm', 'rtsimple', 'rtchoice', 'motor', 'force']
                for iv in independent_variables:
                    connectivity_shift_figures, connectivity_shift_captions = visualize_connectivity_shift(
                        method, fband, independent_variable=iv)
                    report.add_figure(connectivity_shift_figures, f'{iv} ~ {fband} band connectivity',
                                      caption=connectivity_shift_captions, tags=[f'{method}-{iv}-circle'])
                    plt.close('all')  # The report has already rendered the figures
                degree_figures, degree_captions = visualize_averaged_degree(method, fband, strength=strength)
                report.add_figure(degree_figures, f'{fband.capitalize()} band {"strength" if strength else "degree"} map',
                                  caption=degree_captions, tags=[f'{method}-degree'])
                del degree_figures, degree_captions
                plt.close('all')  # The report has already rendered the figures

            psd_figures, psd_captions = visualize_averaged_psd()
            report.add_figure(psd_figures, "PSD", caption=psd_captions, tags=['psd'])
            plt.close('all')  # The report has already rendered the figures

            power_figures, power_captions = visualize_averaged_power(fband)
            report.add_figure(power_figures, f'{fband.capitalize()} band power',
                              caption=power_captions, tags=[f'{method}-avg-power'])
            del power_figures, power_captions
            plt.close('all')  # The report has already rendered the figures

            labelwise_reg_figures, labelwise_reg_captions = visualize_labelwise_regression(method, fband,
                                                                                           strength=strength)
            for fig, caption in zip(labelwise_reg_figures, labelwise_reg_captions):
                report.add_figure(fig, caption, tags=[f'{method}-labelwise-regression'])
            del labelwise_reg_figures, labelwise_reg_captions
            plt.close('all')  # The report has already rendered the figures

            report.save(op.join(REPORT_DIR, f'results_{method}_{fband}_band_{SRC_MODE}_{CON_MODE}_n_cycles_{N_CYCLES_STR}.html'),
                        overwrite=True)
            del report

    print(f"Total time: {time.time() - start_time:.2f} seconds")
if __name__ == '__main__':
    main()
