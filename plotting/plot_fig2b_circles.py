
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import networkx as nx
import numpy as np
import seaborn as sns

from plot_config import (AVERAGE_DIR, CM, CON_MODE, FIGURE_DIR, N_CYCLES_STR, PARC_VIZ, PLOT_FBANDS, SRC_MODE, STYLE_FILE,
                         SUBJECTS_DIR)
from connectivity_pipeline.pipeline.visualize import visualize_connectivity_circular


sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)


# Load parcellation and find centroids of labels -> to MNI coordinates
labels = mne.read_labels_from_annot('fsaverage', parc=PARC_VIZ, subjects_dir=SUBJECTS_DIR, sort=False)
labels = [label for label in labels if 'unknown' not in label.name]
label_colors = [label.color for label in labels]
subject = 'fsaverage'
centroids = [label.center_of_mass() for label in labels]
hemis = np.array(len(labels) // 2 * [0] + len(labels) // 2 * [1])
centroids = mne.vertex_to_mni(centroids, hemis, subject, subjects_dir=SUBJECTS_DIR)

def _vlims(fband, order):
    """Colour limits of the edges (the same for every band)."""
    if order == 'linear':
        return -0.3, 0.3
    elif order == 'quadratic':
        return -0.05, 0.05
    raise ValueError(f'Unknown order {order!r} (band {fband}).')


edge_threshold = dict(
    linear=0.2,
    quadratic=0.04
)


method = 'wpli'
mst = False
mst_str = '_mst' if mst else ''
method_str = '_aec' if method == 'aec' else ''
for fband in PLOT_FBANDS:
    for order in ['linear', 'quadratic']:
        con_fname = (Path(AVERAGE_DIR) / 'largest-shift' /
                     f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}' /
                     f'age_pearsonr_{order}_fdrbh.npy')
        con = np.load(con_fname)

        if mst:
            G = nx.from_numpy_array(con, edge_attr='weight')
            T = nx.maximum_spanning_tree(G, weight='weight', ignore_nan=True)
            con = nx.to_numpy_array(T)
            con_fname = con_fname.with_name(con_fname.stem + '_mst.npy')
            np.save(con_fname, con)

        n_significant = np.sum(con != 0)

        coef_to_label = dict(
            pearsonr_linear="Pearson $\\mathrm{\\rho}$",
            pearsonr_partial="Pearson $\\mathrm{\\rho}$",
            pearsonr_quadratic="$\\mathrm{sign(\\beta_{x^2})R^2}$",
        )

        circle_kwargs = dict(
            parcellation=PARC_VIZ,
            vmin=_vlims(fband, order)[0],
            vmax=_vlims(fband, order)[1],
            colormap='PiYG_r',
            interp_colormap=dict(order=3, diverging=True),
            n_lines=n_significant,
            fontsize_title=8,
            fontsize_colorbar=6,
            colorbar_size=0.35,
            colorbar_label=coef_to_label[f'pearsonr_{order}'],
            node_width=3,
            node_linewidth=0.2,
            linewidth=0.5,
            fontsize_names=5,
            figsize=(4.65 * CM, 4.45 * CM)
        )

        fig = visualize_connectivity_circular(
            con_fname,
            FIGURE_DIR / f'{fband}_{order}_age'
                         f'{method_str}_fdrbh_connectivity_circle{mst_str}.svg',
            SUBJECTS_DIR,
            'fsaverage',
            title="",
            padding=0,
            names=False,
            **circle_kwargs
        )
