
from pathlib import Path

import matplotlib.pyplot as plt
import mne
from nilearn.plotting import plot_connectome
import numpy as np

from plot_config import AVERAGE_DIR, CON_MODE, FIGURE_DIR, N_CYCLES_STR, PARC_VIZ, PLOT_FBANDS, SRC_MODE, SUBJECTS_DIR
from connectivity_pipeline.pipeline.visualize import _interp_colormap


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


method = 'aec'
method_str = '_aec' if method == 'aec' else ''
for fband in PLOT_FBANDS:
    for order in ['linear', 'quadratic']:
        con_fname = (Path(AVERAGE_DIR) / 'largest-shift' /
                     f'{SRC_MODE}_{CON_MODE}_{fband}_band_{method}_n_cycles_{N_CYCLES_STR}' /
                     f'age_pearsonr_{order}_fdrbh.npy')
        con = np.load(con_fname)
        n_significant = np.sum(con != 0)
        con = con + con.T

        # Use same colormap and normalization as for circles
        cmap = _interp_colormap('PiYG_r', 3, diverging=True)

        fig = plt.figure()
        disp = plot_connectome(con,
                               centroids,
                               node_color=label_colors,
                               node_size=25,
                               edge_cmap=cmap,
                               edge_vmin=_vlims(fband, order)[0],
                               edge_vmax=_vlims(fband, order)[1],
                               edge_threshold=edge_threshold[order] if np.max(con) > 0 else None,
                               display_mode='ortho',
                               figure=fig,
                               annotate=False,
                               black_bg=False,
                               colorbar=False,
                               output_file=FIGURE_DIR / f'{fband}_{order}'
                                                        f'{method_str}_glassbrain.svg')
