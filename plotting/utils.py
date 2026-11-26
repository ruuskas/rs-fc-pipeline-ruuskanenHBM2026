import mne
import numpy as np
import matplotlib.colors as colors
import matplotlib.pyplot as plt
from colorspacious import cspace_convert


def symmetric_perceptual_diverging_stretch(
    base_cmap,
    n=256,
    midpoint=0.5,
    gamma=0.6,
):
    """
    Symmetric perceptual stretch of a diverging colormap,
    keeping midpoint fixed and stretching both tails.
    """
    # Sample base colormap
    x = np.linspace(0, 1, n)
    rgb = base_cmap(x)[:, :3]

    # Convert to CAM02-UCS
    cam = cspace_convert(rgb, "sRGB1", "CAM02-UCS")

    mid = int(midpoint * n)

    cam_neg = cam[:mid]
    cam_mid = cam[mid:mid+1]
    cam_pos = cam[mid+1:]

    # Negative side: stretch away from midpoint
    t_neg = np.linspace(0, 1, len(cam_neg))
    t_neg_stretched = 1 - (1 - t_neg) ** gamma

    cam_neg_stretched = np.vstack([
        np.interp(t_neg_stretched, t_neg, cam_neg[:, i])
        for i in range(3)
    ]).T

    # Positive side: stretch away from midpoint
    t_pos = np.linspace(0, 1, len(cam_pos))
    t_pos_stretched = t_pos ** gamma

    cam_pos_stretched = np.vstack([
        np.interp(t_pos_stretched, t_pos, cam_pos[:, i])
        for i in range(3)
    ]).T

    # Recombine
    cam_new = np.vstack([
        cam_neg_stretched,
        cam_mid,
        cam_pos_stretched
    ])

    # Back to RGB
    rgb_new = cspace_convert(cam_new, "CAM02-UCS", "sRGB1")
    rgb_new = np.clip(rgb_new, 0, 1)

    return colors.ListedColormap(
        rgb_new,
        name="PiYG_r_symmetric_perceptual"
    )


def nan_unknowns_in_stc(stc, subjects_dir, subject='fsaverage',
                         parc='aparc_nimeg'):
    labels = mne.read_labels_from_annot(
        subject,
        parc=parc,
        subjects_dir=subjects_dir,
    )
    labels_unknown = [label for label in labels if
                      'unknown' in label.name]
    labels_unknown = (
        [label.vertices for label in labels_unknown if
         label.hemi == 'lh'] +
        [label.vertices for label in labels_unknown if
         label.hemi == 'rh'])
    stc.expand(labels_unknown)
    stc.data[
        stc.data == 0] = np.nan
    return stc


def set_colormap_alpha(cmap, alpha):
    if isinstance(cmap, str):
        cmap = plt.colormaps[cmap]
    if not isinstance(cmap, colors.ListedColormap):
        cmap_colors = cmap(np.linspace(0, 1, 256))
        cmap = colors.ListedColormap(cmap_colors, name=cmap.name + '_alpha')
    else:
        cmap_colors = np.zeros((cmap.N, 4))
        cmap_colors[:, :3] = cmap.colors
    cmap_colors[:, 3] = alpha
    cmap.colors = cmap_colors
    return cmap
