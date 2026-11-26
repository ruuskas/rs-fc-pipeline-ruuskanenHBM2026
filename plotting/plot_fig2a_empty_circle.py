"""Create a figure showing an empty connectivity circle with a parcellation reference legend."""

#%% Import stuff and configure
import os


import matplotlib.pyplot as plt
from mne.viz import Brain
import numpy as np
import seaborn as sns

from plot_config import CM, FIGURE_DIR, STYLE_FILE, SUBJECTS_DIR, TMP_DIR
from connectivity_pipeline.pipeline.visualize import visualize_connectivity_circular

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)

os.makedirs(TMP_DIR, exist_ok=True)


#%% Plot empty connectivity circle with the legend

empty_con = np.full((90, 90), np.nan)
con_fname = TMP_DIR / "empty_con.npy"
np.save(con_fname, empty_con)
fig = plt.figure(figsize=(28*CM, 8*CM))
con_fig_fname = FIGURE_DIR / "empty_con_abbrev.svg"

fig = visualize_connectivity_circular(
    con_fname,
    con_fig_fname,
    SUBJECTS_DIR,
    'fsaverage',
    parcellation='aparc_nimeg',
    title='',
    colormap='magma',
    n_lines=300,
    names='grouped_combined',
    padding=0,
    fontsize_title=6,
    fontsize_colorbar=6,
    colorbar_size=0.01,
    node_width=3,
    node_linewidth=0.2,
    linewidth=0.5,
    fontsize_names=6,
    fig=fig,
    vmin=0.2,
    vmax=0.4,
    colorbar_label='',
    colorbar=False,
    legend=True
)
fig.savefig(con_fig_fname.with_suffix('.png'))

#%% Plot parcellation reference without parcel borders

fig, axs = plt.subplots(2, 2, gridspec_kw={'wspace': 0, 'hspace': 0.15}, figsize=(5.5*CM, 4*CM),
                        subplot_kw={'frame_on': False, 'fc': 'white'})
images = []
for view in ['lat', 'med']:
    for hemi in ['lh', 'rh']:
        brain = Brain('fsaverage',
                      subjects_dir=SUBJECTS_DIR,
                      cortex='low_contrast',
                      surf='inflated',
                      background='white',
                      views=view, hemi=hemi)
        brain.add_annotation('aparc_nimeg', borders=False)
        images.append(brain.screenshot())
        brain.close()
for ax, img in zip(axs.flat, images):
    nonwhite_pix = (img != 255).any(-1)
    nonwhite_row = nonwhite_pix.any(1)
    nonwhite_col = nonwhite_pix.any(0)
    img = img[nonwhite_row][:, nonwhite_col]
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.imshow(img)
fig.savefig(FIGURE_DIR / f'aparc_nimeg_noborders.svg')
fig.savefig(FIGURE_DIR / f'aparc_nimeg_noborders.png')
