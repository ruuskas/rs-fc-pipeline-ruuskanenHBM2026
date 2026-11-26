"""Create a figure showing an empty connectivity circle with a parcellation reference legend."""

#%% Import stuff and configure
import os
import os.path as op


import matplotlib.pyplot as plt
import matplotlib as mpl
import mne
import numpy as np
import seaborn as sns

from plot_config import BIDS_DIR, CM, EXAMPLE_SUBJECT, FIGURE_DIR, STYLE_FILE, SUBJECTS_DIR, TMP_DIR
from connectivity_pipeline.pipeline.visualize import visualize_connectivity_circular

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)

os.makedirs(TMP_DIR, exist_ok=True)
subject = EXAMPLE_SUBJECT
raw = mne.io.read_raw_fif(BIDS_DIR / f"derivatives/maxfilter/{subject}/meg/{subject}_task-rest_proc-tsss_meg.fif")


#%% Plot sensor layout for panel A

trans_fname = BIDS_DIR / f'processed/analysis/{subject}/trans/{subject}-trans.fif'
bem = mne.read_bem_surfaces(SUBJECTS_DIR / f"{subject}/bem/{subject}-head.fif")
fig = mne.viz.plot_alignment(info=raw.info, trans=trans_fname, subject=subject, subjects_dir=SUBJECTS_DIR,
                             surfaces=dict(head=0.3, pial=0.8), meg=dict(helmet=0.1, sensors=0.3), dig=False,
                             bem=bem, sensor_colors='tab:green')
fig.plotter.set_background('white')
mne.viz.set_3d_view(fig,
                    azimuth=50,
                    elevation=70,
                    roll=-110,
                    distance=0.6,
                    focalpoint=(0, 0, 0))
fig.plotter.screenshot(FIGURE_DIR / 'sensor_alignment.png')
fig.plotter.close()

#%%

for orientation in ["coronal", "axial", "sagittal"]:
    bem_fig = mne.viz.plot_bem(subject, subjects_dir=SUBJECTS_DIR, brain_surfaces=None, show_orientation=False,
                               slices=[100], show_indices=False, orientation=orientation)
    bem_fig.savefig(FIGURE_DIR / f'{subject}_bem_{orientation}.png')

#%% Open raw data plot for example trace screenshot

raw.plot(start=100, duration=5, n_channels=5, color='k', lowpass=100, highpass=1, show_scrollbars=False)

#%% Plot parcellations
for parc_viz in ['aparc_nimeg', 'aparc_sub_nimeg']:
    fig, axs = plt.subplots(2, 2, gridspec_kw={'wspace': 0, 'hspace': 0.15}, figsize=(5.5*CM, 4*CM),
                            subplot_kw={'frame_on': False, 'fc': 'white'})
    images = []
    for view in ['lat', 'med']:
        for hemi in ['lh', 'rh']:
            brain = mne.viz.Brain('fsaverage',
                                  subjects_dir=SUBJECTS_DIR,
                                  cortex=[(1, 1, 1), (0.85, 0.85, 0.85)],
                                  surf='inflated',
                                  background='white',
                                  views=view, hemi=hemi)
            brain.add_annotation(parc_viz, borders=False)
            brain.add_annotation(parc_viz, borders=True, color='k', alpha=0.6)
            images.append(brain.screenshot())
            brain.close()
    for ax, img in zip(axs.flat, images):
        nonwhite_pix = (img != 255).any(-1)
        nonwhite_row = nonwhite_pix.any(1)
        nonwhite_col = nonwhite_pix.any(0)
        img = img[nonwhite_row][:, nonwhite_col]
        ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
        ax.imshow(img)
    fig.savefig(FIGURE_DIR / f'{parc_viz}.svg')
    fig.savefig(FIGURE_DIR / f'{parc_viz}.png', dpi=300)

#%% Plot source space
subject = EXAMPLE_SUBJECT
fwd = mne.read_forward_solution(f'{BIDS_DIR}/processed/analysis/{subject}/forward/{subject}_task-rest_proc-tsss_meg-fwd.fif')
trans = mne.read_trans(f'{BIDS_DIR}/processed/analysis/{subject}/trans/{subject}-trans.fif')
raw = mne.io.read_raw(f'{BIDS_DIR}/derivatives/maxfilter/{subject}/meg/{subject}_task-rest_proc-tsss_meg.fif')
#brain.add_forward(fwd, trans)
src = mne.read_source_spaces(f'{BIDS_DIR}/processed/analysis/{subject}/src/{subject}_task-rest_proc-tsss_meg-src.fif')
inv = mne.minimum_norm.read_inverse_operator(f'{BIDS_DIR}/processed/analysis/{subject}/inverse/{subject}_task-rest_proc-tsss_meg-inv.fif')
epochs = mne.read_epochs(f'{BIDS_DIR}/processed/analysis/{subject}/epochs/{subject}_task-rest_proc-tsss_meg-epo.fif')
stcs = mne.minimum_norm.apply_inverse_epochs(epochs[0], inv, lambda2=0.11111, method='dSPM', pick_ori='normal', return_generator=False)
labels = mne.read_labels_from_annot('fsaverage', parc='aparc_sub_nimeg', subjects_dir=SUBJECTS_DIR, sort=False)
labels_subj = mne.read_labels_from_annot(subject, parc='aparc_sub_nimeg', subjects_dir=SUBJECTS_DIR, sort=False)
tmin = 13000
tmax = 14000
src_fsaverage = mne.read_source_spaces(op.join(SUBJECTS_DIR, 'fsaverage', 'bem', f'fsaverage-ico4-src.fif'))
morph = mne.compute_source_morph(src, subject_from=subject, subject_to='fsaverage',
                                 subjects_dir=SUBJECTS_DIR, src_to=src_fsaverage)
stcs_fsaverage = [morph.apply(stc) for stc in stcs]
labels = mne.read_labels_from_annot('fsaverage', parc='aparc_sub_nimeg', subjects_dir=SUBJECTS_DIR, sort=False)
labels = [label for label in labels if 'unknown' not in label.name]
brain = mne.viz.Brain('fsaverage', subjects_dir=SUBJECTS_DIR, cortex=[(1, 1, 1), (0.85, 0.85, 0.85)], surf='inflated',
                      background='white', views='lat', hemi='lh', alpha=1)
label_verts = []
verts_other = []
for vert in src_fsaverage[0]['vertno']:
    if vert in labels[170].vertices:
        label_verts.append(vert)
    else:
        verts_other.append(vert)
brain.add_foci(verts_other, coords_as_verts=True, scale_factor=0.13, color='k', alpha=0.8)
brain.add_label(labels[170], borders=True, alpha=1)
brain.add_foci(label_verts, coords_as_verts=True, scale_factor=0.27, color=labels[170].color, alpha=1)
brain.save_image(FIGURE_DIR / 'source_space_inflated.png')

#%% Plot parcel signal averaging
label_ts = mne.extract_label_time_course(stcs_fsaverage, [labels[170]], src_fsaverage, mode='mean_flip')[0]
source_ts = stcs_fsaverage[0].in_label(labels[170]).data
sfreq = raw.info['sfreq']
t = np.arange(0, (tmax-tmin)/sfreq, 1/sfreq)
fig, ax = plt.subplots(figsize=(4.5*CM, 2.2*CM))
ax.plot(t, label_ts[0, tmin:tmax], c=labels[170].color, linewidth=0.5)
for i in range(source_ts.shape[0]):
    ax.plot(t, source_ts[i, tmin:tmax], c=labels[170].color, linewidth=0.2, alpha=0.4, linestyle='--')
ax.set_yticks([])
ax.set_ylabel('Source amplitude', fontsize=6)
ax.set_xlabel('Time (s)', fontsize=6)
ax.spines['bottom'].set_color('none')
ax.axhline(y=0, color='k', linewidth=0.3)
ax.spines['left'].set_linewidth(0.3)
ax.xaxis.set_tick_params(length=0)
ax.margins(x=0.03)
ax.set_ylim([-7, 7])
ax.set_xticks([0, 0.5, 1.0])
fig.tight_layout()
fig.savefig(FIGURE_DIR / 'source_averaging.svg')

label_ts = mne.extract_label_time_course(stcs_fsaverage, labels, src_fsaverage, mode='mean_flip')
sfreq = raw.info['sfreq']
t = np.arange(0, (tmax-tmin)/sfreq, 1/sfreq)
fig, ax = plt.subplots(figsize=(3.2*CM, 1*CM))
for i in range(label_ts[0].shape[0]):
    ax.plot(t, label_ts[0][i, tmin:tmax], c=labels[i].color, linewidth=0.1, alpha=0.52
            , linestyle='--')
ax.set_yticks([])
#ax.set_ylabel('Ampl.', fontsize=6)
#ax.set_xlabel('Time (s)', fontsize=6)
ax.spines['bottom'].set_color('none')
ax.axhline(y=0, color='k', linewidth=0.2)
ax.spines['left'].set_linewidth(0.2)
ax.xaxis.set_tick_params(length=0)
ax.margins(x=0.02)
#ax.set_ylim([-11, 11])
#ax.set_xticks([0, 0.5, 1.0])
ax.set_xticks([])
ax.set_xlim([-0.01, 1.01])
fig.tight_layout()
fig.savefig(FIGURE_DIR / '448_label_ts.svg')

#%% Plot example parcel signal

label_ts = np.load(BIDS_DIR / f"processed/analysis/{subject}/connectivity/"
                   f"{subject}_task-rest_proc-tsss_meg_mean_flip_aparc_sub_nimeg_label_ts.npy")[:, [72, 170], :]

labels = mne.read_labels_from_annot('fsaverage', parc='aparc_sub_nimeg', subjects_dir=SUBJECTS_DIR, sort=False)
labels = [label for label in labels if 'unknown' not in label.name]

fig, axs = plt.subplots(4, 1, figsize=(4*CM, 5.3*CM))
labplot = [labels[72], labels[170]]
sfreq = 1000
freqp = [10.77105056036769]
tmin = 13000
tmax = 14000
t = np.linspace(0, (tmax-tmin)/sfreq, tmax-tmin)
axs[0].plot(t, label_ts[0, 0, tmin:tmax], c=labplot[0].color, linewidth=0.5)
axs[0].plot(t, label_ts[0, 1, tmin:tmax], c=labplot[1].color, linewidth=0.5)
axs[0].set_title(' Broadband signals', fontsize=6, pad=1, loc='left')
axs[0].set_ylabel('Ampl.', fontsize=6)
axs[0].set_yticks([])
label_ts_tfr = mne.time_frequency.tfr_array_morlet(label_ts,
                                                   sfreq,
                                                   freqp,
                                                   n_cycles=5,
                                                   zero_mean=False)
z1 = label_ts_tfr[0, 0, 0, tmin:tmax]
z2 = label_ts_tfr[0, 1, 0, tmin:tmax]
csd = z1 * z2.conj()
axs[1].plot(t, z1.imag, c=labplot[0].color, linewidth=0.5, linestyle='--')
axs[1].plot(t, z2.imag, c=labplot[1].color, linewidth=0.5, linestyle='--')
axs[1].plot(t, z1.real, c=labplot[0].color, linewidth=0.5)
axs[1].plot(t, z2.real, c=labplot[1].color, linewidth=0.5)
axs[1].set_title(' Morlet-filtered signals', fontsize=6, pad=1, loc='left')
axs[1].set_ylabel('Ampl.', fontsize=6)
axs[1].set_yticks([])

axs[2].plot(t, np.angle(z1), c=labplot[0].color, linewidth=0.5)
axs[2].plot(t, np.angle(z2), c=labplot[1].color, linewidth=0.5)
axs[2].set_ylabel('Phase', fontsize=6)
axs[2].set_yticks([])
axs[2].set_title(' Phase time series', fontsize=6, pad=1, loc='left')

csd_plot = np.imag(z1 * z2.conj())
axs[3].plot(t[csd_plot < 0], csd_plot[csd_plot < 0], c="tab:blue", linewidth=0.5)
axs[3].plot(t[csd_plot >= 0], csd_plot[csd_plot >= 0], c="tab:red", linewidth=0.5)
axs[3].set_ylabel("Im($S_{xy}$)", fontsize=6)
axs[3].set_yticks([])
axs[3].set_ylim((-180, 180))
axs[3].spines['bottom'].set_color('none')
axs[3].axhline(y=0, color='k', linewidth=0.3)
axs[3].set_title(' Imaginary part of CSD', fontsize=6, pad=1, loc='left')

for i, ax in enumerate(axs):
    ax.spines['bottom'].set_linewidth(0.3)
    ax.spines['left'].set_linewidth(0.3)
    ax.yaxis.set_tick_params(length=0)
    ax.xaxis.set_tick_params(length=0)
    ax.margins(x=0.02)
    if i < 3:
        ax.spines['bottom'].set_position(('data', 0))
        ax.set_xticks([])
axs[3].set_xlabel('Time (s)', fontsize=6)
fig.savefig(FIGURE_DIR / f'{subject}_timeseries_example.svg')


#%% Plot example parcel locations
brain = mne.viz.Brain('fsaverage', subjects_dir=SUBJECTS_DIR, cortex=[(1, 1, 1), (0.85, 0.85, 0.85)], surf='inflated',
                     background='white', views='lat', hemi='lh')
brain.add_label(labels[72])
brain.add_label(labels[170])
brain.add_annotation('aparc_sub_nimeg', color='k', borders=True, alpha=0.6)
brain.save_image(FIGURE_DIR / f'{subject}_fig1_example_parcels.png')
brain.plotter.close()

#%% Plot CSD distribution
fig, ax = plt.subplots(figsize=(3*CM, 2*CM))
z1 = label_ts_tfr[:, 0, 0, :].flatten()
z2 = label_ts_tfr[:, 1, 0, :].flatten()
csd = z1 * z2.conj()
ax.hist(csd.imag[csd.imag < 0], bins=50, range=(-200, 200), color='tab:blue');
ax.hist(csd.imag[csd.imag >= 0], bins=50, range=(-200, 200), color='tab:red');
ax.set_yticks([])
ax.spines['left'].set_color('none')
ax.spines['bottom'].set_linewidth(0.3)
ax.xaxis.set_tick_params(width=0, length=2)
ax.set_xticks([-150, 0, 150])
ax.set_xlabel("CSD distribution (5 min)", fontsize=6)
ax.text(0.58, 0.6, "WPLI$=$0.47", fontsize=5, transform=ax.transAxes)
fig.tight_layout()
fig.savefig(FIGURE_DIR / f'{subject}_csd_distribution.svg')

#%% Plot WPLI matrix
freq_idx = 16
example_con_sub = np.load(
    BIDS_DIR / f"processed/analysis/{subject}/connectivity/{subject}_task-rest_proc-tsss_meg_mean_flip_connectivity-"
               f"matrix_wpli_cwt_morlet_n-cycles-5_broad_1_000-100_000Hz_aparc_sub_nimeg.npy")[..., freq_idx]
fig, ax = plt.subplots(figsize=(2.3*CM, 2.3*CM))
ax.imshow(example_con_sub+example_con_sub.T,
          cmap='magma',
          vmin=0.,
          vmax=0.4)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel('Subregions', fontsize=6)
ax.set_ylabel('Subregions', fontsize=6)
ax.set_title("WPLI", pad=1, fontsize=7)
fig.savefig(FIGURE_DIR / f'{subject}_11Hz_con_matrix.svg')

#%% Plot connectivity circle
freq_idx = 16
example_con = np.load(BIDS_DIR / f"processed/analysis/{subject}/connectivity/{subject}_task-rest_proc-tsss_meg_"
                                 f"mean_flip_connectivity-matrix_wpli_cwt_morlet_n-cycles-5_broad_1_000-100_000Hz_"
                                 f"aparc_nimeg_averaged.npy")[..., freq_idx]
con_fname = "example_con.npy"
np.save(TMP_DIR / con_fname, example_con)

fig = plt.figure(figsize=(6*CM, 5*CM))
fig = visualize_connectivity_circular(
    TMP_DIR / con_fname,
    FIGURE_DIR / f'{subject}_11Hz_con.svg',
    SUBJECTS_DIR,
    'fsaverage',
    parcellation='aparc_nimeg',
    title=f'',
    colormap='magma',
    n_lines=None,
    names='grouped',
    padding=12,
    fontsize_title=7,
    fontsize_colorbar=6,
    colorbar_size=0.3,
    node_width=3,
    node_linewidth=0.2,
    linewidth=0.5,
    fontsize_names=6,
    fig=fig,
    vmin=0.,
    vmax=0.4,
    colorbar_label='WPLI',
    colorbar=False
)


#%% Plot colorbar for con circle
fig, ax = plt.subplots(figsize=(3*CM, 1.2*CM))
ax.axis('off')
fig.subplots_adjust(bottom=0.5)
norm = mpl.colors.Normalize(vmin=0, vmax=0.4)
cmap = plt.cm.magma
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, orientation='horizontal')
cbar.set_label('WPLI', fontsize=6)
cbar.set_ticks([0.0, 0.2, 0.4])
cbar.ax.tick_params(length=2, width=0.5, direction='out')
fig.savefig(FIGURE_DIR / f'con_matrix_colorbar.svg')
