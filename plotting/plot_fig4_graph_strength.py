"""Create a panel figure showing graph strength things."""


import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.legend_handler import HandlerLine2D
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

from plot_config import AGE_DECADES, AGE_MAX, AGGREGATE_PATH, CM, FIGURE_DIR, JITTER_SEED, STYLE_FILE

class AlignedHandler(HandlerLine2D):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                      width, height, fontsize, trans):
        # Shift marker up to align with first line
        artists = HandlerLine2D.create_artists(self, legend, orig_handle,
                                               xdescent, ydescent - height * 1.75,
                                               width, height, fontsize, trans)
        return artists

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)


method = 'wpli'
method_str = '_aec' if method == 'aec' else ''
# Make a figure summarizing the graph strength data
# Read the linear correlation spectrum
data_lin = pd.read_csv(
    AGGREGATE_PATH / f"correlation_spectra/age_gs_{method}_linear.csv",
    index_col=0
)

# Read graph strength data
freq_max_lin_idx = 17 if method == 'wpli' else 18
freq_max_quad_idx = 19 if method == 'wpli' else 20
participants = pd.read_csv(
    AGGREGATE_PATH / "included_subjects.csv")
ages = participants['age']
gs = pd.read_csv(
    AGGREGATE_PATH / f"{method}/{method}_gs_all.csv",
    index_col=0)
gs_np = gs.to_numpy()
freqs = gs.columns.to_numpy(dtype=float)
gs_max_lin = gs.iloc[:, freq_max_lin_idx]
gs_max_quad = gs.iloc[:, freq_max_quad_idx]

# Make figure
fig, axs = plt.subplots(2, 3, figsize=(17.8 * CM, 9 * CM))

# Plot graph strength as a function of frequency
# Age cohorts of ten years (both ends inclusive), the last one ending at AGE_MAX.
ages_min = AGE_DECADES
ages_max = np.minimum(ages_min + 9, AGE_MAX)
age_group_masks = [(ages >= age_min) & (ages <= age_max) for
                   age_min, age_max in zip(ages_min, ages_max)]
cmap = mpl.colormaps['plasma']
colors = cmap(np.linspace(0.1, 0.6, len(ages_min)))

ax = axs[0, 0]
ax.text(-0.2, 1.05, s='A', transform=ax.transAxes, fontweight='bold', fontsize=10)
for idx, (age_min, age_max, age_group_mask) in enumerate(zip(ages_min, ages_max, age_group_masks)):
    gs_age_group = gs_np[age_group_mask, :]
    gs_age_group_mean = gs_age_group.mean(axis=0)
    gs_age_group_se = gs_age_group.std(axis=0) / np.sqrt(np.sum(age_group_mask))
    ax.plot(freqs, gs_age_group_mean, linewidth=0.5, color=colors[idx], label=f'{age_min}-{age_max} y.')
    ax.fill_between(freqs, gs_age_group_mean - gs_age_group_se, gs_age_group_mean + gs_age_group_se,
                    color=colors[idx], alpha=0.2)
ax.legend(loc='upper right')
ax.semilogx()
ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xticklabels([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_ylabel('Global Connectivity')

# Plot relative graph strength as a function of frequency
ax = axs[1, 0]
# ax.text(-0.2, 1.05, s='B', transform=ax.transAxes, fontweight='bold', fontsize=10)
for idx, (age_min, age_max, age_group_mask) in enumerate(zip(ages_min, ages_max, age_group_masks)):
    gs_age_group = gs_np[age_group_mask, :] / gs_np.mean(axis=0)
    gs_age_group_mean = gs_age_group.mean(axis=0)
    gs_age_group_se = gs_age_group.std(axis=0) / np.sqrt(np.sum(age_group_mask))
    ax.plot(freqs, gs_age_group_mean, linewidth=0.5, color=colors[idx], label=f'{age_min}–{age_max} y.')
    ax.fill_between(freqs, gs_age_group_mean - gs_age_group_se, gs_age_group_mean + gs_age_group_se,
                    color=colors[idx], alpha=0.2)
ax.semilogx()
ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xticklabels([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Relative Global Connectivity')

# Plot the linear correlation spectrum
ax = axs[0, 1]
ax.text(-0.2, 1.05, s='B', transform=ax.transAxes, fontweight='bold', fontsize=10)
ax.plot(freqs, data_lin['r_obs'], label='Real', linewidth=1, c='#8B1E3F')
ax.fill_between(freqs, data_lin['r_obs_ci0'], data_lin['r_obs_ci1'], alpha=0.2, color='#8B1E3F')
ax.plot(freqs, data_lin['r_surrogate_mean'], c='tab:gray', label='Surrogate', linewidth=1)
ax.fill_between(freqs, data_lin['r_surrogate_ci0'], data_lin['r_surrogate_ci1'], color='tab:gray', alpha=0.2)
ax.semilogx()
ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xticklabels([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xlim(left=min(freqs) - 0.1 * min(freqs), right=max(freqs) + 0.1 * max(freqs))
ax.set_ylabel("Pearson $\\rho$")
ax.set_ylim([-0.5, 0.4])

for i in range(len(freqs)):
    if data_lin['corrected_p'].iloc[i] < 0.05:
        xmax = freqs[i] if i == len(freqs) - 1 else np.mean([freqs[i], freqs[i + 1]])
        xmin = freqs[0] if i == 0 else np.mean([freqs[i], freqs[i - 1]])
        ax.hlines(0.88 * ax.get_ylim()[0], xmin, xmax, linewidths=2, colors='k')
ax.hlines(y=0.15, xmin=0.05, xmax=0.08, linewidths=2, colors='k', transform=ax.transAxes)
ax.annotate("$p_{\\mathrm{FDR}} < 0.05$", xy=(0.09, 0.13), xycoords='axes fraction',
            xytext=(0.09, 0.13), textcoords='axes fraction')
ax.legend(bbox_to_anchor=(0.62, 0.34), loc='upper left', borderaxespad=0., framealpha=0)
ax.set_title('Linear association (Age, Global Con)', loc='center')

# Read the quadratic correlation spectrum
data_quad = pd.read_csv(
    AGGREGATE_PATH / f"correlation_spectra/age_gs_{method}_quadratic.csv",
    index_col=0)

# Plot the quadratic correlation spectrum
freqs = data_quad.index.to_numpy()
# fig, ax = plt.subplots(figsize=(5.9*CM, 4.5*CM))
ax = axs[1, 1]
# ax.text(-0.2, 1.05, s='D', transform=ax.transAxes, fontweight='bold', fontsize=10)
ax.plot(freqs, data_quad['r_obs'], label='Real', linewidth=1, c='#1D3461')
ax.fill_between(freqs, data_quad['r_obs_ci0'], data_quad['r_obs_ci1'], alpha=0.2, color='#1D3461')
ax.plot(freqs, data_quad['r_surrogate_mean'], c='tab:gray', label='Surrogate', linewidth=1)
ax.fill_between(freqs, data_quad['r_surrogate_ci0'], data_quad['r_surrogate_ci1'], color='tab:gray', alpha=0.2)
ax.semilogx()
ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xticklabels([1, 2, 3, 5, 10, 20, 50, 100])
ax.set_xlim(left=min(freqs) - 0.1 * min(freqs), right=max(freqs) + 0.1 * max(freqs))
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel("sign$(\\beta_{x^2})R^2$")

ax.set_ylim([-0.095, 0.025])

for i in range(len(freqs)):
    if data_quad['corrected_p'].iloc[i] < 0.05:
        xmax = freqs[i] if i == len(freqs) - 1 else np.mean([freqs[i], freqs[i + 1]])
        xmin = freqs[0] if i == 0 else np.mean([freqs[i], freqs[i - 1]])
        ax.hlines(0.91 * ax.get_ylim()[0], xmin, xmax, linewidths=2, colors='k')
ax.hlines(y=0.15, xmin=0.05, xmax=0.08, linewidths=2, colors='k', transform=ax.transAxes)
ax.annotate("$p_{\\mathrm{FDR}} < 0.05$", xy=(0.09, 0.13), xycoords='axes fraction',
            xytext=(0.09, 0.13), textcoords='axes fraction')

ax.legend(bbox_to_anchor=(0.06, 0.55), loc='upper left', borderaxespad=0., framealpha=0)
ax.set_title('Quadratic association (Age, Global Con)')

rng = np.random.default_rng(JITTER_SEED)
ages_plot = ages + rng.uniform(-0.2, 0.2, size=len(ages))
X_lin = sm.add_constant(ages.to_numpy())
y = gs_max_lin.to_numpy()
model_lin = sm.OLS(y, X_lin).fit()
x_pred = np.linspace(min(ages), max(ages), 1000)
X_lin_pred = sm.add_constant(x_pred)
pred_lin = model_lin.get_prediction(X_lin_pred).summary_frame()

X_quad = np.column_stack((ages.to_numpy(), ages.to_numpy() ** 2))
X_quad = sm.add_constant(X_quad)
model_quad = sm.OLS(y, X_quad).fit()
X_quad_pred = np.column_stack((x_pred, x_pred ** 2))
X_quad_pred = sm.add_constant(X_quad_pred)
pred_quad = model_quad.get_prediction(X_quad_pred).summary_frame()

ax = axs[0, 2]
label_lin = (f'$\\rho=${data_lin["r_obs"].iloc[freq_max_lin_idx]:.2f}, ' + '$p_{\\text{FDR}}=$'
             + f'{data_lin["corrected_p"].iloc[freq_max_lin_idx]:.3f}')
label_quad = ('sign$(\\beta_{x^2})R^2=$'
             + f'{data_quad["r_obs"].iloc[freq_max_lin_idx]:.2f}, ' + '$p_{\\text{FDR}}=$'
             + f'{data_quad["corrected_p"].iloc[freq_max_lin_idx]:.3f}')
ax.text(-0.2, 1.05, s='C', transform=ax.transAxes, fontweight='bold', fontsize=10)
ax.scatter(ages_plot, y, marker='o', c='tab:gray', alpha=0.6, linewidth=0.15)
ax.plot(x_pred, model_lin.predict(X_lin_pred), c='#8B1E3F', linewidth=1, alpha=1, label=f'Linear\n{label_lin}')
ax.plot(x_pred, pred_lin['mean_ci_lower'], color='#8B1E3F', linewidth=0.7, alpha=0.6)
ax.plot(x_pred, pred_lin['mean_ci_upper'], color='#8B1E3F', linewidth=0.7, alpha=0.6)
ax.plot(x_pred, model_quad.predict(X_quad_pred), c='#1D3461', linewidth=1, alpha=1, label=f'Quadratic\n{label_quad}')
ax.plot(x_pred, pred_quad['mean_ci_lower'], color='#1D3461', linewidth=0.7, alpha=0.6)
ax.plot(x_pred, pred_quad['mean_ci_upper'], color='#1D3461', linewidth=0.7, alpha=0.6)

ax.set_xticks(np.arange(18, 98, 10))
ax.set_xticklabels(np.arange(18, 98, 10))
ax.set_ylabel('Global Connectivity')
ax.set_yticks([0.1, 0.14, 0.18, 0.22, 0.26])
ax.set_yticklabels(['0.10', '0.14', '0.18', '0.22', '0.26'])
ax.set_xlim([15, 91])
ax.set_ylim([0.9 * np.min(y), 1.01 * np.max(y)])
#ax.legend(bbox_to_anchor=(0.03, 1), loc='upper left', borderaxespad=0., framealpha=0)
ax.legend(bbox_to_anchor=(0.03, 1), loc='upper left', borderaxespad=0.,
          framealpha=0, handler_map={mpl.lines.Line2D: AlignedHandler()})
ax.set_title(f'{freqs[freq_max_lin_idx]:.0f} Hz')


y = gs_max_quad.to_numpy()
model_lin = sm.OLS(y, X_lin).fit()
pred_lin = model_lin.get_prediction(X_lin_pred).summary_frame()

model_quad = sm.OLS(y, X_quad).fit()
pred_quad = model_quad.get_prediction(X_quad_pred).summary_frame()

ax = axs[1, 2]
label_lin = (f'$\\rho=${data_lin["r_obs"].iloc[freq_max_quad_idx]:.2f}, ' + '$p_{\\text{FDR}}=$'
             + f'{data_lin["corrected_p"].iloc[freq_max_quad_idx]:.3f}')
label_quad = ('sign$(\\beta_{x^2})R^2=$'
             + f'{data_quad["r_obs"].iloc[freq_max_quad_idx]:.2f}, ' + '$p_{\\text{FDR}}=$'
             + f'{data_quad["corrected_p"].iloc[freq_max_quad_idx]:.3f}')
# ax.text(-0.2, 1.05, s='F', transform=ax.transAxes, fontweight='bold', fontsize=10)
ax.scatter(ages_plot, y, marker='o', c='tab:gray', alpha=0.6, linewidth=0.15)
ax.plot(x_pred, model_lin.predict(X_lin_pred), c='#8B1E3F', linewidth=1, alpha=1, label=f'Linear\n{label_lin}')
ax.plot(x_pred, pred_lin['mean_ci_lower'], color='#8B1E3F', linewidth=0.7, alpha=0.6)
ax.plot(x_pred, pred_lin['mean_ci_upper'], color='#8B1E3F', linewidth=0.7, alpha=0.6)

ax.plot(x_pred, model_quad.predict(X_quad_pred), c='#1D3461', linewidth=1, alpha=1, label=f'Quadratic\n{label_quad}')
ax.plot(x_pred, pred_quad['mean_ci_lower'], color='#1D3461', linewidth=0.7, alpha=0.6)
ax.plot(x_pred, pred_quad['mean_ci_upper'], color='#1D3461', linewidth=0.7, alpha=0.6)
ax.set_xticks(np.arange(18, 98, 10))
ax.set_xticklabels(np.arange(18, 98, 10))
ax.set_xlim([15, 91])
ax.set_xlabel('Age (y.)')
ax.set_ylabel('Global Connectivity')
ax.set_yticks([0.08, 0.10, 0.12, 0.14])
ax.set_yticklabels(['0.08', '0.10', '0.12', '0.14'])
# ax.legend(bbox_to_anchor=(0.03, 1), loc='upper left', borderaxespad=0., framealpha=0)
ax.legend(bbox_to_anchor=(0.03, 1), loc='upper left', borderaxespad=0.,
          framealpha=0, handler_map={mpl.lines.Line2D: AlignedHandler()})
ax.set_title(f'{freqs[freq_max_quad_idx]:.0f} Hz')
fig.tight_layout()
fig.savefig(FIGURE_DIR / f"fig2{method_str}_gs.svg", pad_inches=0,
            transparent=True)
fig.show()
