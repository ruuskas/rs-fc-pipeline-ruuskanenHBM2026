"""Plot histogram of the age distribution of the dataset."""

import os.path as op

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_config import AGE_MAX, AGE_MIN, CM, EXCLUDED_SUBJECTS_FNAME, FIGURE_ROOT, INPUT_DIR, STYLE_FILE

sns.set_theme(style='white', context='paper', palette=sns.color_palette('tab10'))
plt.style.use(STYLE_FILE)

PARTICIPANTS_FNAME = op.join(INPUT_DIR, 'participants.tsv')

excluded_subjects = pd.read_csv(EXCLUDED_SUBJECTS_FNAME)['subject'].to_list()
participants = pd.read_table(PARTICIPANTS_FNAME)
participants = participants[(participants['age'] >= AGE_MIN) & (participants['age'] <= AGE_MAX) &
                            ~participants['participant_id'].isin(excluded_subjects)]

bins = np.arange(18, 98, 10)
males = participants[participants['sex'] == 'MALE']['age']
females = participants[participants['sex'] == 'FEMALE']['age']
print(f"Number of males: {len(males)}")
print(f"Number of subjects: {len(participants)}")

fig, ax = plt.subplots(figsize=(3.5*CM, 3.5*CM))
ax.hist([males, females],
        label=['Men', 'Women'],
        stacked=True,
        bins=bins,
        color=['tab:blue', 'tab:red'])
ax.set_xticks(bins)
ax.set_xlabel('Age (y.)', fontsize=6)
ax.set_ylabel('Number of participants', fontsize=6)
ax.set_title(f'Participants (n = {len(participants)})', fontsize=7)
ax.set_ylim(0, 128)
ax.set_xlim(17, 89)
lines, labels = ax.get_legend_handles_labels()
lgd = fig.legend(lines, labels, bbox_to_anchor=(0.54, 0.88), loc='upper left', alignment='left',
                 framealpha=0, fontsize=6)
fig.tight_layout()
fig.savefig(FIGURE_ROOT / 'camcan_participants.svg', bbox_extra_artists=(lgd,),
            bbox_inches='tight')
