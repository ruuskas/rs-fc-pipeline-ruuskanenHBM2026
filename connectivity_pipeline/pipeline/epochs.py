"""Split raw data into epochs of uniform length."""

import mne
from mne.preprocessing import annotate_amplitude

from .. import config
from .filenames import FileNames
from ..utils import clear_directory
from .pipeline_error import PipelineResultsError


def make_epochs(filenames: FileNames, overwrite: bool = False):
    """Make uniformly spaced epochs."""
    if overwrite:
        clear_directory(filenames.epochs_dir)
    try:
        mne.read_epochs(filenames.epochs)
    except OSError:
        if config.task == 'rest':
            # Read the filtered and ICA-cleaned raw data.
            raw = mne.io.read_raw_fif(filenames.ica_recon_raw, preload=True)

            # Annotate bad data segments.
            bad_annots, _ = annotate_amplitude(raw,
                                               peak=config.reject,
                                               flat=config.flat,
                                               bad_percent=100,
                                               min_duration=0.05,
                                               picks='meg')
            raw.set_annotations(bad_annots)

            # Create fixed length epochs from raw data.
            picks = raw.pick_types(meg=True,
                                   eeg=False,
                                   stim=False,
                                   eog=False,
                                   ecg=False,
                                   exclude='bads')
            epochs = mne.make_fixed_length_epochs(picks,
                                                  duration=config.epoch_dur,
                                                  overlap=config.epoch_overlap,
                                                  preload=True)

            # Drop flat and bad epochs (should not do anything unless there are
            # sharp high-amplitude peaks left)
            epochs.drop_bad(reject=config.reject, flat=config.flat)

            # Use only config.n_epochs epochs
            if len(epochs) < config.n_epochs:
                raise PipelineResultsError(
                    f'Not enough good epochs, got {len(epochs)}, '
                    f'{config.n_epochs} required.')
            epochs = epochs[:config.n_epochs]
            epochs.save(filenames.epochs, overwrite=overwrite)

        else:
            raise NotImplementedError("Only 'rest' task implemented, got "
                                      f"'{config.task}'")
