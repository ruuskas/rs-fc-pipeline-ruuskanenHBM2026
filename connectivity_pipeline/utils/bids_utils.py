"""Utility functions for handling BIDS datasets."""

from bids import BIDSLayout

from .. import config


def get_sessions(bids_root, subject, layout=None):
    if not layout:
        layout = BIDSLayout(bids_root)
    sessions = layout.get_sessions(subject=subject)
    return sessions if sessions else [None]


def get_runs(bids_root, subject, session, layout=None):
    if not layout:
        layout = BIDSLayout(bids_root)
    runs = layout.get_runs(subject=subject, session=session)
    return runs if runs else [None]


def get_raw_meg_filenames(bids_root, subject=None, session=None, run=None,
                          layout=None):
    if not layout:
        layout = BIDSLayout(bids_root)
    return layout.get(scope='raw',
                      datatype='meg',
                      extension='.fif',
                      subject=subject,
                      session=session,
                      run=run,
                      task=config.task,
                      return_type='filename')


def get_maxfiltered_filenames(bids_root, derivatives_path, subject=None,
                              session=None, run=None, layout=None):
    if not layout:
        layout = BIDSLayout(bids_root, derivatives=derivatives_path)
    return layout.get(scope='derivatives',
                      datatype='meg',
                      extension='.fif',
                      subject=subject,
                      session=session,
                      run=run,
                      task=config.task,
                      proc=config.mf_type,
                      return_type='filename')
