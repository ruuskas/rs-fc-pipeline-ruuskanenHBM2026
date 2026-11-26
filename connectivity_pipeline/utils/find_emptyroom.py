"""Find emptyroom recording that has acquisition time closest to the actual subject recording."""

from datetime import datetime

from bids import BIDSLayout

from .. import config


def _get_er_dict(layout):
    er_files = layout.get(suffix='meg', extension='.fif', subject='emptyroom', scope='derivatives', proc=config.mf_type)
    if not er_files:
        # The noise covariance must be computed from empty-room data processed like the MEG data.
        raise FileNotFoundError(
            f"No Maxwell-filtered (proc-{config.mf_type}) empty-room recordings found in the derivatives "
            f"({layout.root} with derivatives). Maxwell filter the empty-room recordings with the same "
            f"settings as the MEG data and add them as sub-emptyroom to the derivatives.")
    er_dict = {}
    for er in er_files:
        entities = er.get_entities()
        ses = entities.get('session')
        try:
            acq_time = datetime.strptime(_get_acquisition_time(layout, 'emptyroom', ses), "%Y-%m-%dT%H:%M:%S.%f")
        except ValueError:
            acq_time = datetime.strptime(_get_acquisition_time(layout, 'emptyroom', ses), "%Y-%m-%dT%H:%M:%S")
        er_dict[acq_time] = er.path
    return er_dict


def _get_acquisition_time(layout, subject, session=None):
    if session:
        scan_df = layout.get(suffix='scans', extension='.tsv', subject=subject, session=session)[0].get_df().squeeze()
    else:
        scan_df = layout.get(suffix='scans', extension='.tsv', subject=subject)[0].get_df().squeeze()
    return scan_df['acq_time'].rstrip('Z')


def _nearest(items, pivot):
    return min(items, key=lambda x: abs(x - pivot))


def find_emptyroom(bids_root: str, derivatives_dir: str, sub: str, ses: str = None):
    """Find emptyroom recording with acquisition time closest to the subject recording."""
    layout = BIDSLayout(bids_root, derivatives=derivatives_dir)
    er_dict = _get_er_dict(layout)
    try:
        acq_time = datetime.strptime(_get_acquisition_time(layout, sub, ses), "%Y-%m-%dT%H:%M:%S.%f")
    except ValueError:
        acq_time = datetime.strptime(_get_acquisition_time(layout, sub, ses), "%Y-%m-%dT%H:%M:%S")
    nearest_ts = _nearest(er_dict.keys(), acq_time)
    return er_dict.get(nearest_ts, None)
