"""Make lookup table for averaging parcels."""

import mne


def make_lookup_table(parc_from, parc_to, subjects_dir):
    """Make a lookup table for averaging parcels based on parcel names.

    Parameters
    ----------
    parc_from : str
        Denser parcellation name.
    parc_to : str
        Coarser parcellation name.
    subjects_dir : str
        Path to subjects directory.

    Returns
    -------
    lookup_table : list
        Lookup table for averaging parcels."""


    labels = mne.read_labels_from_annot('fsaverage', parc=parc_from, subjects_dir=subjects_dir,
                                        sort=False)
    labels = filter_labels(labels)
    labels_viz = mne.read_labels_from_annot('fsaverage', parc=parc_to, subjects_dir=subjects_dir,
                                            sort=False)
    labels_viz = filter_labels(labels_viz)
    lookup_table = [[index for index, label in enumerate(labels) if label.name.startswith(label_viz.name.split('-')[0])
                     and label.name.endswith(label_viz.name.split('-')[-1])] for label_viz in labels_viz]
    _check_lookup_table_order(lookup_table, labels_viz)
    return lookup_table


def _check_lookup_table_order(lookup_table, labels_viz):
    """Check that coarse parcels map to increasing, non-overlapping blocks of fine labels.

    Connectivity matrices are lower triangular, and parcel averaging reads
    ``con[lookup_y][:, lookup_x]`` for y > x. This only stays inside the lower
    triangle if every fine index of parcel y is larger than every fine index
    of parcel x.
    """
    for label_viz, lookup in zip(labels_viz, lookup_table):
        if not lookup:
            raise ValueError(f'Coarse parcel {label_viz.name} matches no fine labels.')
    for prev, curr, label_viz in zip(lookup_table[:-1], lookup_table[1:], labels_viz[1:]):
        if min(curr) <= max(prev):
            raise ValueError(f'Fine labels of coarse parcel {label_viz.name} are not ordered after those of '
                             f'the preceding parcel; averaging a lower-triangular connectivity matrix would '
                             f'include zeros from the upper triangle.')


def filter_labels(labels):
    """Remove unknown and Background labels."""
    return [label for label in labels if 'unknown' not in label.name and 'Background' not in label.name]
