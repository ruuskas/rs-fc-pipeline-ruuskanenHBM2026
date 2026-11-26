"""Coregistration."""

import os.path as op
import shutil

from .. import config
from .filenames import FileNames


def get_trans(filenames: FileNames, subject: str, overwrite: bool = False):
    """Get the head to MRI transformation.

    Use the subject's existing transformation file, or copy the precomputed one from
    config.coreg_trans_dir. If neither exists, raise an error asking the user to create the
    transformation manually.
    """
    if op.exists(filenames.trans) and not overwrite:
        print(f"Head to MRI transformation found, using {filenames.trans}.")
        return

    precomputed = (op.join(config.coreg_trans_dir, f'{filenames.subject}-trans.fif')
                   if config.coreg_trans_dir else None)
    if precomputed and op.exists(precomputed):
        print(f"Using precomputed head to MRI transformation {precomputed}.")
        shutil.copyfile(precomputed, filenames.trans)
    elif op.exists(filenames.trans):
        print(f"No precomputed head to MRI transformation found, using {filenames.trans}.")
    else:
        raise FileNotFoundError(
            f"No head to MRI transformation found for {filenames.subject} "
            f"(looked for {filenames.trans} and {precomputed}). Create it manually, e.g. with "
            f"'mne coreg -s {filenames.subject} -d {filenames.recon_dir} --fiff {filenames.raw_mf}', "
            f"and save it as {filenames.trans}.")
