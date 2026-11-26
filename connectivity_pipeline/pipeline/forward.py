"""Forward solution."""

import os
import os.path as op

import mne

from .. import config
from .filenames import FileNames
from .visualize import visualize_bem, visualize_source_space
from ..utils import clear_directory


def _make_bem(filenames: FileNames, subject: str, visualize: bool = False,
              overwrite: bool = False):
    """Make Watershed BEM model and (optionally) visualize it."""
    try:
        mne.bem.make_watershed_bem('sub-' + subject,
                                   subjects_dir=filenames.recon_dir,
                                   overwrite=overwrite)
    except RuntimeError:
        # BEM model already exists.
        pass

    if visualize:
        fig_fname = op.join(filenames.figures_dir, 'sub-' + subject + '-bem.png')
        visualize_bem(fig_fname, filenames.recon_dir, subject)


def _create_source_space(filenames: FileNames, subj: str,
                         visualize: bool = False, overwrite: bool = False):
    """Create source spaces with configured spacing and (optionally) visualize them."""
    if overwrite:
        clear_directory(filenames.src_dir)
    try:
        mne.read_source_spaces(filenames.src)
    except OSError:
        src = mne.setup_source_space('sub-' + subj,
                                     spacing=config.spacing,
                                     subjects_dir=filenames.recon_dir,
                                     n_jobs=config.n_jobs)
        mne.write_source_spaces(filenames.src, src, overwrite=overwrite)

    if visualize:
        src_fig_fname = op.join(
            filenames.figures_dir,
            op.basename(filenames.src).replace('.fif', '.png')
        )
        visualize_source_space(filenames.src, src_fig_fname, filenames.recon_dir, subj)


def _make_bem_solution(filenames: FileNames, subj: str, overwrite: bool = False):
    """Make BEM model and solution."""
    if overwrite:
        clear_directory(filenames.bem_sol_dir)
        if os.path.exists(filenames.bemmodel):
            os.unlink(filenames.bemmodel)
    try:
        model = mne.read_bem_surfaces(filenames.bemmodel)
    except OSError:
        print("Making BEM model...")
        model = mne.make_bem_model('sub-' + subj,
                                   conductivity=config.conductivity,
                                   subjects_dir=filenames.recon_dir)
        mne.write_bem_surfaces(filenames.bemmodel, model, overwrite=overwrite)
    try:
        mne.read_bem_solution(filenames.bemsolution)
    except OSError:
        print("Making BEM solution...")
        bem_sol = mne.make_bem_solution(model)
        mne.write_bem_solution(filenames.bemsolution, bem_sol, overwrite=overwrite)


def compute_forward_solution(filenames: FileNames, subject: str,
                             visualize: bool = True, overwrite: bool = False):
    """Compute forward solution."""
    _make_bem(filenames, subject, visualize, overwrite)
    _create_source_space(filenames, subject, visualize, overwrite)
    _make_bem_solution(filenames, subject, overwrite)

    if overwrite:
        clear_directory(filenames.fwd_dir)
    try:
        mne.read_forward_solution(filenames.fwd)
    except OSError:
        print("Making forward solution...")
        fwd = mne.make_forward_solution(filenames.raw_mf,
                                        filenames.trans,
                                        filenames.src,
                                        filenames.bemsolution,
                                        n_jobs=config.n_jobs)
        mne.write_forward_solution(filenames.fwd, fwd, overwrite=overwrite)
