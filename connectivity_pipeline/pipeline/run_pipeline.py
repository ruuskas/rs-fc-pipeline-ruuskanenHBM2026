"""Run the connectivity_pipeline."""

from datetime import datetime
import os
import os.path as op
import time
import traceback
from typing import List

from bids import BIDSLayout

from .. import config
from .confounds import analyze_confounds
from .connectivity import compute_source_connectivity
from .coreg import get_trans
from .epochs import make_epochs
from .filenames import FileNames
from .forward import compute_forward_solution
from .ica import compute_ica
from .inverse import compute_inverse_operator
from .noisecov import compute_noise_covariance
from .psd import compute_source_psd
from ..utils import get_sessions, get_runs


def run_pipeline(subjects: List[str], bids_root: str, derivatives_dir: str,
                 recon_dir: str, output_dir: str, visualize: bool = True,
                 overwrite: bool = True):
    """Run connectivity pipeline.

    :param subjects: List of subject identifiers.
    :param bids_root: Path to BIDS dataset root.
    :param derivatives_dir: Path to BIDS derivatives root.
    :param recon_dir: Path to FreeSurfer subjects directory.
    :param output_dir: Path to desired output directory.
    :param visualize: Visualize intermediate results.
    :param overwrite: Overwrite existing intermediate results.
    :return: List of (subject, session, run) tuples that failed. Each failure is logged to
        config.error_log_dir and the remaining runs are still processed.
    """
    print("Generating BIDSLayout data structure...")
    layout = BIDSLayout(bids_root)
    failures = []
    for subj_idx, subject in enumerate(subjects):
        sessions = config.sessions if config.sessions else get_sessions(bids_root, subject, layout=layout)
        for session in sessions:
            runs = config.runs if config.runs else get_runs(bids_root, subject, session, layout=layout)
            for run_idx, run in enumerate(runs):
                print(f"Processing subject {subject} for session {session}, run {run}...")
                print(f"Overwrite set to: {overwrite}")
                try:
                    start_time = time.time()
                    #   FILENAME WRAPPER
                    filenames = FileNames(bids_root,
                                          derivatives_dir,
                                          recon_dir,
                                          output_dir,
                                          subject,
                                          session=session,
                                          run=run,
                                          task=config.task,
                                          src_mode=config.src_mode,
                                          mode=config.con_mode,
                                          parcellation=config.parcellation,
                                          n_cycles_str=config.n_cycles_str)

                    #   COMPUTE ICA
                    compute_ica(filenames,
                                visualize=visualize,
                                overwrite=overwrite,
                                task=config.task)

                    #   COMPUTE NOISE COVARIANCE MATRIX
                    compute_noise_covariance(filenames,
                                             subject,
                                             session,
                                             overwrite=overwrite)

                    #   COREGISTRATION
                    # Use the existing or precomputed (config.coreg_trans_dir) transformation;
                    # if neither exists, the transformation has to be created manually.
                    get_trans(filenames, subject, overwrite=False)

                    #   CREATE EPOCHS
                    make_epochs(filenames, overwrite=overwrite)

                    #   COMPUTE FORWARD SOLUTION
                    compute_forward_solution(filenames,
                                             subject,
                                             visualize=visualize,
                                             overwrite=overwrite)

                    # #   COMPUTE INVERSE OPERATOR
                    compute_inverse_operator(filenames, overwrite=overwrite)

                    #   ESTIMATE CONNECTIVITY
                    compute_source_connectivity(filenames, overwrite=True)

                    # #   COMPUTE SOURCE PSD
                    compute_source_psd(filenames,
                                       visualize=visualize,
                                       overwrite=True)
                    #
                    # #   ANALYZE CONFOUNDS
                    analyze_confounds(filenames,
                                      overwrite=True)

                    print(f"Pipeline finished successfully in "
                          f"{time.time() - start_time:.1f} seconds.")
                except Exception:
                    stacktrace = traceback.format_exc()
                    print(stacktrace)
                    failures.append((subject, session, run))
                    _write_error_log(subject, session, run, stacktrace)
    return failures


def _write_error_log(subject: str, session, run, stacktrace: str):
    """Write the traceback of a failed run to config.error_log_dir."""
    name = subject
    if session is not None:
        name += f'-ses-{session}'
    if run is not None:
        name += f'-run-{run}'
    timestamp = datetime.now().isoformat()[:-7]
    try:
        os.makedirs(config.error_log_dir, exist_ok=True)
        with open(op.join(config.error_log_dir, f'{name}-error-{timestamp}.log'), 'w') as f:
            f.write(stacktrace)
    except OSError:
        print(f"Writing logs at {config.error_log_dir} failed.")
