"""Connectivity pipeline CLI."""

import argparse
import os.path as op
import sys

from bids import BIDSLayout

from .pipeline import run_pipeline
from .utils import run_subprocess
from ._version import __version__


def main():
    parser = argparse.ArgumentParser(
        description='Compute source-space connectivity from raw MEG data and reconstructed cortical surfaces.')
    parser.add_argument('bids_dir', help='Directory with the input dataset '
                                         'formatted according to the BIDS standard.')
    parser.add_argument('output_dir', help='Directory where the output files '
                                           'should be stored. If you are running group level analysis '
                                           'this folder should be prepopulated with the results of the'
                                           'participant level analysis.')
    parser.add_argument('analysis_level', help='Level of the analysis that will be performed. '
                                               'Multiple participant level analyses can be run independently '
                                               '(in parallel) using the same output_dir.',
                        choices=['participant'])
    parser.add_argument('--derivatives_dir', help='Directory where a subfolder containing '
                                                  'the Maxwell filtered dataset is located.',
                        required=True)
    parser.add_argument('--recon_dir', help='The directory where the FreeSurfer cortical reconstructions'
                                            'are stored. If not specified, these are assumed to be located'
                                            'in "recon" subfolder in the output directory.', nargs='?')
    parser.add_argument('--overwrite', help='Overwrite (recalculate) each intermediate analysis step.',
                        action='store_true', default=False)
    parser.add_argument('--visualize', help='Visualize intermediate results and connectivity estimates.',
                        action='store_true', default=False)
    parser.add_argument('-v', '--version', action='version',
                        version='PSD BIDS-App version {}'.format(__version__))

    g_bids = parser.add_argument_group('Options for filtering BIDS queries')
    g_bids.add_argument('--participant_label', help='The label(s) of the participant(s) that should be analyzed. The label '
                                                    'corresponds to sub-<participant_label> from the BIDS spec '
                                                    '(so it does not include "sub-"). If this parameter is not '
                                                    'provided all subjects should be analyzed. Multiple '
                                                    'participants can be specified with a space separated list.',
                        nargs="+")
    g_bids.add_argument('--skip_bids_validator', help='Whether or not to perform BIDS dataset validation',
                        action='store_true')

    args = parser.parse_args()

    if not args.skip_bids_validator:
        run_subprocess('bids-validator %s' % args.bids_dir)

    if not args.recon_dir:
        args.recon_dir = op.join(args.output_dir, 'recon')
    # only for a subset of subjects
    if args.participant_label:
        subjects_to_analyze = args.participant_label
    # for all subjects
    else:
        subjects_to_analyze = [sub for sub in BIDSLayout(args.bids_dir).get_subjects() if sub != 'emptyroom']

    # running participant level
    if args.analysis_level == "participant":
        failures = run_pipeline(subjects_to_analyze, args.bids_dir, args.derivatives_dir, args.recon_dir,
                                args.output_dir, overwrite=args.overwrite, visualize=args.visualize)
        if failures:
            print(f"{len(failures)} run(s) failed (subject, session, run): {failures}")
            sys.exit(1)


if __name__ == '__main__':
    main()
