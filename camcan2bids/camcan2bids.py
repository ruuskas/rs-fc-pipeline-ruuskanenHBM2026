"""CamCan2Bids.

This script converts the CamCan dataset into the BIDS format.
"""

import json
import os
import os.path as op
import shutil
from typing import List

import mne
from mne_bids import (write_raw_bids, BIDSPath, write_meg_calibration,
                      write_meg_crosstalk, write_anat)
import pandas as pd

# Define some global configuration variables.

# Subjects to process
SUBJECTS = None    # Set to None to run for all subjects

# Source data paths and filenames.
INPUT_PATH = '/scratch/nbe/restmeg/data/camcan'
MEG_PATH = op.join(INPUT_PATH, 'cc700/mri/pipeline/release004/BIDSsep/megraw')
RAW_MEG_FNAME = 'rest_raw.fif'
SSS_MEG_FNAME = 'rest_raw_tsss_mc.fif'
ANAT_PATH = op.join(INPUT_PATH, 'cc700/mri/pipeline/release004/BIDSsep/anat')
EMPTYROOM_PATH = op.join(INPUT_PATH, 'emptyroom')
RECON_PATH = op.join(INPUT_PATH, 'subjects_s3')
CT_FNAME = op.join(MEG_PATH, 'ct_sparse.fif')
CAL_FNAME = op.join(MEG_PATH, 'sss_cal.dat')
PARTICIPANT_FNAME = op.join(MEG_PATH, 'participant_data.tsv')

# BIDS paths and properties.
OUTPUT_ROOT = '/scratch/nbe/restmeg/data/camcan-camcan2bids'
BIDS_ROOT = op.join(OUTPUT_ROOT, 'rawdata')
SSS_BIDS_ROOT = op.join(OUTPUT_ROOT, 'derivatives', 'maxfilter')
RECON_OUTPUT_PATH = op.join(OUTPUT_ROOT, 'derivatives', 'recon')
DATASET_NAME = 'CamCan'


def get_subjects(anat_dir: str, meg_dir: str) -> List[str]:
    """Fetch all subject identifiers that have both MRI and MEG data.

    :param anat_dir: Path to the MRI directory.
    :param meg_dir: Path to the MEG directory.
    :return: List of subject identifier strings.
    """
    anat_subs = [dirname.split('-')[1] for dirname in os.listdir(anat_dir)
                 if dirname.startswith('sub-')]
    meg_subs = [dirname.split('-')[1] for dirname in os.listdir(meg_dir)
                if dirname.startswith('sub-')]
    return list(set(anat_subs).intersection(set(meg_subs)))


def convert_subject_meg_data(meg_fname: str, bids_root: str, subject: str,
                             task: str, proc: str = None, cal_fname: str = None,
                             ct_fname: str = None):
    """Convert an individual subject's MEG data into BIDS.

    :param meg_fname: Raw MEG file path.
    :param bids_root: Target BIDS dataset directory path.
    :param subject: ID of the subject to be processed.
    :param task: Task associated with the raw MEG recording.
    :param proc: (Optional) Possible preprocessing pipeline descriptor.
    :param cal_fname: (Optional) MEG fine-calibration filename.
    :param ct_fname: (Optional) Cross-talk correction filename.
    """
    raw = mne.io.read_raw_fif(meg_fname)
    bids_path = BIDSPath(subject=subject, task=task, processing=proc,
                         root=bids_root)
    write_raw_bids(raw, bids_path)
    if cal_fname:
        write_meg_calibration(cal_fname, bids_path)
    if ct_fname:
        write_meg_crosstalk(ct_fname, bids_path)


def convert_subject_anat_data(anat_fname: str, bids_root: str, subject: str,
                              suffix: str):
    """Convert an individual subject's anatomical data into BIDS.

    :param anat_fname: Anatomical recording filename.
    :param bids_root: Target BIDS dataset directory path.
    :param subject: ID of the subject to be processed.
    :param suffix: Anatomical file suffix.
    """
    anat_bids_path = BIDSPath(subject=subject, root=bids_root, suffix=suffix)
    write_anat(image=anat_fname, bids_path=anat_bids_path)


def convert_emptyroom_meg_data(er_fname : str, bids_root: str,
                               proc: str = None):
    """Convert emptyroom data into BIDS.

    :param er_fname: Emptyroom MEG recording filename.
    :param bids_root: Target BIDS dataset directory path.
    :param proc: (Optional) Possible preprocessing pipeline descriptor.
    """
    er_raw = mne.io.read_raw_fif(er_fname)
    er_date = er_raw.info['meas_date'].strftime('%Y%m%d')
    er_bids_path = BIDSPath(subject='emptyroom', session=er_date, task='noise',
                            root=bids_root, processing=proc)
    write_raw_bids(er_raw, er_bids_path, overwrite=True)


def move_freesurfer_data(source_dir: str, dest_dir: str, subjects: List[str]):
    """Copy the FreeSurfer cortical reconstruction files to the destination directory.

    :param source_dir: FreeSurfer directory path in the original dataset.
    :param dest_dir: Target FreeSurfer directory path.
    :param subjects: List of subjects to be transferred.
    """
    fsaverage_source_dir = op.join(source_dir, 'fsaverage')
    mm_source_dir = op.join(source_dir, 'morph-maps')
    fsaverage_dst_dir = op.join(dest_dir, 'fsaverage')
    mm_dst_dir = op.join(dest_dir, 'morph-maps')

    shutil.copytree(fsaverage_source_dir, fsaverage_dst_dir,
                    ignore_dangling_symlinks=True,
                    ignore=shutil.ignore_patterns('sub-*.surf'))
    shutil.copytree(mm_source_dir, mm_dst_dir, ignore_dangling_symlinks=True)

    for subject in subjects:
        sid = 'sub-' + subject
        subject_source_dir = op.join(source_dir, sid)
        subject_dst_dir = op.join(dest_dir, sid)
        shutil.copytree(subject_source_dir, subject_dst_dir,
                        ignore_dangling_symlinks=True)


def main():
    """Run the conversion to BIDS for all subjects."""
    subjects = SUBJECTS if isinstance(SUBJECTS, list) else get_subjects(ANAT_PATH, MEG_PATH)
    for subject in subjects:
        sid = 'sub-' + subject

        # Convert subject MEG data.
        raw_meg_fname = op.join(MEG_PATH, sid, 'meg', RAW_MEG_FNAME)
        sss_meg_fname = op.join(MEG_PATH, sid, 'meg', SSS_MEG_FNAME)
        convert_subject_meg_data(raw_meg_fname, BIDS_ROOT, subject, 'rest',
                                 cal_fname=CAL_FNAME, ct_fname=CT_FNAME)
        convert_subject_meg_data(sss_meg_fname, SSS_BIDS_ROOT, subject, 'rest',
                                 proc='tsss', cal_fname=CAL_FNAME,
                                 ct_fname=CT_FNAME)

        # Convert subject anatomical data.
        t1_fname = op.join(ANAT_PATH, sid, 'anat', sid + '_T1w.nii')
        t1_fname_gz = op.join(ANAT_PATH, sid, 'anat', sid + '_T1w.nii.gz')
        # t2_fname = op.join(ANAT_PATH, sid, 'anat', sid + '_T2w.nii')
        try:
            convert_subject_anat_data(t1_fname, BIDS_ROOT, subject, 'T1w')
        except FileNotFoundError:
            convert_subject_anat_data(t1_fname_gz, BIDS_ROOT, subject, 'T1w')
        # convert_subject_anat_data(t2_fname, BIDS_ROOT, subject, 'T2w')
        # Convert related emptyroom MEG data.
        er_raw_fname = op.join(EMPTYROOM_PATH, subject,
                               f'emptyroom_{subject}.fif')
        er_sss_fname = op.join(EMPTYROOM_PATH, subject, 'empty_room_tsss.fif')
        convert_emptyroom_meg_data(er_raw_fname, BIDS_ROOT)
        convert_emptyroom_meg_data(er_sss_fname, SSS_BIDS_ROOT, proc='tsss')

        # Update participants.tsv
        participant_data = pd.read_csv(PARTICIPANT_FNAME, sep='\t',
                                   index_col='Observations')
        for participants_fname in [op.join(BIDS_ROOT, 'participants.tsv'),
                             op.join(SSS_BIDS_ROOT, 'participants.tsv')]:
            participants = pd.read_csv(participants_fname, sep='\t',
                                       index_col='participant_id')
            participants.at[sid, 'age'] = participant_data.at[subject, 'age']
            participants.at[sid, 'sex'] = participant_data.at[subject, 'gender_text']
            participants.to_csv(participants_fname, sep='\t', na_rep='n/a')

    # Move FreeSurfer reconstructions.
    move_freesurfer_data(RECON_PATH, RECON_OUTPUT_PATH, subjects)

    # Update dataset descriptions.
    for bids_root, proc in zip([BIDS_ROOT, SSS_BIDS_ROOT], [None, 'tsss']):
        f = open(op.join(bids_root, 'dataset_description.json'), 'r')
        desc = json.load(f)
        f.close()
        with open(op.join(bids_root, 'dataset_description.json'), 'w') as f:
            desc['Name'] = DATASET_NAME
            if proc:
                desc['DatasetType'] = 'derivative'
                if proc == 'tsss':
                    desc['GeneratedBy'] = [{'Name': 'MaxFilter'}]
                    desc['PipelineDescription'] = {'Name': 'MaxFilter'}
                else:
                    desc['GeneratedBy'] = [{'Name': 'Unknown'}]
            json.dump(desc, f, indent='\t')


if __name__ == '__main__':
    main()
