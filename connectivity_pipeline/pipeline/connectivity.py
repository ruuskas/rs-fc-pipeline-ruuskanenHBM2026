# -*- coding: utf-8 -*-
"""Compute source space connectivity."""

import os.path as op
import time

import mne
import mne_connectivity
import numpy as np
import networkx as nx

from .. import config
from .filenames import FileNames
from ..utils import (filter_labels, make_lookup_table)


def compute_source_connectivity(filenames: FileNames, overwrite: bool = True):
    """Compute source space connectivity using different metrics and frequency bands."""
    print('######## ESTIMATING CONNECTIVITY #######')

    start_time = time.time()
    # Load source space, epoched data and inverse operator.
    src = mne.read_source_spaces(filenames.src)
    epochs = mne.read_epochs(filenames.epochs)
    inv = mne.minimum_norm.read_inverse_operator(filenames.inv)

    # Compute source estimates.
    stcs = mne.minimum_norm.apply_inverse_epochs(epochs,
                                                 inv,
                                                 lambda2=config.lambda2,
                                                 method=config.method,
                                                 pick_ori='normal',
                                                 return_generator=True)

    # Get fsaverage source space.
    fsaverage_src_fname = op.join(filenames.recon_dir,
                                  'fsaverage',
                                  'bem',
                                  f'fsaverage-{config.spacing}-src.fif')
    try:
        src_fsaverage = mne.read_source_spaces(fsaverage_src_fname)
    except OSError:
        src_fsaverage = mne.setup_source_space('fsaverage',
                                               spacing=config.spacing,
                                               subjects_dir=filenames.recon_dir,
                                               n_jobs=config.n_jobs)
        mne.write_source_spaces(fsaverage_src_fname,
                                src_fsaverage,
                                overwrite=False)

    # Morph participant's source estimate to fsaverage.
    morph = mne.compute_source_morph(src,
                                     subject_from=filenames.subject,
                                     subject_to='fsaverage',
                                     subjects_dir=filenames.recon_dir,
                                     src_to=src_fsaverage)
    stcs_fsaverage = (morph.apply(stc) for stc in stcs)

    # Read parcellation from freesurfer directory and extract ROI time series.
    labels = mne.read_labels_from_annot('fsaverage',
                                        parc=config.parcellation,
                                        subjects_dir=filenames.recon_dir,
                                        sort=False)
    labels = filter_labels(labels)
    label_ts = mne.extract_label_time_course(stcs_fsaverage,
                                             labels,
                                             src_fsaverage,
                                             mode=config.src_mode,
                                             return_generator=False,
                                             allow_empty=True)
    del stcs_fsaverage
    if not op.exists(filenames.label_timecourse(config.src_mode, config.parcellation)) or overwrite:
        np.save(filenames.label_timecourse(config.src_mode, config.parcellation),
                np.asarray(label_ts))
    else:
        raise RuntimeError(f"File {filenames.label_timecourse(config.src_mode, config.parcellation)} exists. "
                           f"To overwrite, set 'overwrite=True'.")

    # Morph labels from fsaverage to subject save annotation
    try:
        mne.read_labels_from_annot(filenames.subject,
                                   parc=config.parcellation,
                                   subjects_dir=filenames.recon_dir,
                                   sort=False)
    except OSError:
        labels_subj = mne.morph_labels(labels,
                                       subject_to=filenames.subject,
                                       subject_from='fsaverage',
                                       subjects_dir=filenames.recon_dir)
        mne.write_labels_to_annot(labels_subj,
                                  subject=filenames.subject,
                                  parc=config.parcellation,
                                  overwrite=overwrite,
                                  subjects_dir=filenames.recon_dir,
                                  sort=False)

    # Get a lookup table for averaging labels.
    if config.parc_viz:
        labels_viz = mne.read_labels_from_annot('fsaverage',
                                                parc=config.parc_viz,
                                                subjects_dir=filenames.recon_dir,
                                                sort=False)
        labels_viz = filter_labels(labels_viz)
        lookup_table = make_lookup_table(parc_from=config.parcellation,
                                         parc_to=config.parc_viz,
                                         subjects_dir=filenames.recon_dir)

        # Morph viz labels from fsaverage to subject and save annotation
        try:
            mne.read_labels_from_annot(filenames.subject,
                                       parc=config.parc_viz,
                                       subjects_dir=filenames.recon_dir,
                                       sort=False)
        except OSError:
            labels_viz_subj = mne.morph_labels(labels_viz,
                                               subject_to=filenames.subject,
                                               subject_from='fsaverage',
                                               subjects_dir=filenames.recon_dir)
            mne.write_labels_to_annot(labels_viz_subj,
                                      subject=filenames.subject,
                                      parc=config.parc_viz,
                                      overwrite=overwrite,
                                      subjects_dir=filenames.recon_dir,
                                      sort=False)

    for i, fband in enumerate(config.con_fbands):
        # Estimate all-to-all connectivity.
        print(f'Computing {fband} band connectivity ({config.fmin[i]}-{config.fmax[i]}Hz).')
        print(f'    Mode: {config.con_mode}, Methods: {config.con_methods}.')
        if "aec" in config.con_methods:
            # Do AEC
            for i_f, f in enumerate(config.freqs):
                print("    Computing AEC at frequency {:.2f} Hz...".format(f))
                label_tfr = mne.time_frequency.tfr_array_morlet(
                    label_ts,
                    sfreq=epochs.info["sfreq"],
                    decim=config.decim,
                    freqs=[f],
                    n_cycles=config.n_cycles,
                    output='complex',
                    n_jobs=config.n_jobs
                )
                label_tfr = label_tfr.squeeze()
                print("    Computing envelope correlation...")
                aec = mne_connectivity.envelope_correlation(
                    label_tfr,
                    orthogonalize='pairwise'
                )
                aec = aec.combine()
                aec = aec.get_data(output="dense")
                aec = np.tril(aec, k=-1)
                print(aec.shape)
                if i_f == 0:
                    aec_all = aec
                else:
                    aec_all = np.concatenate((aec_all, aec), axis=2)
            print(aec_all.shape)
            n_nodes = aec_all.shape[0]
            aec_all = np.array([_aec.flatten() for _aec in aec_all.transpose(2, 0, 1)]).T
            con = {'aec': mne_connectivity.SpectralConnectivity(
                data=aec_all,  #shape (n_connections, n_freqs)
                freqs=config.freqs,
                n_nodes=n_nodes,
                method='aec',
                indices='all',
            )}
            con_methods = [m for m in config.con_methods if m != 'aec']
        else:
            con_methods = list(config.con_methods)
            con = {}
        if len(con_methods):
            con_spectral = mne_connectivity.spectral_connectivity_time(
                label_ts,
                method=con_methods,
                average=True,
                mode=config.con_mode,
                sfreq=epochs.info["sfreq"],
                fmin=config.fmin[i],
                fmax=config.fmax[i],
                decim=config.decim,
                sm_times=config.sm_times,
                padding=config.padding,
                faverage=config.faverage,
                n_jobs=config.n_jobs,
                freqs=config.freqs,
                n_cycles=config.n_cycles
            )

            if not isinstance(con_spectral, list):
                con_spectral = [con_spectral]
            # spectral_connectivity_time returns results in the order of `method`.
            con.update(zip(con_methods, con_spectral))

        # Save connectivity estimates and compute degree maps.
        print('Saving connectivity results...')
        for method in config.con_methods:
            c = con[method]
            matrix_fname = filenames.connectivity('matrix',
                                                  method,
                                                  config.con_mode,
                                                  fband,
                                                  config.fmin[i],
                                                  config.fmax[i],
                                                  config.n_cycles_str,
                                                  config.parcellation,
                                                  src_mode=config.src_mode)
            con_res = c.get_data(output='dense')
            # shape of con_res is (n_nodes, n_nodes, n_freqs)
            if not op.exists(matrix_fname) or overwrite:
                np.save(matrix_fname, con_res)
            else:
                raise RuntimeError(f"File {matrix_fname} exists. To overwrite, set 'overwrite=True'.")

            fmin = config.fmin[i]
            fmax = config.fmax[i]

            print(f'Saving connectivity results for {method}...')
            if config.parc_viz:
                # Average connectivity over each parc_viz parcel.
                con_res_viz = np.zeros((len(labels_viz),
                                        len(labels_viz),
                                        con_res.shape[-1]))
                for idx, con_f in enumerate(con_res.transpose(2, 0, 1)):
                    for lab_idx_y, lookup_y in enumerate(lookup_table):
                        for lab_idx_x, lookup_x in enumerate(lookup_table[:lab_idx_y]):
                            con_res_viz[lab_idx_y, lab_idx_x, idx] = np.mean(con_f[lookup_y][:, lookup_x])
                    con_res_viz[:, :, idx] = np.tril(con_res_viz[:, :, idx], k=-1)
                con_res = con_res_viz

            degrees = np.zeros((con_res.shape[0], con_res.shape[-1]))
            strengths = np.zeros((con_res.shape[0], con_res.shape[-1]))
            for idx, con_f in enumerate(con_res.transpose(2, 0, 1)):
                # Compute degree map. con_f is lower-triangular, so symmetrize it to make
                # mne_connectivity.degree treat it as an undirected graph.
                degrees[:, idx] = mne_connectivity.degree(
                    con_f + con_f.T,
                    threshold_prop=config.threshold_prop
                )

                # Compute strength map
                net = nx.Graph(con_f)
                strengths[:, idx] = np.array([strength for node, strength
                                              in sorted(net.degree(weight='weight'),
                                                        key=lambda x: x[0])])
            parc_degree = config.parc_viz if config.parc_viz else config.parcellation
            degree_fname = filenames.connectivity('degree',
                                                  method,
                                                  config.con_mode,
                                                  fband,
                                                  fmin,
                                                  fmax,
                                                  config.n_cycles_str,
                                                  parc_degree,
                                                  fsaverage=True,
                                                  src_mode=config.src_mode)
            if not op.exists(degree_fname) or overwrite:
                np.save(degree_fname, degrees)
            else:
                raise RuntimeError(f"File {degree_fname} exists. To overwrite, set 'overwrite=True'.")

            strength_fname = filenames.connectivity('strength',
                                                    method,
                                                    config.con_mode,
                                                    fband,
                                                    fmin,
                                                    fmax,
                                                    config.n_cycles_str,
                                                    parc_degree,
                                                    fsaverage=True,
                                                    src_mode=config.src_mode)
            if not op.exists(strength_fname) or overwrite:
                np.save(strength_fname, strengths)
            else:
                raise RuntimeError(f"File {strength_fname} exists. To overwrite, set 'overwrite=True'.")

            if config.parc_viz:
                matrix_viz_fname = filenames.connectivity('matrix',
                                                          method,
                                                          config.con_mode,
                                                          fband,
                                                          fmin,
                                                          fmax,
                                                          config.n_cycles_str,
                                                          config.parc_viz + '_averaged',
                                                          src_mode=config.src_mode)
                if not op.exists(matrix_viz_fname) or overwrite:
                    np.save(matrix_viz_fname, con_res_viz)
                else:
                    raise RuntimeError(f"File {matrix_viz_fname} exists. To overwrite, set 'overwrite=True'.")

    print(f"Finished connectivity calculation in {time.time()-start_time:.0f} seconds.")


