"""Convenience class for managing file paths."""

import os
import os.path as op

from bids import BIDSLayout

from ..utils import get_maxfiltered_filenames, get_raw_meg_filenames


class FileNames(object):
    """Convenience class for managing file paths."""
    def __init__(self, bids_root: str,
                 derivatives_dir: str,
                 recon_dir: str,
                 output_dir: str,
                 subject: str,
                 session: str = None,
                 run: int = None,
                 task: str = 'rest',
                 layout: BIDSLayout = None,
                 src_mode: str = None,
                 mode: str = None,
                 parcellation: str = None,
                 n_cycles_str: str = None):
        self.bids_root = bids_root
        self.output_dir = output_dir
        self.derivatives_dir = derivatives_dir
        self.recon_dir = recon_dir
        self.subject = 'sub-' + subject
        self.task = task
        self.src_mode = src_mode
        self.mode = mode
        self.parcellation = parcellation
        self.n_cycles_str = n_cycles_str

        for d in [self.bids_root, self.output_dir, self.derivatives_dir,
                  self.recon_dir]:
            os.makedirs(d, exist_ok=True)

        if not layout:
            layout = BIDSLayout(bids_root, derivatives=derivatives_dir)
        self.raw = get_raw_meg_filenames(self.bids_root,
                                         subject,
                                         session,
                                         run,
                                         layout=layout).pop()
        self.raw_mf = get_maxfiltered_filenames(self.bids_root,
                                                self.derivatives_dir,
                                                subject,
                                                session,
                                                run,
                                                layout=layout).pop()
        self._raw_mf_basename = op.splitext(op.basename(self.raw_mf))[0]

    @property
    def analysis_dir(self):
        analysis_dir = op.join(self.output_dir, 'analysis')
        os.makedirs(analysis_dir, exist_ok=True)
        return analysis_dir

    @property
    def figures_dir(self):
        figures_dir = op.join(self.output_dir, 'figures', self.subject)
        os.makedirs(figures_dir, exist_ok=True)
        return figures_dir

    @property
    def tmp_dir(self):
        tmp_dir = op.join(self.output_dir, 'tmp')
        os.makedirs(tmp_dir, exist_ok=True)
        return tmp_dir

    @property
    def src_dir(self):
        src_dir = op.join(self.analysis_dir, self.subject, 'src')
        os.makedirs(src_dir, exist_ok=True)
        return src_dir

    @property
    def bem_sol_dir(self):
        bem_sol_dir = op.join(self.analysis_dir, self.subject, 'bem')
        os.makedirs(bem_sol_dir, exist_ok=True)
        return bem_sol_dir

    @property
    def inv_dir(self):
        inv_dir = op.join(self.analysis_dir, self.subject, 'inverse')
        os.makedirs(inv_dir, exist_ok=True)
        return inv_dir

    @property
    def con_dir(self):
        con_dir = op.join(self.analysis_dir, self.subject, 'connectivity')
        os.makedirs(con_dir, exist_ok=True)
        return con_dir

    @property
    def trans_dir(self):
        trans_dir = op.join(self.analysis_dir, self.subject, 'trans')
        os.makedirs(trans_dir, exist_ok=True)
        return trans_dir

    @property
    def cov_dir(self):
        cov_dir = op.join(self.analysis_dir, self.subject, 'noisecov')
        os.makedirs(cov_dir, exist_ok=True)
        return cov_dir

    @property
    def epochs_dir(self):
        epochs_dir = op.join(self.analysis_dir, self.subject, 'epochs')
        os.makedirs(epochs_dir, exist_ok=True)
        return epochs_dir

    @property
    def fwd_dir(self):
        forward_dir = op.join(self.analysis_dir, self.subject, 'forward')
        os.makedirs(forward_dir, exist_ok=True)
        return forward_dir

    @property
    def ica_dir(self):
        ica_dir = op.join(self.analysis_dir, self.subject, 'ica')
        os.makedirs(ica_dir, exist_ok=True)
        return ica_dir

    @property
    def psd_dir(self):
        psd_dir = op.join(self.analysis_dir, self.subject, 'psd')
        os.makedirs(psd_dir, exist_ok=True)
        return psd_dir

    @property
    def confounds_dir(self):
        confounds_dir = op.join(self.analysis_dir, self.subject, 'confounds')
        os.makedirs(confounds_dir, exist_ok=True)
        return confounds_dir

    @property
    def short_epochs_no_eog_events(self):
        return op.join(self.epochs_dir, f'{self._raw_mf_basename}-short-no-blinks-epo.fif')

    @property
    def ica_recon_short_epochs_no_eog_events(self):
        return op.join(self.ica_dir, f'{self._raw_mf_basename}-short-no-blinks-cleaned-epo.fif')

    @property
    def ica(self):
        return op.join(self.ica_dir, f'{self.subject}-{self.task}-ica.fif')

    @property
    def ica_recon_raw(self):
        return op.join(self.ica_dir, f'{self._raw_mf_basename}-ica-recon.fif')

    @property
    def ica_recon_eog_epochs(self):
        return op.join(self.ica_dir, f'{self._raw_mf_basename}-eog-epochs-ica-recon-epo.fif')

    @property
    def ica_recon_ecg_epochs(self):
        return op.join(self.ica_dir, f'{self._raw_mf_basename}-ecg-epochs-ica-recon-epo.fif')

    @property
    def ecg_epochs(self):
        return op.join(self.epochs_dir, f'{self._raw_mf_basename}-ecg-epo.fif')

    @property
    def eog_epochs(self):
        return op.join(self.epochs_dir, f'{self._raw_mf_basename}-eog-epo.fif')

    @property
    def src(self):
        return op.join(self.src_dir, f'{self._raw_mf_basename}-src.fif')

    @property
    def bemmodel(self):
        return op.join(self.recon_dir, self.subject, 'bem', f'{self.subject}-head.fif')

    @property
    def bemsolution(self):
        return op.join(self.bem_sol_dir, f'{self._raw_mf_basename}-bem-sol.fif')

    @property
    def trans(self):
        return op.join(self.trans_dir, f'{self.subject}-trans.fif')

    @property
    def coreg_fig(self):
        return op.join(self.figures_dir, f'{op.splitext(op.basename(self.raw_mf))[0]}-coreg.png')

    @property
    def cov(self):
        return op.join(self.cov_dir, f'{self._raw_mf_basename}-cov.fif')

    @property
    def inv(self):
        return op.join(self.inv_dir, f'{self._raw_mf_basename}-inv.fif')

    @property
    def epochs(self):
        return op.join(self.epochs_dir, f'{self._raw_mf_basename}-epo.fif')

    @property
    def fwd(self):
        return op.join(self.fwd_dir, f'{self._raw_mf_basename}-fwd.fif')

    def psd(self, mode, n_cycles_str, parcellation):
        return op.join(self.psd_dir, f'{self._raw_mf_basename}_{mode}_n_cycles_{n_cycles_str}_{parcellation}-psd.npy')

    @property
    def psd_fig(self):
        return op.join(self.figures_dir, f'{self._raw_mf_basename}-psd.png')

    @property
    def psd_brain(self):
        return op.join(self.figures_dir, f'{self._raw_mf_basename}-psd-brain')

    @property
    def chpi_norm(self):
        return op.join(self.confounds_dir, f'{self._raw_mf_basename}-chpi_norm.txt')

    @property
    def report(self):
        return op.join(self.analysis_dir, self.subject, 'summary_report.html')

    def label_timecourse(self, mode, parc):
        return op.join(self.con_dir, f'{self._raw_mf_basename}_{mode}_{parc}_label_ts.npy')

    def connectivity(self, kind, method, mode, fband, fmin, fmax, n_cycles_str,
                     parcellation, fsaverage=False, seed=None, src_mode='mean_flip'):
        fmin = f'{fmin:.3f}'.replace('.', '_')
        fmax = f'{fmax:.3f}'.replace('.', '_')
        if kind == 'matrix':
            return op.join(self.con_dir,
                           f'{self._raw_mf_basename}_{src_mode}_connectivity-matrix_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}.npy')
        elif kind == 'degree':
            if fsaverage:
                return op.join(self.con_dir,
                               f'{self._raw_mf_basename}_{src_mode}_degree-map_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_fsaverage_{parcellation}.npy')
            else:
                return op.join(self.con_dir,
                               f'{self._raw_mf_basename}_{src_mode}_degree-map_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}.npy')
        elif kind == 'strength':
            if fsaverage:
                return op.join(self.con_dir,
                               f'{self._raw_mf_basename}_{src_mode}_strength-map_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_fsaverage_{parcellation}.npy')
            else:
                return op.join(self.con_dir,
                               f'{self._raw_mf_basename}_{src_mode}_strength-map_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}.npy')
        elif kind == 'one_to_all':
            if fsaverage:
                return op.join(self.con_dir,
                               f'{self._raw_mf_basename}_{src_mode}_one-to-all_seed-{seed}_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_fsaverage_{parcellation}.npy')
            else:
                return op.join(self.con_dir,
                               f'{self._raw_mf_basename}_{src_mode}_one-to-all_seed-{seed}_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}.npy')
        elif kind == 'circular_plot':
            return op.join(self.figures_dir,
                           f'{self._raw_mf_basename}_{src_mode}_connectivity_circular-plot_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}')
        elif kind == 'degree_plot':
            return op.join(self.figures_dir,
                           f'{self._raw_mf_basename}_{src_mode}_connectivity_degree-map_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}')
        elif kind == 'strength_plot':
            return op.join(self.figures_dir,
                           f'{self._raw_mf_basename}_{src_mode}_connectivity_strength-map_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}')
        elif kind == 'one_to_all_plot':
            return op.join(self.figures_dir,
                           f'{self._raw_mf_basename}_{src_mode}_connectivity_one-to-all_seed-{seed}_{method}_{mode}_n-cycles-{n_cycles_str}_{fband}_{fmin}-{fmax}Hz_{parcellation}')

    def artefact_norm(self, kind, fband, parc, blinks=True):
        if kind in ('eog', 'ecg'):
            if blinks:
                return op.join(self.confounds_dir,
                               f'{self._raw_mf_basename}-{kind}_artefact_norm_{fband}_{parc}')
            else:
                return op.join(self.confounds_dir,
                               f'{self._raw_mf_basename}-{kind}_no-blink_artefact_norm_{fband}_{parc}')
        else:
            raise RuntimeError("Invalid artefact kind")

    def artefact_norm_cleaned(self, kind, fband, parc, blinks=True):
        if kind in ('eog', 'ecg'):
            if blinks:
                return op.join(self.confounds_dir,
                               f'{self._raw_mf_basename}-{kind}_artefact_norm_{fband}_{parc}_cleaned')
            else:
                return op.join(self.confounds_dir,
                               f'{self._raw_mf_basename}-{kind}_no-blink_artefact_norm_{fband}_{parc}_cleaned')
        else:
            raise RuntimeError("Invalid artefact kind")
