import numpy as np
from scipy.interpolate import interp1d
import pyccl as ccl
import pyccl.ccllib as lib
import pyccl.nl_pt as pt
import glob
import pandas as pd
from nautilus import Sampler, Prior
from multiprocessing import Pool

import argparse

import os
os.environ["OMP_NUM_THREADS"] = "1"

parser = argparse.ArgumentParser()
parser.add_argument('-box_size', type=float, default=1000, help='Size of the box.')
parser.add_argument('-window_length', type=float, default=1501, help='smoothing scale.')
parser.add_argument('-n_cores', type=int, default=128, help='Number of CPU cores to use for multiprocessing.')
args = parser.parse_args()

from scipy.signal import savgol_filter
from scipy.interpolate import interp1d

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.hasHandlers():
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)

import pyccl as ccl
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(script_dir, ".."))

if root_dir not in sys.path:
    sys.path.append(root_dir)

rootpath = Path('/disks/shear16/herle/code/GNAT')
if str(rootpath) not in os.sys.path:
    os.sys.path.append(str(rootpath))

from src.galaxy_alignment_prediction_tool.predictor import galaxyAlignmentPredictor
from src.galaxy_alignment_prediction_tool.powerspectrum import powerSpectrum

import pandas as pd

# =====================================================
# Hankel transform  (UNCHANGED)
# =====================================================
def j0(x):
    out = np.ones_like(x)
    mask = x != 0
    out[mask] = np.sin(x[mask]) / x[mask]
    return out

def hankel_transform(r, delta_r, k_vals):
    dr = np.gradient(r)
    kr = np.outer(k_vals, r)
    kernel = j0(kr)
    integrand = kernel * (r**2 * dr * delta_r)
    return 4*np.pi * integrand.sum(axis=1)

# =====================================================

cosmo_ccl = ccl.Cosmology(
    Omega_c=0.306-0.0486,
    Omega_b=0.0486,
    h=0.681,
    sigma8=0.807,
    n_s=0.967
)

redshift_list = np.array([0])

kmin, kmax = 1e-5, 1e2

h = 0.681

rp_values2v = np.logspace(-1, np.log10(900), 200)

rp_array = rp_values2v
r_array  = rp_array

pi_max = 100.0

k_array_single = np.geomspace(kmin, kmax, 1000)
k_array = np.tile(k_array_single, (len(redshift_list), 1, 1)).T
pk_input = np.zeros((len(k_array_single), 1, len(redshift_list)))

powerSpectrumHandler = powerSpectrum()
for idx_z, z in enumerate(redshift_list):
    pkmm_ccl = powerSpectrumHandler.ccl_power_spectrum(
        cosmo=cosmo_ccl,
        k_input=k_array_single,
        redshift=z,
        pk_type='nonlinear_matter'
    )
    pk_input[:, 0, idx_z] = -np.pi**2 * pkmm_ccl * h**3

predictor = galaxyAlignmentPredictor(
    cosmology=cosmo_ccl,
    redshift_list=redshift_list,
    logger=logger,
)

predictor.initialise_power_spectra(
    k_input=k_array,
    pk_input=pk_input,
    probetype_order=['g+'],
)

predictor.calculate_estimators(
    rp_support=rp_array,
    beta_shape=0,
    beta_density=0,
    pi_max=pi_max,
)

w_arr, xi_arr = predictor.return_all_estimators_as_arrays(
    rp_support=rp_array,
    r_support=r_array,
)

w_2v = w_arr[:, 0, 0]



modes = ['STRONG_JETS_published']


k_native = np.logspace(-5, 2, 1000001)   # h/Mpc

C1rhocrit = 0.0134
z_i = 0.0
scale_factor = 1.0 / (1.0 + z_i)
scaling = C1rhocrit * cosmo_ccl['Omega_m'] / (np.pi**2) / ccl.growth_factor(cosmo_ccl, scale_factor)

from getdist import plots, MCSamples

def compute_chi2(logl, samples, corr):
    logL_max = np.max(logl)
    chi2_eff = -2 * logL_max
    Ndata = len(corr)
    Nparams_flat = samples.shape[1]
    Ndof = Ndata - Nparams_flat
    chi2_red = chi2_eff / Ndof
    return chi2_eff, chi2_red

def read_nautilus_samples(npz_filename):
    data = np.load(npz_filename)
    samples = data['samples']
    weights = data['weights']
    logl    = data['logl']
    return samples, weights, logl

names  = ['A1_v', 'b_v']
labels = ['A1_v', 'b_v']

# bin_labels       = ['0_10', '10_15', '15_20', '20_25', '25_30', '30_50']
# delta_v_bin_labels = ['bin0', 'bin1', 'bin2', 'bin3', 'bin4', 'bin5']

# void_bins = [(0,10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 50)]
# Rv_median = {
#     'FIDUCIAL': [7.653, 12.359, 17.160, 21.995, 26.814, 32.069],
# }

# bin_labels       = ['0_10', '10_20', '20_30',]
# delta_v_bin_labels = ['bin0', 'bin1', 'bin2']

# void_bins = [(0, 10), (10, 20), (20, 30)]

# Rv_median = {
#     'FIDUCIAL': [7.877, 13.719, 22.214],          # L1_m9
#     'WEAK_AGN': [7.853, 13.718, 22.294],           # fgas +2sigma
#     'STRONG_AGN': [7.787, 13.653, 22.256],          # fgas -2sigma
#     'STRONGER_AGN': [7.819, 13.658, 22.273],        # fgas -4sigma
#     'STRONGEST_AGN': [7.820, 13.623, 22.204],      # fgas -8sigma
#     'STRONG_SUPERNOVA': [7.982, 13.820, 22.504],   # M* -sigma
#     'JETS_published': [7.770, 13.549, 22.091],     # Jets
#     'STRONG_JETS_published': [7.788, 13.531, 22.218] # Jets fgas -4sigma
# }

bin_labels       = ['10_20']
delta_v_bin_labels = ['bin1']

void_bins = [(10, 20)]

Rv_median = {
    'STRONG_JETS_published': [13.531] # Jets fgas -4sigma
}


rmax_trunc = 400.0
chi2_results = {mode: {'bin_label': [], 'chi2_red': []} for mode in modes}
fit_rp_edges = np.logspace(np.log10(6.0), np.log10(500.0), 12)


# =====================================================
# NEW: xi_vm → T_I template on rp_array
# Encapsulates the Hankel + smooth + predictor pipeline
# so it can be called once per JK patch.
# =====================================================
def xi_vm_to_T_I(r_xi_in, xi_vm_in, k_eval=None, interp_kind='cubic'):
    """
    k_eval: k grid for the Hankel transform.
    - None  → use the full k_native (1M points), for the mean template
    - pass k_array_single (1000 points) for per-patch calls: 1000x faster,
      sufficient accuracy for covariance estimation
    """
    if k_eval is None:
        k_eval = k_native   # full precision for mean template

    r_fine  = np.logspace(np.log10(r_xi_in.min()), np.log10(r_xi_in.max()), 1000)
    r_fine = np.clip(r_fine, r_xi_in.min(), r_xi_in.max())  # ← add this
    xi_fine = interp1d(r_xi_in, xi_vm_in, kind=interp_kind)(r_fine)

    mask_r   = r_fine <= rmax_trunc
    r_trunc  = r_fine[mask_r]
    xi_trunc = xi_fine[mask_r]

    delta_v = hankel_transform(r_trunc, xi_trunc, k_eval) 
    
    # Guard: noisy patches (few large voids) can produce NaN/inf
    # Replace with zeros so that patch contributes nothing to the template
    if not np.all(np.isfinite(delta_v)):
        print(f"    WARNING: non-finite delta_v, replacing with zeros")
        delta_v = np.where(np.isfinite(delta_v), delta_v, 0.0)

    logk_target = np.log10(k_array_single)

    if k_eval is k_native:
        # interpolate from dense grid down to k_array_single
        delta_v_on_target = interp1d(
            np.log10(k_eval), delta_v,
            kind='linear', bounds_error=False, fill_value=0.0
        )(logk_target)
    else:
        # k_eval IS k_array_single — no interpolation needed
        delta_v_on_target = delta_v

    # smoothing + predictor unchanged from here
    N_log        = 20000
    logk_uniform = np.linspace(logk_target.min(), logk_target.max(), N_log)
    delta_uniform = interp1d(logk_target, delta_v_on_target, kind='linear')(logk_uniform)

    window_length = int(args.window_length)
    polyorder     = 3
    delta_uniform_smooth = savgol_filter(delta_uniform, window_length, polyorder)
    delta_v_smoothed = interp1d(logk_uniform, delta_uniform_smooth, kind='linear')(logk_target)

    pk_input_patch = np.zeros((len(k_array_single), 1, len(redshift_list)))
    for idx_z_p in range(len(redshift_list)):
        pk_input_patch[:, 0, idx_z_p] = -np.pi**2 * delta_v_smoothed

    predictor.initialise_power_spectra(k_input=k_array, pk_input=pk_input_patch, probetype_order=['g+'])
    predictor.calculate_estimators(rp_support=rp_array, beta_shape=0, beta_density=0, pi_max=pi_max)
    w_arr_p, _ = predictor.return_all_estimators_as_arrays(rp_support=rp_array, r_support=r_array)
    return w_arr_p[:, 0, 0] * scaling


# =====================================================
# MODIFIED: rebin_measurement now also returns A_rebin
# so that JK arrays can be rebinned consistently.
#   jk_rebinned = jk_array @ A_rebin.T
# =====================================================
def rebin_measurement(rp, wvp, cov, edges):
    """
    Average wvp into coarser bins defined by edges.
    Propagates the full covariance correctly.
    Returns (rp_out, wvp_out, cov_out, A_rebin) where
    A_rebin has shape (n_bins_out, n_rp_in) and can be applied
    to any JK array as:  jk_rebinned = jk_array @ A_rebin.T
    """
    n_out = len(edges) - 1

    A = np.zeros((n_out, len(rp)))
    for j in range(n_out):
        mask = (rp >= edges[j]) & (rp < edges[j+1])
        if mask.sum() > 0:
            A[j, mask] = 1.0 / mask.sum()

    wvp_rebinned = A @ wvp
    rp_rebinned  = A @ rp
    cov_rebinned = A @ cov @ A.T

    nonempty = np.array([
        (rp >= edges[j]).any() and (rp < edges[j+1]).any()
        for j in range(n_out)
    ])

    return (
        rp_rebinned[nonempty],
        wvp_rebinned[nonempty],
        cov_rebinned[np.ix_(nonempty, nonempty)],
        A[nonempty],          # shape (n_bins_out, n_rp_in)
    )


# =====================================================
# Main loop
# =====================================================
for i in range(len(modes)):

    print("-----------------------------")
    print(modes[i])
    print("-----------------------------")

    for bin_idx, (void_bin, bin_label, delta_bin_label) in enumerate(
        zip(void_bins, bin_labels, delta_v_bin_labels)
    ):
        Rv = Rv_median[modes[i]][bin_idx]

        print(f"  -- Void bin: {void_bin}, Rv={Rv}, bin_label={bin_label}")

        lower_rp_VI  = 6.0
        upper_rp_VI  = 2.5 * Rv

        lower_rp_VII = 4.0 * Rv
        upper_rp_VII = 500.0

        #run      = 'L2800N5040'
        run      = 'L1000N1800'
        redshift = '0.0'

        df_corr = pd.read_hdf(
            f'/disks/shear16/herle/correlations1/'
            f'correlations_joint_revolver_{bin_label}hMpc_{run}'
            f'_HYDRO_{modes[i]}_{redshift}_env_dep_analytical_morerp__fullt_npatch64_centrals.h5',
            key='a'
        )

        r_xi  = df_corr['xi_vm_r'].values
        xi_vm = df_corr['xi_vm'].values

        # --------------------------------------------------
        # Mean template from the full-sample xi_vm
        # (used in the likelihood; replaces the old inline pipeline block)
        # --------------------------------------------------
        print("  Computing mean T_I template (full sample)...")
        wVI = xi_vm_to_T_I(r_xi, xi_vm)

        wVII = w_2v.copy() * scaling

        model_rp = rp_array
        model_mask_VI  = (model_rp >= lower_rp_VI)  & (model_rp <= upper_rp_VI)
        model_mask_VII = (model_rp >= lower_rp_VII) & (model_rp <= upper_rp_VII)

        # -------------------------------------------------
        # Load wvp JK realizations  (UNCHANGED)
        # -------------------------------------------------
        wvp_JK_measured = np.load(
            f'/disks/shear16/herle/correlations1/'
            f'wvp_xip_jk_voids_joint_revolver_{bin_label}hMpc_{run}'
            f'_HYDRO_{modes[i]}_{redshift}_env_dep_analytical_morerp_fullt_npatch64_centrals.npy'
        )

        rp_meas  = df_corr['wvp_rp'].values
        wvp_meas = df_corr['wvp_xip'].values

        mask_VI  = (rp_meas >= lower_rp_VI)  & (rp_meas <= upper_rp_VI)
        mask_VII = (rp_meas >= lower_rp_VII) & (rp_meas <= upper_rp_VII)
        mask_total = mask_VI | mask_VII

        rp_cut = rp_meas[mask_total]
        corr   = wvp_meas[mask_total]

        wvp_JK_cut = wvp_JK_measured[:, mask_total]   # (NPatches, N_cut)
        NPatches   = wvp_JK_cut.shape[0]
        print('Npatches: ', NPatches)

        # -------------------------------------------------
        # NEW: Load xi_vm JK realizations and compute T_I per patch.
        #
        # Expected file shape: (NPatches, len(r_xi))
        # The pipeline (Hankel → smooth → predictor) is run once per patch,
        # so smoothing happens before the covariance is assembled — the
        # statistically correct order.
        # -------------------------------------------------
        xi_vm_JK_measured = np.load(
            f'/disks/shear16/herle/correlations1/'
            f'xi_vm_jk_voids_joint_revolver_{bin_label}hMpc_{run}'
            f'_HYDRO_{modes[i]}_{redshift}_env_dep_analytical_morerp_fullt_npatch64_centrals.npy'
        )
        # shape: (NPatches, len(r_xi))

        print(f"  Computing T_I per JK patch ({NPatches} patches)...")
        T_I_JK_model = np.zeros((NPatches, len(rp_array)))
        for patch_idx in range(NPatches):
            T_I_JK_model[patch_idx] = xi_vm_to_T_I(
                    r_xi, xi_vm_JK_measured[patch_idx],
                    k_eval=k_array_single,      # 1000 pts instead of 1M
                    interp_kind='linear'
                )
            if (patch_idx + 1) % 25 == 0:
                print(f"    patch {patch_idx + 1}/{NPatches}")

        # Interpolate T_I_JK from model_rp to the pre-rebin measurement rp grid.
        # Only the VI region receives a template contribution; VII uses the fixed
        # cosmological T_II so its JK variation is zero.
        mask_VI_in_cut = mask_VI[mask_total]   # boolean mask: which rp_cut entries are VI

        T_I_JK_at_rp_cut = np.zeros((NPatches, len(rp_cut)))
        for patch_idx in range(NPatches):
            T_I_JK_at_rp_cut[patch_idx, mask_VI_in_cut] = np.interp(
                rp_cut[mask_VI_in_cut],
                model_rp[model_mask_VI],
                T_I_JK_model[patch_idx, model_mask_VI]
            )
            # VII entries stay zero: T_II is cosmological, no JK variation

        # -------------------------------------------------
        # Build C_ww from wvp JK patches only
        # (used as seed for iter 0 and for plot error bars)
        # -------------------------------------------------
        wvp_mean = np.mean(wvp_JK_cut, axis=0)
        wvp_diff = wvp_JK_cut - wvp_mean
        cov_ww   = ((NPatches - 1) / NPatches) * (wvp_diff.T @ wvp_diff)

        # Rebin: now returns A_rebin so JK arrays can be rebinned consistently
        rp_cut, corr, cov_ww_rebinned, A_rebin = rebin_measurement(
            rp_cut, corr, cov_ww, fit_rp_edges
        )

        # Rebin both JK arrays with the same averaging matrix
        wvp_JK_rebinned = wvp_JK_cut       @ A_rebin.T   # (NPatches, N_rebinned)
        T_I_JK_rebinned = T_I_JK_at_rp_cut @ A_rebin.T   # (NPatches, N_rebinned)

        # VI/VII masks on the rebinned rp_cut  (UNCHANGED logic)
        mask_data_VI  = (rp_cut >= lower_rp_VI)  & (rp_cut <= upper_rp_VI)
        mask_data_VII = (rp_cut >= lower_rp_VII) & (rp_cut <= upper_rp_VII)

        # -------------------------------------------------
        # Model functions (inv_cov now passed explicitly to
        # allow the iteration loop to swap it cleanly)
        # -------------------------------------------------
        def model_wVI(p):
            A1_v = p[0]
            return model_rp[model_mask_VI], wVI[model_mask_VI] * A1_v

        def model_wVII(p):
            A1_v = p[0]
            b_v  = p[1]
            return model_rp[model_mask_VII], wVII[model_mask_VII] * A1_v * b_v

        def log_likelihood(p, inv_cov_ll):
            rp_model_VI,  wVI_model  = model_wVI(p)
            rp_model_VII, wVII_model = model_wVII(p)

            rp_model_total   = np.concatenate([rp_model_VI,  rp_model_VII])
            corr_model_total = np.concatenate([wVI_model, wVII_model])

            corr_model_interpol = np.interp(rp_cut, rp_model_total, corr_model_total)

            delta = corr - corr_model_interpol
            chisq = delta.dot(inv_cov_ll.dot(delta.T))
            ll = -0.5 * chisq
            if np.isnan(ll):
                return -np.inf, chisq
            return ll, chisq

        prior_obj = Prior()
        param_names = ['A1_v', 'b_v']
        prior_obj.add_parameter('A1_v', dist=(-1.0, 20.0))
        prior_obj.add_parameter('b_v',  dist=(-10.0, 10.0))

        box_size = args.box_size
        n_cores  = args.n_cores

        # =================================================
        # NEW: two-iteration covariance correction
        #
        # iter 0  (file_tag=''):
        #   cov = C_ww  (same as original code)
        #   resume=True so existing chains can be reused
        #   → yields A1_ref for iter 1
        #
        # iter 1  (file_tag='_correctedcov'):
        #   cov = C_res = JK_cov(wvp_JK - A1_ref * T_I_JK)
        #   This automatically encodes
        #       C_ww  -  2*A1*C_wT  +  A1^2*C_TT
        #   i.e. the cross-covariance between the void
        #   profile template and the wvp measurement.
        #   The b_v term drops out because T_II has no
        #   JK variation (it cancels in the residual mean).
        #   → final inference result
        # =================================================
        n_iter = 2
        A1_ref = None   # MAP A1_v from previous iteration

        for it in range(n_iter):

            if it == 0:
                # Seed: plain measurement covariance
                cov_iter = cov_ww_rebinned
                file_tag  = ''        # same filename as original → resume if exists
                resume_it = False
            else:
                # Corrected covariance: residual of (wvp - A1*T_I) across patches.
                # b_v does not enter because T_II is constant across patches and
                # cancels when computing the deviation from the JK mean.
                r_JK   = wvp_JK_rebinned - A1_ref * T_I_JK_rebinned
                r_mean = np.mean(r_JK, axis=0)
                r_diff = r_JK - r_mean
                cov_iter = ((NPatches - 1) / NPatches) * (r_diff.T @ r_diff)
                file_tag  = '_correctedcov'
                resume_it = False

            inv_cov_iter = np.linalg.pinv(cov_iter)

            # Freeze inv_cov into the closure via default argument
            def loglikelihood_fn(p_dict, _inv_cov=inv_cov_iter):
                p = np.array([p_dict[key] for key in param_names])
                logl, _ = log_likelihood(p, _inv_cov)
                return logl

            filename_base = (
                f'/disks/shear16/herle/models/models/'
                f'nautilus_chain_revolver_{modes[i]}_voids_{box_size}'
                f'_Rv{bin_label}Mpc_seperate_env_dep_analytical_xivmhankel'
                f'_morerp_rebinned_unsmoothed_fullt_centrals_hcheck_npatch64_new_centrals{file_tag}'
            )

            # Freeze loglikelihood_fn and filename into the closure
            def run_sampler(_fn=loglikelihood_fn, _base=filename_base, _resume=resume_it):
                n_live  = 5000
                sampler = Sampler(
                    prior_obj,
                    _fn,
                    n_live=n_live,
                    pool=n_cores if n_cores > 1 else None,
                    filepath=_base + '.h5',
                    resume=_resume,
                    n_networks=32,
                )
                sampler.run(verbose=True, discard_exploration=True)
                points, log_w, log_l = sampler.posterior()
                weights_s = np.exp(log_w)
                logz      = sampler.log_z
                np.savez(
                    _base + '.npz',
                    samples=points, logl=log_l,
                    weights=weights_s, logz=logz
                )
                print(f"Saved results to {_base}.npz")

            if __name__ == '__main__':
                run_sampler()

            samples, weights, logl = read_nautilus_samples(filename_base + '.npz')

            # MAP A1_v to seed the next iteration's residual covariance
            map_idx = np.argmax(logl)
            A1_ref  = samples[map_idx, 0]
            print(f"  [iter {it}  tag='{file_tag}']  MAP A1_v = {A1_ref:.4f}")

        # --- End iteration loop ---
        # samples / weights / logl now hold the final (corrected-cov) chain

        getdist = MCSamples(samples=samples,
                            weights=weights,
                            names=names,
                            labels=labels,
                            ignore_rows=0)

        chi2_eff, chi2_red = compute_chi2(logl, samples, corr)
        print(f"[{modes[i]}] Reduced Chi2: ", chi2_red)

        chi2_results[modes[i]]['bin_label'].append(bin_label)
        chi2_results[modes[i]]['chi2_red'].append(chi2_red)

        d = getdist.get1DDensity('A1_v')
        xyind = np.where(d.P == np.amax(d.P))
        A1v = d.x[xyind[0]][0]
        errors_density = d.getLimits(0.68)
        A1v_error = (errors_density[1] - errors_density[0]) / 2.0

        d = getdist.get1DDensity('b_v')
        xyind = np.where(d.P == np.amax(d.P))
        bv = d.x[xyind[0]][0]
        errors_density = d.getLimits(0.68)
        bv_error = (errors_density[1] - errors_density[0]) / 2.0

        map_idx  = np.argmax(logl)
        A1_best  = samples[map_idx, 0]
        bv_best  = samples[map_idx, 1]

        wVI_bestfit  = wVI  * A1_best
        wVII_bestfit = wVII * A1_best * bv_best

        Nsamp        = 500
        weights_norm = weights / np.sum(weights)
        inds         = np.random.choice(len(samples), size=Nsamp, p=weights_norm)
        posterior_draws = samples[inds]

        A1_draws = posterior_draws[:, 0]
        bv_draws = posterior_draws[:, 1]

        wVI_ens  = []
        wVII_ens = []

        for A1, bv_d in zip(A1_draws, bv_draws):
            wVI_ens.append(wVI * A1)
            wVII_ens.append(wVII * A1 * bv_d)

        wVI_ens  = np.array(wVI_ens)
        wVII_ens = np.array(wVII_ens)

        p16_VI,  p50_VI,  p84_VI  = np.percentile(wVI_ens,  [16, 50, 84], axis=0)
        p16_VII, p50_VII, p84_VII = np.percentile(wVII_ens, [16, 50, 84], axis=0)

        # Plot error bars: C_ww diagonal — these represent the measurement
        # uncertainty on wvp itself, independent of the model template.
        # C_res is used only in the likelihood, not for display.
        err_cut = np.sqrt(np.diag(cov_ww_rebinned))

        color = 'k'
        label = modes[i]

        fig, (ax_main, ax_res) = plt.subplots(
            2, 1,
            figsize=(14, 14),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05}
        )

        ax_main.plot(model_rp[model_mask_VII], model_rp[model_mask_VII] * wVII_bestfit[model_mask_VII], color=color)
        ax_main.plot(model_rp[model_mask_VI],  model_rp[model_mask_VI]  * wVI_bestfit[model_mask_VI],  color=color)

        ax_main.errorbar(rp_cut, rp_cut * corr, yerr=rp_cut * err_cut,
                         fmt='o', capsize=3, color=color, label=label)

        ax_main.fill_between(
            model_rp[model_mask_VI],
            model_rp[model_mask_VI] * p16_VI[model_mask_VI],
            model_rp[model_mask_VI] * p84_VI[model_mask_VI],
            alpha=0.25, color=color
        )
        ax_main.fill_between(
            model_rp[model_mask_VII],
            model_rp[model_mask_VII] * p16_VII[model_mask_VII],
            model_rp[model_mask_VII] * p84_VII[model_mask_VII],
            alpha=0.25, color=color
        )

        model_at_data = np.full_like(rp_cut, np.nan)
        model_at_data[mask_data_VI] = np.interp(
            rp_cut[mask_data_VI],
            model_rp[model_mask_VI],
            wVI_bestfit[model_mask_VI]
        )
        model_at_data[mask_data_VII] = np.interp(
            rp_cut[mask_data_VII],
            model_rp[model_mask_VII],
            wVII_bestfit[model_mask_VII]
        )

        residual = 100.0 * (corr - model_at_data) / corr
        frac_err = 100.0 * err_cut / np.abs(corr)

        ax_res.errorbar(rp_cut, residual, yerr=frac_err,
                        fmt='o', capsize=3, color=color)

        ax_main.axvspan(lower_rp_VI,  upper_rp_VI,  color='grey', alpha=0.08, zorder=0)
        ax_main.axvspan(lower_rp_VII, upper_rp_VII, color='grey', alpha=0.08, zorder=0)
        ax_res.axvspan(lower_rp_VI,   upper_rp_VI,  color='grey', alpha=0.08, zorder=0)
        ax_res.axvspan(lower_rp_VII,  upper_rp_VII, color='grey', alpha=0.08, zorder=0)

        ax_main.axhline(0, color='k', ls=':')
        ax_main.set_xscale('log')
        ax_main.set_xlim(1, 600)
        ax_main.set_ylabel(r'$r_p w_{\mathrm{V}+}\,[\mathrm{Mpc}^2/h^2]$')
        ax_main.legend(frameon=False)
        ax_main.set_title(
            f'{modes[i]}  |  $R_v = {void_bin[0]}$–${void_bin[1]}$ Mpc/$h$  '
            f'|  $\\langle R_v \\rangle = {Rv:.2f}$ Mpc/$h$',
            fontsize=12
        )

        ax_res.axhline(0, color='k', ls=':')
        ax_res.text(
            0.02, 0.92,
            f'$\\chi^2_{{\\rm red}} = {chi2_red:.2f}$',
            transform=ax_res.transAxes,
            fontsize=12,
            va='top'
        )
        ax_res.set_xscale('log')
        ax_res.set_ylim(-200, 200)
        ax_res.set_xlabel(r'$r_p$ [Mpc/h]')
        ax_res.set_ylabel(r'$(\mathrm{Data}-\mathrm{Model})/\mathrm{Data}$ [%]')

        plt.tight_layout()
        plt.savefig(
            f'/disks/shear16/herle/code/plots/'
            f'check_fits_{modes[i]}_{bin_label}_2p8_seperate_env_dep_analytical_xivmhankel'
            f'_morerp_rebinned_unsmoothed_fullt_centrals_correctedcov_hcheck_npatch64_new_centrals.png'
        )

        map_idx = np.argmax(logl)

        print("=" * 50)

        for param_idx, name in enumerate(names):
            d = getdist.get1DDensity(name)
            xyind = np.where(d.P == np.amax(d.P))
            marginal_mode = d.x[xyind[0]][0]
            errors_density = d.getLimits(0.68)
            lower_error = errors_density[0]
            upper_error = errors_density[1]
            joint_map_val = samples[map_idx, param_idx]
            print(f"\n{name}:")
            print(f"  Marginalised mode: {marginal_mode:.4f}  "
                  f"+{upper_error - marginal_mode:.4f} / -{marginal_mode - lower_error:.4f}")
            print(f"  Joint MAP value:   {joint_map_val:.4f}")

        g = plots.get_subplot_plotter()
        g.settings.fig_width_inch  = 12
        g.settings.legend_fontsize = 25
        g.settings.fontsize        = 25
        g.settings.axes_labelsize  = 30
        g.settings.axes_fontsize   = 25

        g.triangle_plot(
            [getdist],
            ['A1_v', 'b_v'],
            filled=[True],
            marker_args={'lw': 1.5},
            contour_colors=['k'],
            legend_kwargs={'frameon': False, 'ncol': 2}
        )

        plt.savefig(
            f'/disks/shear16/herle/code/plots/'
            f'check_contours_{modes[i]}_{bin_label}_2p8_seperate_env_dep_analytical_xivmhankel'
            f'_morerp_rebinned_unsmoothed_fullt_centrals_correctedcov_hcheck_npatch64_new_centrals.png'
        )
        plt.close()


# =====================================================
# chi2 saving and summary plot  (UNCHANGED logic)
# =====================================================

window_length = int(args.window_length)
chi2_save_path = (
    f'/disks/shear16/herle/code/temp_data/'
    f'chi2red_resultsnpatch64_smoothing_length{window_length}_new_centrals.npz'
)

save_dict = {}
for mode in modes:
    save_dict[f'{mode}_bin_labels'] = np.array(chi2_results[mode]['bin_label'])
    save_dict[f'{mode}_chi2_red']   = np.array(chi2_results[mode]['chi2_red'])

np.savez(chi2_save_path, **save_dict)
print(f"Saved chi2 results to {chi2_save_path}")

fig, ax = plt.subplots(figsize=(8, 5))
for mode in modes:
    ax.plot(
        chi2_results[mode]['bin_label'],
        chi2_results[mode]['chi2_red'],
        marker='o', linewidth=2, label=mode
    )
ax.axhline(1, ls='--', lw=1, color='k')
ax.set_xlabel(r'$R_v$ bin')
ax.set_ylabel(r'$\chi^2_{\rm red}$')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(
    '/disks/shear16/herle/code/plots/'
    f'chi2red_vs_Rvbin_env_dep_analytical_xivmhankel_window_length{window_length}_new_centrals.png',
    dpi=300, bbox_inches='tight'
)
plt.close()