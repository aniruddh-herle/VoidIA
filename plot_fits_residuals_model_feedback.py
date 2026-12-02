"""
Standalone plotting script: 1×3 combined figure — 4 FLAMINGO HYDRO modes
overlaid per void-radius bin, 1 Gpc box.

Modes shown:
    HYDRO_FIDUCIAL              (posterior band + chi2 annotation)
    HYDRO_WEAK_AGN
    HYDRO_STRONG_SUPERNOVA
    HYDRO_STRONG_JETS_published

Usage:
    python plot_combined_fits_1x3_1gpc_modes.py [-box_size 1000] [-run L1000N1800]
    python plot_combined_fits_1x3_1gpc_modes.py [-box_size 1000] [-run L1000N1800] -rerun
"""

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from getdist import MCSamples
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from mnras import *

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("-box_size", type=int,  default=1000)
parser.add_argument("-run",      type=str,  default="L1000N1800")
parser.add_argument("-rerun",    action="store_true", default=False)
args     = parser.parse_args()
BOX_SIZE = args.box_size
RUN      = args.run
RERUN    = args.rerun

os.environ["OMP_NUM_THREADS"] = "1"

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOTPATH = Path("/disks/shear16/herle/code/GNAT")
if str(ROOTPATH) not in sys.path:
    sys.path.append(str(ROOTPATH))

CORR_DIR   = Path("/disks/shear16/herle/correlations1")
MODELS_DIR = Path("/disks/shear16/herle/models/models")
PLOTS_DIR  = Path("/disks/shear16/herle/code/plots")
CACHE_DIR  = Path("/disks/shear16/herle/code/temp_data")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if RERUN:
    logger.info("RERUN flag set — ignoring existing caches and recomputing all.")

# ── GNAT imports ───────────────────────────────────────────────────────────────
import pyccl as ccl
from src.galaxy_alignment_prediction_tool.powerspectrum import powerSpectrum
from src.galaxy_alignment_prediction_tool.predictor import galaxyAlignmentPredictor

# ═══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def j0(x):
    out = np.ones_like(x)
    mask = x != 0
    out[mask] = np.sin(x[mask]) / x[mask]
    return out


def hankel_transform(r, delta_r, k_vals):
    dr  = np.gradient(r)
    kr  = np.outer(k_vals, r)
    integrand = j0(kr) * (r**2 * dr * delta_r)
    return 4 * np.pi * integrand.sum(axis=1)


def rebin_measurement(rp, wvp, cov, edges):
    n_out = len(edges) - 1
    A = np.zeros((n_out, len(rp)))
    for j in range(n_out):
        mask = (rp >= edges[j]) & (rp < edges[j + 1])
        if mask.sum() > 0:
            A[j, mask] = 1.0 / mask.sum()
    wvp_rb = A @ wvp
    rp_rb  = A @ rp
    cov_rb = A @ cov @ A.T
    nonempty = np.array(
        [(rp >= edges[j]).any() and (rp < edges[j + 1]).any()
         for j in range(n_out)]
    )
    return rp_rb[nonempty], wvp_rb[nonempty], cov_rb[np.ix_(nonempty, nonempty)]


def read_nautilus_samples(path):
    data = np.load(path)
    return data["samples"], data["weights"], data["logl"]


def compute_chi2_red(logl, samples, corr):
    chi2_eff = -2 * np.max(logl)
    ndof     = len(corr) - samples.shape[1]
    return chi2_eff / ndof


# ═══════════════════════════════════════════════════════════════════════════════
# Cosmology & grids
# ═══════════════════════════════════════════════════════════════════════════════

cosmo_ccl = ccl.Cosmology(
    Omega_c=0.306 - 0.0486,
    Omega_b=0.0486,
    h=0.681,
    sigma8=0.807,
    n_s=0.967,
)

H             = 0.681
redshift_list = np.array([0])
kmin, kmax    = 1e-5, 1e2
pi_max        = 100.0
rmax_trunc    = 400.0               # Mpc/h

rp_array       = np.logspace(-1, np.log10(900), 200)
k_array_single = np.geomspace(kmin, kmax, 1000)
k_array        = np.tile(k_array_single, (len(redshift_list), 1, 1)).T
k_native       = np.logspace(-5, 2, 1_000_001)   # h/Mpc

C1rhocrit = 0.0134
z_i       = 0.0
a_i       = 1.0 / (1.0 + z_i)
scaling   = (C1rhocrit * cosmo_ccl["Omega_m"]
             / np.pi**2
             / ccl.growth_factor(cosmo_ccl, a_i))

fit_rp_edges  = np.logspace(np.log10(6.0), np.log10(500.0), 12)   # ~11 bins
SAVGOL_WINDOW = 1501                                               # must be odd

# ── Matter–matter power spectrum → w_2v  (shared across all HYDRO modes) ─────
pk_input_mm = np.zeros((len(k_array_single), 1, len(redshift_list)))
psHandler   = powerSpectrum()
for idx_z, z in enumerate(redshift_list):
    pkmm = psHandler.ccl_power_spectrum(
        cosmo=cosmo_ccl, k_input=k_array_single,
        redshift=z, pk_type="nonlinear_matter",
    )
    pk_input_mm[:, 0, idx_z] = -np.pi**2 * pkmm * H**3

predictor = galaxyAlignmentPredictor(
    cosmology=cosmo_ccl, redshift_list=redshift_list, logger=logger,
)

# ── Cache: w_2v ───────────────────────────────────────────────────────────────
_w2v_cache = CACHE_DIR / f"w_2v_{RUN}_{BOX_SIZE}.npy"
if not RERUN and _w2v_cache.exists():
    logger.info(f"Loading w_2v from cache ({_w2v_cache.name}) …")
    w_2v = np.load(_w2v_cache)
else:
    predictor.initialise_power_spectra(
        k_input=k_array, pk_input=pk_input_mm, probetype_order=["g+"],
    )
    predictor.calculate_estimators(
        rp_support=rp_array, beta_shape=0, beta_density=0, pi_max=pi_max,
    )
    w_arr, _ = predictor.return_all_estimators_as_arrays(
        rp_support=rp_array, r_support=rp_array,
    )
    w_2v = w_arr[:, 0, 0]   # matter–matter estimator (region VII template)
    np.save(_w2v_cache, w_2v)
    logger.info(f"Computed and cached w_2v → {_w2v_cache}")

# ═══════════════════════════════════════════════════════════════════════════════
# Mode & bin definitions
# ═══════════════════════════════════════════════════════════════════════════════

# (mode_key, color, legend_label)
PLOT_MODES = [
    ("HYDRO_FIDUCIAL",              "#117733", r"L1$\_$m9"),
    ("HYDRO_WEAK_AGN",              "#ABD0E6", r"fgas$+2\sigma$"),
    ("HYDRO_STRONG_SUPERNOVA",      "#FF8C40", r"M*$-\sigma$"),
    # ("HYDRO_STRONG_JETS_published", "#55E18E", r"Jets fgas$-4\sigma$"),
]
FIDUCIAL_MODE  = "HYDRO_FIDUCIAL"
FIDUCIAL_COLOR = PLOT_MODES[0][1]

MODE_COLOR = {k: c for k, c, _ in PLOT_MODES}
MODE_LABEL = {k: l for k, _, l in PLOT_MODES}

REDSHIFT   = "0.0"
bin_labels = ["0_10",  "10_20", "20_30"]
void_bins  = [(0, 10), (10, 20), (20, 30)]
Rv_medians = [8.23,    14.82,   23.65   ]

names  = ["A1_v", "b_v"]
labels = ["A1_v", "b_v"]

# ═══════════════════════════════════════════════════════════════════════════════
# Per-mode, per-bin computation
# ═══════════════════════════════════════════════════════════════════════════════

# all_data[mode_key] → list of bin dicts (index = bin_idx)
all_data = {}

for mode_key, color, lbl in PLOT_MODES:

    all_data[mode_key] = []

    for bin_idx, (void_bin, bin_label, Rv) in enumerate(
            zip(void_bins, bin_labels, Rv_medians)):

        logger.info(f"[{mode_key}] bin {bin_label}  (Rv={Rv:.2f} Mpc/h) …")

        # ── Cache: per-mode per-bin ────────────────────────────────────────────
        _bin_cache = (CACHE_DIR
                      / f"bin_{mode_key}_{bin_label}_{RUN}_{BOX_SIZE}_{REDSHIFT}.pkl")
        if not RERUN and _bin_cache.exists():
            logger.info(f"  Loading from cache ({_bin_cache.name}) …")
            with open(_bin_cache, "rb") as _fh:
                _bd = pickle.load(_fh)
            all_data[mode_key].append(_bd)
            logger.info(f"  chi2_red = {_bd['chi2_red']:.3f}")
            continue

        lower_VI  = 6.0
        upper_VI  = 2.5 * Rv
        lower_VII = 4.0 * Rv
        upper_VII = 500.0

        # ── Load xi_vm → Hankel → delta_v → w_1v ─────────────────────────────
        corr_stem = (f"correlations_joint_revolver_{bin_label}hMpc_{RUN}"
                     f"_{mode_key}_{REDSHIFT}_env_dep_analytical_morerp_fullt_npatch64")
        df_corr = pd.read_hdf(CORR_DIR / f"{corr_stem}.h5", key="a")

        r_xi  = df_corr["xi_vm_r"].values
        xi_vm = df_corr["xi_vm"].values

        r_fine  = np.logspace(np.log10(r_xi.min()), np.log10(r_xi.max()), 1000)
        r_fine  = np.clip(r_fine, r_xi.min(), r_xi.max())
        xi_fine = interp1d(r_xi, xi_vm, kind="cubic")(r_fine)
        mask_r  = r_fine <= rmax_trunc
        r_trunc, xi_trunc = r_fine[mask_r], xi_fine[mask_r]

        delta_v = hankel_transform(r_trunc, xi_trunc, k_native)

        logk_tgt    = np.log10(k_array_single)
        delta_v_tgt = interp1d(
            np.log10(k_native), delta_v, kind="linear",
            bounds_error=False, fill_value=0.0,
        )(logk_tgt)

        N_log    = 20_000
        logk_uni = np.linspace(logk_tgt.min(), logk_tgt.max(), N_log)
        delta_uni    = interp1d(logk_tgt, delta_v_tgt, kind="linear")(logk_uni)
        delta_smooth = savgol_filter(delta_uni, window_length=SAVGOL_WINDOW, polyorder=3)
        delta_v_smoothed = interp1d(logk_uni, delta_smooth, kind="linear")(logk_tgt)

        pk_void = np.zeros_like(pk_input_mm)
        for idx_z in range(len(redshift_list)):
            pk_void[:, 0, idx_z] = -np.pi**2 * delta_v_smoothed

        predictor.initialise_power_spectra(
            k_input=k_array, pk_input=pk_void, probetype_order=["g+"],
        )
        predictor.calculate_estimators(
            rp_support=rp_array, beta_shape=0, beta_density=0, pi_max=pi_max,
        )
        w_arr, _ = predictor.return_all_estimators_as_arrays(
            rp_support=rp_array, r_support=rp_array,
        )
        w_1v = w_arr[:, 0, 0]

        wVI  = w_1v * scaling
        wVII = w_2v * scaling

        model_rp  = rp_array
        mask_mVI  = (model_rp >= lower_VI)  & (model_rp <= upper_VI)
        mask_mVII = (model_rp >= lower_VII) & (model_rp <= upper_VII)

        # ── Measurement + JK covariance ───────────────────────────────────────
        jk_stem = (f"wvp_xip_jk_voids_joint_revolver_{bin_label}hMpc_{RUN}"
                   f"_{mode_key}_{REDSHIFT}_env_dep_analytical_morerp_fullt_npatch64")
        wvp_JK = np.load(CORR_DIR / f"{jk_stem}.npy")

        rp_meas  = df_corr["wvp_rp"].values
        wvp_meas = df_corr["wvp_xip"].values

        mask_total = (
            ((rp_meas >= lower_VI)  & (rp_meas <= upper_VI)) |
            ((rp_meas >= lower_VII) & (rp_meas <= upper_VII))
        )
        rp_cut   = rp_meas[mask_total]
        corr_vec = wvp_meas[mask_total]
        jk_cut   = wvp_JK[:, mask_total]

        NP      = jk_cut.shape[0]
        diff    = jk_cut - jk_cut.mean(axis=0)
        cov_mat = (NP - 1) / NP * (diff.T @ diff)

        rp_cut, corr_vec, cov_arr = rebin_measurement(
            rp_cut, corr_vec, cov_mat, fit_rp_edges)
        err_cut = np.sqrt(np.diag(cov_arr))

        mask_rVI  = (rp_cut >= lower_VI)  & (rp_cut <= upper_VI)
        mask_rVII = (rp_cut >= lower_VII) & (rp_cut <= upper_VII)

        # ── Posterior samples ─────────────────────────────────────────────────
        chain_mode = mode_key.removeprefix("HYDRO_")
        npz_path = (MODELS_DIR
                    / f"nautilus_chain_revolver_{chain_mode}_voids_{BOX_SIZE}"
                      f"_Rv{bin_label}Mpc_seperate_env_dep_analytical"
                      f"_xivmhankel_morerp_rebinned_unsmoothed_fullt_centrals_hcheck_npatch64_correctedcov.npz")
        samples, weights, logl = read_nautilus_samples(npz_path)
        chi2_red = compute_chi2_red(logl, samples, corr_vec)

        map_idx = np.argmax(logl)
        A1_best = samples[map_idx, 0]
        bv_best = samples[map_idx, 1]

        wVI_bf  = wVI  * A1_best
        wVII_bf = wVII * A1_best * bv_best

        logger.info(f"  MAP A1={A1_best:.3f}  bv={bv_best:.3f}  chi2={chi2_red:.3f}")

        # ── Posterior envelope — fiducial mode only ───────────────────────────
        p16_VI = p84_VI = p16_VII = p84_VII = None
        if mode_key == FIDUCIAL_MODE:
            rng       = np.random.default_rng(42)
            w_norm    = weights / weights.sum()
            idx_draws = rng.choice(len(samples), size=500, p=w_norm)
            A1_d = samples[idx_draws, 0]
            bv_d = samples[idx_draws, 1]

            wVI_ens  = wVI[None, :]  * A1_d[:, None]
            wVII_ens = wVII[None, :] * (A1_d * bv_d)[:, None]

            p16_VI,  p84_VI  = np.percentile(wVI_ens,  [16, 84], axis=0)
            p16_VII, p84_VII = np.percentile(wVII_ens, [16, 84], axis=0)

        # ── Residuals ─────────────────────────────────────────────────────────
        m_at_data = np.full_like(rp_cut, np.nan)
        m_at_data[mask_rVI]  = np.interp(
            rp_cut[mask_rVI],  model_rp[mask_mVI],  wVI_bf[mask_mVI])
        m_at_data[mask_rVII] = np.interp(
            rp_cut[mask_rVII], model_rp[mask_mVII], wVII_bf[mask_mVII])

        residual = 100.0 * (corr_vec - m_at_data) / np.abs(corr_vec)
        frac_err = 100.0 * err_cut / np.abs(corr_vec)

        bd = dict(
            void_bin=void_bin, bin_label=bin_label, Rv=Rv,
            lower_VI=lower_VI, upper_VI=upper_VI,
            lower_VII=lower_VII, upper_VII=upper_VII,
            model_rp=model_rp,
            mask_mVI=mask_mVI, mask_mVII=mask_mVII,
            wVI_bf=wVI_bf, wVII_bf=wVII_bf,
            p16_VI=p16_VI, p84_VI=p84_VI,
            p16_VII=p16_VII, p84_VII=p84_VII,
            rp_cut=rp_cut, corr=corr_vec, err_cut=err_cut,
            mask_rVI=mask_rVI, mask_rVII=mask_rVII,
            residual=residual, frac_err=frac_err,
            chi2_red=chi2_red,
            A1_best=A1_best, bv_best=bv_best,
        )
        all_data[mode_key].append(bd)

        with open(_bin_cache, "wb") as _fh:
            pickle.dump(bd, _fh)
        logger.info(f"  Cached → {_bin_cache}")

# ═══════════════════════════════════════════════════════════════════════════════
# Combined 1 × 3 figure
# ═══════════════════════════════════════════════════════════════════════════════

# ── Global font sizes ──────────────────────────────────────────────────────────
FS_TICK_MAIN  = 8      # tick labels on main (fit) panels
FS_TICK_RES   = 7.5    # tick labels on residual panels
FS_YLABEL_M   = 15      # y-axis label on main panels
FS_YLABEL_R   = 15      # y-axis label on residual panels
FS_XLABEL     = 15    # x-axis label on residual panels
FS_TITLE      = 16    # per-panel title
FS_ANNOT      = 8.5    # chi² annotation text
FS_LEGEND     = 8      # legend
# ──────────────────────────────────────────────────────────────────────────────

GREY  = "#999999"
SHADE = "#cccccc"

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 5),
    sharex="col",
    gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.06, "wspace": 0.30},
)
fig.patch.set_facecolor("white")

for bin_idx, (void_bin, bin_label, Rv) in enumerate(
        zip(void_bins, bin_labels, Rv_medians)):

    ax_m = axes[0, bin_idx]
    ax_r = axes[1, bin_idx]

    bd_fid = all_data[FIDUCIAL_MODE][bin_idx]
    for ax in (ax_m, ax_r):
        ax.axvspan(bd_fid["lower_VI"],  bd_fid["upper_VI"],  color=SHADE, alpha=0.35, zorder=0, lw=0)
        ax.axvspan(bd_fid["lower_VII"], bd_fid["upper_VII"], color=SHADE, alpha=0.35, zorder=0, lw=0)
        ax.set_xscale("log")

    ax_m.axhline(0, color=GREY, ls=":", lw=0.8)
    ax_r.axhline(0, color=GREY, ls="--", lw=0.8)

    for mode_key, color, label_str in PLOT_MODES:
        bd   = all_data[mode_key][bin_idx]
        mrp  = bd["model_rp"]
        mVI  = bd["mask_mVI"]
        mVII = bd["mask_mVII"]

        # ── Posterior band — fiducial only ────────────────────────────────────
        if mode_key == FIDUCIAL_MODE:
            ax_m.fill_between(
                mrp[mVI], mrp[mVI] * bd["p16_VI"][mVI], mrp[mVI] * bd["p84_VI"][mVI],
                color=color, alpha=0.20, zorder=1,
            )
            ax_m.fill_between(
                mrp[mVII], mrp[mVII] * bd["p16_VII"][mVII], mrp[mVII] * bd["p84_VII"][mVII],
                color=color, alpha=0.20, zorder=1,
            )

        # ── Model curves ──────────────────────────────────────────────────────
        leg_label = label_str if bin_idx == 0 else None

        ax_m.plot(mrp[mVI],  mrp[mVI]  * bd["wVI_bf"][mVI],
                  color=color, lw=2.0, zorder=3, solid_capstyle="round")
        ax_m.plot(mrp[mVII], mrp[mVII] * bd["wVII_bf"][mVII],
                  color=color, lw=2.0, zorder=3, solid_capstyle="round",
                  label=leg_label)

        # ── Data ──────────────────────────────────────────────────────────────
        ax_m.errorbar(
            bd["rp_cut"], bd["rp_cut"] * bd["corr"],
            yerr=bd["rp_cut"] * bd["err_cut"],
            fmt="o", ms=3.5, capsize=2.0, elinewidth=0.8, color=color, zorder=4,
        )

        # ── Residuals ─────────────────────────────────────────────────────────
        ax_r.errorbar(
            bd["rp_cut"], bd["residual"], yerr=bd["frac_err"],
            fmt="o", ms=3.5, capsize=2.0, elinewidth=0.8, color=color, zorder=3,
        )

    # ── chi2 — fiducial only ──────────────────────────────────────────────────
    ax_m.text(
        0.03, 0.04,
        rf"$\chi^2_{{\rm red}} = {bd_fid['chi2_red']:.2f}$",
        transform=ax_m.transAxes,
        fontsize=FS_ANNOT, va="bottom", ha="left", color=FIDUCIAL_COLOR,
    )

    # ── Axes (main) ───────────────────────────────────────────────────────────
    ax_m.set_ylim(-7, 6)
    ax_m.set_xlim(3, 700)
    ax_m.tick_params(axis="x", which="both", labelbottom=False)
    ax_m.tick_params(axis="both", labelsize=FS_TICK_MAIN)
    correct_tick_marks(ax_m)

    lo_str = r"$R_v^{\mathrm{min}}$" if bin_idx == 0 else str(void_bin[0])
    ax_m.set_title(
        r"$R_v = $" + f"{lo_str}–{void_bin[1]}" + r" Mpc/$h$"
        + r"    $\langle R_v\rangle = $" + f"{Rv:.2f}" + r" Mpc/$h$",
        fontsize=FS_TITLE, pad=4,
    )

    if bin_idx == 0:
        ax_m.set_ylabel(r"$r_{\mathrm{p}}\,w_{\mathrm{V}+}\ [\mathrm{Mpc}^2 h^{-2}]$", fontsize=FS_YLABEL_M)

    # ── Axes (residuals) ──────────────────────────────────────────────────────
    ax_r.set_ylim(-60, 60)
    ax_r.tick_params(axis="both", labelsize=FS_TICK_RES)
    correct_tick_marks(ax_r)
    ax_r.set_xlabel(r"$r_{\mathrm{p}}\ [\mathrm{Mpc}\,h^{-1}]$", fontsize=FS_XLABEL)

    if bin_idx == 0:
        ax_r.set_ylabel(r"$\Delta/|D|\ [\%]$", fontsize=FS_YLABEL_R)

# Legend on first main panel
axes[0, 0].legend(
    frameon=False, fontsize=FS_LEGEND,
    loc="upper left", handlelength=1.5, labelspacing=0.3,
)

plt.tight_layout()

for ext in ("pdf", "png"):
    out_path = (PLOTS_DIR
                / f"combined_fits_1x3_{BOX_SIZE}_{RUN}_multimodes"
                  f"_env_dep_analytical_xivmhankel_morerp_rebinned.{ext}")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    logger.info(f"Saved → {out_path}")

plt.close(fig)