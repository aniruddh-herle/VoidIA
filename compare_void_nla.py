
#!/usr/bin/env python
"""
Standalone plotting script — FIDUCIAL, L2800N5040 (2p8) box.

Produces one triangle plot (A1_v, b_v) with all six void-radius bins
overlaid, plus an asymmetric NLA Gaussian on the A1_v 1-D marginal panel
and a 1σ/3σ asymmetric vertical band on the 2-D joint panel.

Tensions are calculated using the weighted 16th, 50th and 84th percentiles
of the marginalised A1_v posterior.

For asymmetric errors (σ-, σ+) on the void constraint and (nla_lo, nla_up)
on NLA, the directed Gaussian tension is:

    void < NLA:
        T = -(NLA - void) / sqrt(σ_void,+² + σ_NLA,-²)

    void > NLA:
        T = +(void - NLA) / sqrt(σ_void,-² + σ_NLA,+²)

Sign convention:
    Positive T → void constraint lies above NLA.
    Negative T → void constraint lies below NLA.

Usage:
    python plot_contours_allbins.py
"""

import os
import numpy as np
from getdist import plots, MCSamples
import matplotlib.pyplot as plt
from mnras import *


# ─── Fixed settings ───────────────────────────────────────────────────────────

MODE     = 'FIDUCIAL'
BOX_SIZE = 2800.0        # L2800N5040; must be float to match filenames

bin_labels = ['0_10', '10_15', '15_20', '20_25', '25_30', '30_50']
void_bins  = [(0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 50)]
Rv_median  = [7.65, 12.36, 17.16, 22.00, 26.81, 32.07]

bin_colors = [
    '#3A86FF',   # bright blue   Rv [0–10]
    '#38B2AC',   # teal          Rv [10–15]
    '#48BB78',   # green         Rv [15–20]
    '#ECC94B',   # amber         Rv [20–25]
    '#ED8936',   # orange        Rv [25–30]
    '#E53E3E',   # red           Rv [30–50]
]

# ─── Bin display labels ───────────────────────────────────────────────────────
# Change \min  →  R_v^{\min}  for the first bin (lo == 0)

bin_display = [
    rf'$R_v\in[{rmin},{hi}]$, $\langle R_v\rangle={Rv:.3f}$ Mpc/$h$'
    for (lo, hi), Rv in zip(void_bins, Rv_median)
    for rmin in [r'R_v^{\min}' if lo == 0 else str(lo)]   # ← changed
]

names  = ['A1_v', 'b_v']
labels = [r'A_{1,v}', r'b_v']


# ─── NLA reference constraint ─────────────────────────────────────────────────

nla_mean  = 5.4280
nla_up    = 0.2254   # +1-sigma
nla_lo    = 0.1264   # -1-sigma
nla_color = '#6B46C1'

nla_label = (
    rf'NLA (${nla_mean:.4f}\,'
    rf'^{{+{nla_up:.4f}}}_{{-{nla_lo:.4f}}}$)'
)


def split_normal(x, mu, sig_lo, sig_hi):
    """Asymmetric split-normal, peak-normalised to 1."""
    return np.where(
        x >= mu,
        np.exp(-0.5 * ((x - mu) / sig_hi) ** 2),
        np.exp(-0.5 * ((x - mu) / sig_lo) ** 2),
    )


# ─── Weighted quantiles ───────────────────────────────────────────────────────

def weighted_quantile(values, weights, quantiles):
    """
    Calculate weighted quantiles of a 1-D sample.

    Parameters
    ----------
    values : array
        Sample values.
    weights : array
        Corresponding sample weights.
    quantiles : array-like
        Requested quantiles, between 0 and 1.

    Returns
    -------
    array
        Weighted quantiles.
    """
    values = np.asarray(values)
    weights = np.asarray(weights)
    quantiles = np.asarray(quantiles)

    mask = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    values = values[mask]
    weights = weights[mask]

    if len(values) == 0:
        raise ValueError("No valid samples for weighted quantile.")

    if np.any((quantiles < 0) | (quantiles > 1)):
        raise ValueError("Quantiles must be between 0 and 1.")

    order = np.argsort(values)
    values = values[order]
    weights = weights[order]

    cumulative = np.cumsum(weights)
    cumulative = (cumulative - 0.5 * weights) / np.sum(weights)

    return np.interp(
        quantiles,
        np.concatenate(([0.0], cumulative, [1.0])),
        np.concatenate(([values[0]], values, [values[-1]])),
    )


# ─── I/O ──────────────────────────────────────────────────────────────────────

def read_samples(path):
    d = np.load(path)
    return d['samples'], d['weights'], d['logl']


def chain_path(bin_label):
    return (
        f'/disks/shear16/herle/models/models/'
        f'nautilus_chain_revolver_{MODE}_voids_{BOX_SIZE}'
        f'_Rv{bin_label}Mpc_seperate_env_dep_analytical_xivmhankel'
        f'_morerp_rebinned_unsmoothed_fullt_centrals_hcheck_correctedcov.npz'
    )


out_dir = '/disks/shear16/herle/code/plots/'
os.makedirs(out_dir, exist_ok=True)


# ─── Load chains ──────────────────────────────────────────────────────────────

mc_list       = []
active_labels = []
active_colors = []
loaded        = []

for idx, bin_label in enumerate(bin_labels):

    fpath = chain_path(bin_label)

    if not os.path.exists(fpath):
        print(f'[WARN] missing: {fpath}')
        continue

    samples, weights, logl = read_samples(fpath)

    mc = MCSamples(
        samples=samples,
        weights=weights,
        names=names,
        labels=labels,
        label=bin_display[idx],
        ignore_rows=0,
    )

    mc_list.append(mc)
    active_labels.append(bin_display[idx])
    active_colors.append(bin_colors[idx])

    loaded.append({
        'mc': mc,
        'samples': samples,
        'weights': weights,
        'logl': logl,
        'bin_label': bin_label,
        'Rv': Rv_median[idx],
    })

    print(f'  Loaded: {bin_label}  ({len(samples)} samples)')


if not mc_list:
    raise RuntimeError('No chains found — check BOX_SIZE and paths.')

print(f'\nBuilding triangle plot with {len(mc_list)} bin(s)...')


# ─── Triangle plot ────────────────────────────────────────────────────────────

g = plots.get_subplot_plotter()

g.settings.fig_width_inch    = 11
g.settings.legend_fontsize   = 18
g.settings.fontsize          = 22
g.settings.axes_labelsize    = 25
g.settings.axes_fontsize     = 22
g.settings.num_plot_contours = 2        # 68 % and 95 %

g.triangle_plot(
    mc_list,
    ['A1_v', 'b_v'],
    filled=True,
    legend_labels=active_labels,
    contour_colors=active_colors,
    legend_kwargs={
        'frameon': False,
        'loc': 'upper right',
        'fontsize': 23,
    },
)
# ─── Strip legend frame everywhere ───────────────────────────────────────────
# getdist can place the legend on individual axes OR as a figure-level legend;
# the loop below covers both.

def _strip_legend(leg):
    if leg is None:
        return
    leg.set_frame_on(False)
    frame = leg.get_frame()
    frame.set_linewidth(0)
    frame.set_facecolor('none')
    frame.set_edgecolor('none')

for ax in g.fig.axes:
    _strip_legend(ax.get_legend())

for leg in g.fig.legends:          # figure-level legends (getdist sometimes uses these)
    _strip_legend(leg)

# getdist 2×2 layout:
# [0,0] 1-D A1_v | [1,0] 2-D joint | [1,1] 1-D b_v

ax_A1 = g.subplots[0, 0]
ax_2d = g.subplots[1, 0]


# ─── NLA reference on 1-D panel ──────────────────────────────────────────────

xl, xr = ax_A1.get_xlim()

xl_new = min(xl, nla_mean - 5.0 * nla_lo)
xr_new = max(xr, nla_mean + 5.0 * nla_up)

x_nla = np.linspace(xl_new, xr_new, 4000)

y_nla = split_normal(
    x_nla,
    nla_mean,
    nla_lo,
    nla_up,
)

ax_A1.plot(
    x_nla,
    y_nla,
    color=nla_color,
    lw=2.2,
    ls='--',
    label=nla_label
)

ax_A1.set_xlim(xl_new, xr_new)

ax_A1.legend(
    frameon=False,
    fontsize=16,
    loc='upper right'
)


# ─── NLA reference on 2-D joint panel ────────────────────────────────────────

ax_2d.axvline(
    nla_mean,
    color=nla_color,
    lw=1.8,
    ls='--',
    zorder=5,
)

# 3-sigma asymmetric band
ax_2d.axvspan(
    nla_mean - 3.0 * nla_lo,
    nla_mean + 3.0 * nla_up,
    color=nla_color,
    alpha=0.10,
    zorder=3,
)

# 1-sigma asymmetric band
ax_2d.axvspan(
    nla_mean - nla_lo,
    nla_mean + nla_up,
    color=nla_color,
    alpha=0.25,
    zorder=4,
)

ax_2d.set_xlim(xl_new, xr_new)


# ─── Save triangle plot ───────────────────────────────────────────────────────

outpath = os.path.join(
    out_dir,
    f'contours_allbins_{MODE}_{BOX_SIZE}_correctedcov_hcheck.pdf',
)



g.fig.savefig(
    outpath,
    bbox_inches='tight',
)

outpath = os.path.join(
    out_dir,
    f'contours_allbins_{MODE}_{BOX_SIZE}_correctedcov_hcheck.png',
)



g.fig.savefig(
    outpath,
    dpi=200,
    bbox_inches='tight',
)

plt.close(g.fig)

print(f'\nSaved: {outpath}')


# ─── Tension with NLA ─────────────────────────────────────────────────────────

SEP = '=' * 100
sep = '-' * 100

print(f'\n{SEP}')
print('  Asymmetric tension with NLA')
print(
    f'  NLA = {nla_mean:.4f} '
    f'+{nla_up:.4f} / -{nla_lo:.4f}'
)
print('  Void constraints: weighted 16th, 50th and 84th percentiles')
print('  T > 0: void above NLA; T < 0: void below NLA')
print(SEP)

hdr = (
    f"  {'Bin':<10} {'<Rv>':>7} {'Median':>9}"
    f" {'Err-':>8} {'Err+':>8}"
    f" {'σ_eff,void':>11} {'σ_eff,NLA':>11}"
    f" {'σ_tot':>9} {'T':>9}"
)

print(hdr)
print(f'  {sep}')

tension_results = []

for entry in loaded:

    samp = entry['samples']
    wts  = entry['weights']
    bl   = entry['bin_label']
    Rv   = entry['Rv']

    # Marginalised A1_v posterior:
    # weighted 16th, 50th and 84th percentiles

    q16, q50, q84 = weighted_quantile(
        samp[:, 0],
        wts,
        [0.16, 0.50, 0.84],
    )

    mu_A1v = float(q50)

    sigma_A1v_lo = float(q50 - q16)
    sigma_A1v_up = float(q84 - q50)

    # Directed tension: use errors facing the other constraint

    delta = mu_A1v - nla_mean

    if delta < 0:

        # Void constraint is below NLA:
        # use upper void error and lower NLA error

        sigma_void_eff = sigma_A1v_up
        sigma_nla_eff  = nla_lo

        T = -abs(delta) / np.sqrt(
            sigma_void_eff**2 + sigma_nla_eff**2
        )

    elif delta > 0:

        # Void constraint is above NLA:
        # use lower void error and upper NLA error

        sigma_void_eff = sigma_A1v_lo
        sigma_nla_eff  = nla_up

        T = abs(delta) / np.sqrt(
            sigma_void_eff**2 + sigma_nla_eff**2
        )

    else:

        sigma_void_eff = sigma_A1v_up
        sigma_nla_eff  = nla_lo
        T = 0.0

    sigma_tot = np.sqrt(
        sigma_void_eff**2 + sigma_nla_eff**2
    )

    tension_results.append({
        'bin': bl,
        'Rv': Rv,
        'mu_A1v': mu_A1v,
        'sigma_A1v_lo': sigma_A1v_lo,
        'sigma_A1v_up': sigma_A1v_up,
        'sigma_void_eff': sigma_void_eff,
        'sigma_nla_eff': sigma_nla_eff,
        'sigma_tot': sigma_tot,
        'T': T,
    })

    print(
        f"  {bl:<10} {Rv:>7.3f} {mu_A1v:>9.4f}"
        f" {sigma_A1v_lo:>8.4f} {sigma_A1v_up:>8.4f}"
        f" {sigma_void_eff:>11.4f} {sigma_nla_eff:>11.4f}"
        f" {sigma_tot:>9.4f} {T:>+8.2f}σ"
    )


print(f'  {sep}')
print('  Positive T → void A1_v above NLA; negative → below.')
print(f'{SEP}\n')


# ─── Save tension results ─────────────────────────────────────────────────────

tension_save = {

    'bin_labels': np.array([
        r['bin'] for r in tension_results
    ]),

    'Rv_median': np.array([
        r['Rv'] for r in tension_results
    ]),

    'mu_A1v': np.array([
        r['mu_A1v'] for r in tension_results
    ]),

    'sigma_A1v_lo': np.array([
        r['sigma_A1v_lo'] for r in tension_results
    ]),

    'sigma_A1v_up': np.array([
        r['sigma_A1v_up'] for r in tension_results
    ]),

    'sigma_void_eff': np.array([
        r['sigma_void_eff'] for r in tension_results
    ]),

    'sigma_nla_eff': np.array([
        r['sigma_nla_eff'] for r in tension_results
    ]),

    'sigma_tot': np.array([
        r['sigma_tot'] for r in tension_results
    ]),

    'T': np.array([
        r['T'] for r in tension_results
    ]),

    'nla_mean': np.array([nla_mean]),
    'nla_up': np.array([nla_up]),
    'nla_lo': np.array([nla_lo]),
}


tension_path = os.path.join(
    '/disks/shear16/herle/code/temp_data/',
    f'tension_NLA_{MODE}_{BOX_SIZE}_correctedcov_hcheck.npz',
)

os.makedirs(os.path.dirname(tension_path), exist_ok=True)

np.savez(
    tension_path,
    **tension_save,
)

print(f'Tension results saved to: {tension_path}')
