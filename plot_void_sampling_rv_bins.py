import numpy as np
import matplotlib.pyplot as plt
import os

from getdist import plots, MCSamples

from mnras import *


# =====================================================
# Settings
# =====================================================

os.nice(19)
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

plt.rcParams['figure.figsize'] = (10, 10)
plt.rcParams['font.size'] = 22


# =====================================================
# Functions
# =====================================================

def read_nautilus_samples(npz_filename):

    data = np.load(npz_filename)

    samples = data['samples']
    weights = data['weights']
    logl = data['logl']

    return samples, weights, logl



# =====================================================
# Parameters
# =====================================================

names = ['A1_v', 'b_v']
labels = ['A1_v', 'b_v']


modes = [
    'FIDUCIAL',
    'WEAK_AGN',
    'STRONG_AGN',
    'STRONGER_AGN',
    'STRONGEST_AGN',
    'STRONG_SUPERNOVA',
    'JETS_published',
    'STRONG_JETS_published',
    'FIDUCIAL_2p8'
]


FLAMINGO_colors = [
    '#117733',
    '#ABD0E6',
    '#6AAED6',
    '#3787C0',
    '#105BA4',
    '#FF8C40',
    '#7EFF4B', 
    '#55E18E',
    '#332288'
]

FLAMINGO_labels = [
    r"L1_m9",
    r"fgas$+2\sigma$",
    r"fgas$-2\sigma$",
    r"fgas$-4\sigma$",
    r"fgas$-8\sigma$",
    r"M_*$-\sigma$",
    r"Jets",
    r"Jets fgas$-4\sigma$",
    r"L2p8_m9"
]

# Standard binning for all models except FIDUCIAL_2p8
r_bins_standard = [
    (0, 10),
    (10, 20),
    (20, 30)
]

# FIDUCIAL_2p8 binning
r_bins_2p8 = [
    (0, 10),
    (10, 15),
    (15, 20),
    (20, 25),
    (25, 30),
    (30, 50)
]

Rv_mean = {

    'FIDUCIAL':
    {
        (0,10): 7.654,
        (10,20): 14.081,
        (20,30): 22.844
    },

    'WEAK_AGN':
    {
        (0,10): 7.638,
        (10,20): 14.066,
        (20,30): 22.889
    },

    'STRONG_AGN':
    {
        (0,10): 7.602,
        (10,20): 14.020,
        (20,30): 22.877
    },

    'STRONGER_AGN':
    {
        (0,10): 7.636,
        (10,20): 14.036,
        (20,30): 22.804
    },

    'STRONGEST_AGN':
    {
        (0,10): 7.617,
        (10,20): 14.009,
        (20,30): 22.794
    },

    'STRONG_SUPERNOVA':
    {
        (0,10): 7.739,
        (10,20): 14.179,
        (20,30): 23.099
    },

    'FIDUCIAL_2p8':
    {
        (0,10): 7.653,
        (10,15): 12.359,
        (15,20): 17.160,
        (20,25): 21.995,
        (25,30): 26.814,
        (30,50): 32.069
    },

    'JETS_published':
    {
        (0,10): 7.572,
        (10,20): 13.931,
        (20,30): 22.699
    },

    'STRONG_JETS_published':
    {
        (0,10): 7.578,
        (10,20): 13.936,
        (20,30): 22.781
    }
}

bin_labels = {
    (0, 10):  '0_10',
    (10, 15): '10_15',
    (10, 20): '10_20',
    (15, 20): '15_20',
    (20, 25): '20_25',
    (20, 30): '20_30',
    (25, 30): '25_30',
    (30, 50): '30_50',
}


# =====================================================
# Storage for Av,bv evolution
# =====================================================

parameter_results = {

    mode:
    {
        'Rv': [],

        'A1_v': [],
        'A1_v_low': [],
        'A1_v_high': [],

        'b_v': [],
        'b_v_low': [],
        'b_v_high': []
    }

    for mode in modes
}



# =====================================================
# Main loop over radius bins
# =====================================================

for i, mode in enumerate(modes):

    print("-----------------------------------")
    print(f"Processing {mode}")
    print("-----------------------------------")

    # Select appropriate Rv bins
    if mode == 'FIDUCIAL_2p8':
        r_bins = r_bins_2p8
    else:
        r_bins = r_bins_standard

    # Box size
    box_size = 2800.0 if mode == 'FIDUCIAL_2p8' else 1000

    # ----------------------------------------------
    # Loop over radius bins
    # ----------------------------------------------

    for Rmin, Rmax in r_bins:

        print(f"Processing Rv bin {Rmin}-{Rmax}")

        # Store posterior samples for this bin
        getdist_samples_all = []

        if mode == 'FIDUCIAL_2p8':

            filename = (
                '/disks/shear16/herle/models/models/'
                f'nautilus_chain_revolver_FIDUCIAL_voids_{box_size}'
                f'_Rv{bin_labels[(Rmin,Rmax)]}Mpc_seperate_env_dep_analytical'
                f'_xivmhankel_morerp_rebinned_unsmoothed_fullt_centrals_hcheck_npatch64_correctedcov.npz'
            )
        
        else:

            filename = (
                '/disks/shear16/herle/models/models/'
                f'nautilus_chain_revolver_{mode}_voids_{box_size}'
                f'_Rv{bin_labels[(Rmin,Rmax)]}Mpc_seperate_env_dep_analytical'
                f'_xivmhankel_morerp_rebinned_unsmoothed_fullt_centrals_hcheck_npatch64_new_centrals_correctedcov.npz'
            )

        print(filename)


        samples, weights, logl = read_nautilus_samples(filename)


        gd_samples = MCSamples(
            samples=samples,
            weights=weights,
            names=names,
            labels=labels,
            ignore_rows=0,
            label=FLAMINGO_labels[i]
        )


        getdist_samples_all.append(gd_samples)



        # ------------------------------------------
        # Extract best fit and 68% intervals
        # ------------------------------------------

        best_fit_results = {}


        for name in names:


            density = gd_samples.get1DDensity(name)


            max_index = np.argmax(density.P)

            best = density.x[max_index]


            limits = density.getLimits(0.68)


            best_fit_results[name] = {

                'best_fit': float(best),

                'lower_68': float(limits[0]),

                'upper_68': float(limits[1])

            }


        # ------------------------------------------
        # Store vs Rv
        # ------------------------------------------

        #Rv = Rv_median[mode][(Rmin,Rmax)]
        Rv = Rv_mean[mode][(Rmin,Rmax)]

        parameter_results[mode]['Rv'].append(Rv)


        for p in ['A1_v','b_v']:

            best = best_fit_results[p]['best_fit']
            low = best_fit_results[p]['lower_68']
            high = best_fit_results[p]['upper_68']


            parameter_results[mode][p].append(best)
            parameter_results[mode][p+'_low'].append(best-low)
            parameter_results[mode][p+'_high'].append(high-best)



    # =====================================================
    # Triangle plot AFTER all modes loaded
    # =====================================================

    g = plots.get_subplot_plotter()


    g.settings.fig_width_inch = 12
    g.settings.legend_fontsize = 25
    g.settings.fontsize = 25
    g.settings.axes_labelsize = 30
    g.settings.axes_fontsize = 25


    g.triangle_plot(

        getdist_samples_all,

        ['A1_v','b_v'],

        filled=[True]*len(modes),

        marker_args={'lw':1.5},

        contour_colors=FLAMINGO_colors,

        legend_labels=FLAMINGO_labels,

        legend_kwargs={
            'frameon':False,
            'ncol':2
        }
    )


    outfile = (
        '/disks/shear16/herle/code/plots/'
        f'zobov_all_modes_void_model_Rv{Rmin}_{Rmax}hMpc.png'
    )


    plt.savefig(
        outfile,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


    print(f"Saved {outfile}")





# =====================================================
# A1_v and b_v versus median void radius
# =====================================================


fig, axes = plt.subplots(
    2,
    1,
    figsize=(8,12),
    sharex=True
)



for i, mode in enumerate(modes):


    Rv = np.array(
        parameter_results[mode]['Rv']
    )


    axes[0].errorbar(

        Rv,

        parameter_results[mode]['A1_v'],

        yerr=[
            parameter_results[mode]['A1_v_low'],
            parameter_results[mode]['A1_v_high']
        ],

        marker='o',

        markersize=8,

        linewidth=2,

        capsize=4,

        color=FLAMINGO_colors[i],

        label=FLAMINGO_labels[i]

    )


    axes[1].errorbar(

        Rv,

        parameter_results[mode]['b_v'],

        yerr=[
            parameter_results[mode]['b_v_low'],
            parameter_results[mode]['b_v_high']
        ],

        marker='o',

        markersize=8,

        linewidth=2,

        capsize=4,

        color=FLAMINGO_colors[i]

    )


hamaus2014a_x = np.array([5.059159748485247, 6.867251016986972, 8.12390934941441, 9.246456994753434,
    10.366029488331112, 11.580463551530201, 12.990799915322604, 14.852329486614677, 17.71762949061969,
    28.296811438314233])
hamaus2014a_y = np.array([1.4622723552281562, 1.200046040515654, 1.0503376304481278, 0.8337681604256191,
    0.8149938612645795, 0.712476979742173, 0.5347350112543483, 0.34676181706568454, 0.12955289543687343,
    -0.6734960098219767])

axes[1].plot(hamaus2014a_x, hamaus2014a_y, linestyle='-', color='k', label='Hamaus2014a')

axes[0].set_ylabel(r'$A_{v}$')

axes[1].set_ylabel(r'$b_v$')

axes[1].set_xlabel(
    r'$R_{\rm V}\,[h^{-1}{\rm Mpc}]$'
)


axes[0].axhline(
    0,
    ls='--',
    lw=1
)

axes[1].axhline(
    0,
    ls='--',
    lw=1
)

axes[0].legend(
    fontsize=16,
    frameon=False,
    ncol=2,
    loc='lower right'
)

axes[1].legend(
    fontsize=16,
    frameon=False,
    loc='upper right'
)

correct_tick_marks(axes[0])
correct_tick_marks(axes[1])

# axes[1].legend(
#     fontsize=16,
#     frameon=False,
#     loc='upper right'
# )




plt.tight_layout()


plt.savefig(

    '/disks/shear16/herle/code/plots/'
    'void_parameters_vs_Rv.png',

    dpi=300,

    bbox_inches='tight'

)

plt.savefig(

    '/disks/shear16/herle/code/plots/'
    'void_parameters_vs_Rv.pdf',

    bbox_inches='tight'

)


plt.close()


# =====================================================
# 2×2 panel: values (top) + ratio with FIDUCIAL (bottom)
# Left column: A1_v  |  Right column: b_v
# b_v ratio panel also overplots Hamaus+2014/FIDUCIAL
# =====================================================

from scipy.interpolate import interp1d


# ------------------------------------------------------------------
# Helper: Gaussian error propagation for ratio a/b (asymmetric)
# ------------------------------------------------------------------
def _ratio_errs(a, a_lo, a_hi, b, b_lo, b_hi, clip_at=5.):
    """
    Returns (ratio, err_lo, err_hi).
    Uses |a| in the b-term so sign changes don't flip the error direction.
    Clips extreme values that arise when b crosses zero.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        r   = a / b
        ehi = np.sqrt((a_hi          / b)**2 +
                      (np.abs(a) * b_lo / b**2)**2)
        elo = np.sqrt((a_lo          / b)**2 +
                      (np.abs(a) * b_hi / b**2)**2)
    r   = np.nan_to_num(r,   nan=0., posinf=0., neginf=0.)
    ehi = np.clip(np.nan_to_num(ehi, nan=0., posinf=clip_at), 0., clip_at)
    elo = np.clip(np.nan_to_num(elo, nan=0., posinf=clip_at), 0., clip_at)
    return r, elo, ehi


# ------------------------------------------------------------------
# FIDUCIAL reference interpolators
# (needed because FIDUCIAL_2p8 has different Rv bins)
# ------------------------------------------------------------------
_fid   = parameter_results['FIDUCIAL']
fid_Rv = np.asarray(_fid['Rv'])

_itp_keys = ['A1_v', 'A1_v_low', 'A1_v_high', 'b_v', 'b_v_low', 'b_v_high']
fid_itp   = {
    k: interp1d(fid_Rv, np.asarray(_fid[k]), kind='linear', fill_value='extrapolate')
    for k in _itp_keys
}

# Hamaus interpolator (hamaus2014a_x/y defined earlier in the script)
hamaus_itp = interp1d(hamaus2014a_x, hamaus2014a_y,
                       kind='linear', fill_value='extrapolate')


# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------
fig2, axs = plt.subplots(
    2, 2,
    figsize=(16, 12),
    sharex='col',
    gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.05, 'wspace': 0.35}
)

ax_Av,  ax_bv  = axs[0, 0], axs[0, 1]   # top  row: values
ax_Avr, ax_bvr = axs[1, 0], axs[1, 1]   # bottom row: ratios with FIDUCIAL

n_modes = len(modes)
dx_w    = 0.08   # h^-1 Mpc jitter so stacked points separate visually


# ------------------------------------------------------------------
# Main loop over FLAMINGO modes
# ------------------------------------------------------------------
for i, mode in enumerate(modes):

    Rv    = np.asarray(parameter_results[mode]['Rv'])
    A1    = np.asarray(parameter_results[mode]['A1_v'])
    A1_lo = np.asarray(parameter_results[mode]['A1_v_low'])
    A1_hi = np.asarray(parameter_results[mode]['A1_v_high'])
    bv    = np.asarray(parameter_results[mode]['b_v'])
    bv_lo = np.asarray(parameter_results[mode]['b_v_low'])
    bv_hi = np.asarray(parameter_results[mode]['b_v_high'])

    color = FLAMINGO_colors[i]
    label = FLAMINGO_labels[i]
    x     = Rv + (i - n_modes / 2.) * dx_w
    ekw   = dict(marker='o', markersize=7, linewidth=1.5, capsize=4, color=color)

    # ── top row: raw values ───────────────────────────────────────
    ax_Av.errorbar(x, A1, yerr=[A1_lo, A1_hi], label=label, **ekw)
    ax_bv.errorbar(x, bv, yerr=[bv_lo, bv_hi], label=label, **ekw)

    # ── FIDUCIAL reference at this mode's Rv points ───────────────
    # For FIDUCIAL itself use the arrays directly (avoids trivial interp artefacts)
    if mode == 'FIDUCIAL':
        rA_ref    = np.asarray(_fid['A1_v'])
        rA_lo_ref = np.asarray(_fid['A1_v_low'])
        rA_hi_ref = np.asarray(_fid['A1_v_high'])
        rb_ref    = np.asarray(_fid['b_v'])
        rb_lo_ref = np.asarray(_fid['b_v_low'])
        rb_hi_ref = np.asarray(_fid['b_v_high'])
    else:
        rA_ref    = fid_itp['A1_v'](Rv)
        rA_lo_ref = fid_itp['A1_v_low'](Rv)
        rA_hi_ref = fid_itp['A1_v_high'](Rv)
        rb_ref    = fid_itp['b_v'](Rv)
        rb_lo_ref = fid_itp['b_v_low'](Rv)
        rb_hi_ref = fid_itp['b_v_high'](Rv)

    # ── bottom-left: A1_v / A1_v^FID ─────────────────────────────
    r, rlo, rhi = _ratio_errs(A1, A1_lo, A1_hi, rA_ref, rA_lo_ref, rA_hi_ref)
    ax_Avr.errorbar(x, r, yerr=[rlo, rhi], **ekw)

    # ── bottom-right: b_v / b_v^FID ──────────────────────────────
    r, rlo, rhi = _ratio_errs(bv, bv_lo, bv_hi, rb_ref, rb_lo_ref, rb_hi_ref)
    ax_bvr.errorbar(x, r, yerr=[rlo, rhi], **ekw)


# ------------------------------------------------------------------
# Hamaus overplots
# ------------------------------------------------------------------
# top-right: Hamaus b_v curve (same as existing plot)
ax_bv.plot(hamaus2014a_x, hamaus2014a_y,
           'k-', lw=1.8, zorder=5, label='Hamaus+2014')

# bottom-right: Hamaus(Rv) / FIDUCIAL_bv(Rv) over shared Rv range
_Rv_fine = np.linspace(
    max(fid_Rv.min(), hamaus2014a_x.min()),
    min(fid_Rv.max(), hamaus2014a_x.max()),
    300
)
_ham_fine   = hamaus_itp(_Rv_fine)
_fidbv_fine = fid_itp['b_v'](_Rv_fine)

# Mask the region around the zero-crossing of b_v^FID
# to avoid the division spike. Threshold is a fraction
# of the overall b_v^FID amplitude.
_bv_scale   = np.max(np.abs(_fidbv_fine))
_zero_mask  = np.abs(_fidbv_fine) < 0.15 * _bv_scale

with np.errstate(divide='ignore', invalid='ignore'):
    _hamaus_ratio = _ham_fine / _fidbv_fine

_hamaus_ratio_masked = np.ma.masked_where(_zero_mask, _hamaus_ratio)

ax_bvr.plot(_Rv_fine, _hamaus_ratio_masked,
            'k-', lw=1.8, zorder=5, label='Hamaus+2014 / FID')

# ------------------------------------------------------------------
# Reference lines
# ------------------------------------------------------------------
for ax in (ax_Av, ax_bv):
    ax.axhline(0, ls='--', lw=0.8, color='gray', zorder=0)
for ax in (ax_Avr, ax_bvr):
    ax.axhline(1, ls='--', lw=0.8, color='gray', zorder=0)


# ------------------------------------------------------------------
# Axis labels
# ------------------------------------------------------------------
ax_Av.set_ylabel(r'$A_{v}$',                              fontsize=24)
ax_bv.set_ylabel(r'$b_v$',                                fontsize=24)
ax_Avr.set_ylabel(r'$A_v\,/\,A_v^{\,\rm FID}$',          fontsize=22)
ax_bvr.set_ylabel(r'$b_v\,/\,b_v^{\,\rm FID}$',          fontsize=22)
ax_Avr.set_xlabel(r'$R_{\rm V}\,[h^{-1}{\rm Mpc}]$',     fontsize=22)
ax_bvr.set_xlabel(r'$R_{\rm V}\,[h^{-1}{\rm Mpc}]$',     fontsize=22)


# ------------------------------------------------------------------
# Legends
# ------------------------------------------------------------------
ax_Av.legend(fontsize=13,  frameon=False, ncol=2, loc='lower left')
ax_bv.legend(fontsize=13,  frameon=False,         loc='lower left')
ax_bvr.legend(fontsize=13, frameon=False,         loc='best')


# ------------------------------------------------------------------
# Tick formatting (uses correct_tick_marks from mnras import)
# ------------------------------------------------------------------
for ax in axs.flat:
    correct_tick_marks(ax)

plt.tight_layout()

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
for ext, kw in [('.png', dict(dpi=300)), ('.pdf', {})]:
    plt.savefig(
        '/disks/shear16/herle/code/plots/void_parameters_vs_Rv_2x2ratio' + ext,
        bbox_inches='tight', **kw
    )

plt.close()
print("Saved 2×2 ratio plot → void_parameters_vs_Rv_2x2ratio.png/.pdf")

print("Finished all plots")