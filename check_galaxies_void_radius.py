"""
galaxy_void_property_pdfs.py
─────────────────────────────────────────────────────────────────────────────
For each void-radius bin:
  • Classify galaxies as inside / outside any void in that bin.
    A galaxy is "inside" if dist(galaxy, void_centre) < Rv  (periodic BCs).
  • Plot PDFs of axis ratio q  and  ellipticity e  for three sub-samples:
      – full sample
      – inside-void galaxies
      – outside-void galaxies

Output: one PNG  (n_rows = len(r_bins),  2 columns: q | e)
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # comment out if running interactively
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

# ═══════════════════════════════════════════════════════════════════════════
# USER PARAMETERS – edit these
# ═══════════════════════════════════════════════════════════════════════════
path        = '/disks/shear16/herle/shape_catalogues/catalogs/mass_cut_12/'
run         = 'L2800N5040'          # 'L1000N1800' for smaller box
redshift    = '0.0'
h_hubble    = 0.681
mode        = 'FIDUCIAL'
void_file   = ('/disks/shear16/herle/voids/'
               'zobov-Flamingo_output_fulltracerFIDUCIAL_2gigabox_cat.txt')
output_png  = '/disks/shear16/herle/plots/galaxy_void_property_pdfs.png'

# Void radius bins  [Rmin, Rmax)  in Mpc/h
r_bins = [
    ( 0, 10),
    (10, 15),
    (15, 20),
    (20, 25),
    (25, 30),
    (30, 50),
]

# KDE bandwidth method: 'scott' (auto) or a float for a fixed bandwidth
kde_bw = 'scott'

# ═══════════════════════════════════════════════════════════════════════════
# DERIVED QUANTITIES
# ═══════════════════════════════════════════════════════════════════════════
if   'L2800' in run:  box_size_mpc = 2800.0
elif 'L1000' in run:  box_size_mpc = 1000.0
else: raise ValueError("Unknown run; set box_size_mpc manually.")

# Box side in Mpc/h – this is the coordinate range for both galaxies and voids
L = box_size_mpc * h_hubble   # ≈ 1904.8 Mpc/h for L2800

# ═══════════════════════════════════════════════════════════════════════════
# 1.  GALAXY CATALOG
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("Loading galaxy catalog …")
data_file = f'{path}{run}_HYDRO_{mode}_{redshift}_19aug.h5'
gals = pd.read_hdf(data_file)

# --- shape quantities ---
gals['q'] = gals['b_stellar_it_2d'] / gals['a_stellar_it_2d']
gals = gals[gals['N_stellar']  > 300].copy()
gals = gals[gals['is_central'] == 1.0].copy()

gals['e']  = (1.0 - gals['q']) / (1.0 + gals['q'])
theta       = np.arctan2(gals['e1y_stellar_it_2d'], gals['e1x_stellar_it_2d'])
gals['e1']  = -gals['e'] * np.cos(2.0 * theta)
gals['e2']  = -gals['e'] * np.sin(2.0 * theta)

# --- coordinates: comoving kpc (internal) → Mpc/h ---
a_scale = 1.0 / (1.0 + float(redshift))
for coord in ['x', 'y', 'z']:
    gals[f'halo_centre_{coord}'] = (
        gals[f'halo_centre_{coord}'] * h_hubble / a_scale / 1e3
    )

gals  = gals.reset_index(drop=True)
N_gal = len(gals)
print(f"  {N_gal:,} galaxies after quality cuts  (N_stellar>300, centrals).")
for coord in ['x', 'y', 'z']:
    col = f'halo_centre_{coord}'
    print(f"  {coord}: [{gals[col].min():.1f}, {gals[col].max():.1f}] Mpc/h")

# ═══════════════════════════════════════════════════════════════════════════
# 2.  KD-TREE  (periodic boundary conditions)
# ═══════════════════════════════════════════════════════════════════════════
print("\nBuilding KD-tree on galaxy positions …")
gal_pos = gals[['halo_centre_x',
                'halo_centre_y',
                'halo_centre_z']].values.astype(np.float64)
# boxsize enforces periodic BCs; positions must lie in [0, L)
tree = cKDTree(gal_pos, boxsize=L)
print("  Done.")

# ═══════════════════════════════════════════════════════════════════════════
# 3.  VOID CATALOG
# ═══════════════════════════════════════════════════════════════════════════
print("\nLoading void catalog …")
voids_raw = np.loadtxt(void_file)

in_box = (
    (voids_raw[:, 1] >= 0) & (voids_raw[:, 1] <= L) &
    (voids_raw[:, 2] >= 0) & (voids_raw[:, 2] <= L) &
    (voids_raw[:, 3] >= 0) & (voids_raw[:, 3] <= L)
)
print(f"  Removed {(~in_box).sum():,} out-of-box voids "
      f"({len(voids_raw):,} → {in_box.sum():,} kept).")
voids_raw = voids_raw[in_box]

voids = pd.DataFrame(voids_raw[:, :5], columns=['ID', 'x', 'y', 'z', 'Rv'])
print(f"  x : [{voids['x'].min():.1f}, {voids['x'].max():.1f}] Mpc/h")
print(f"  Rv: [{voids['Rv'].min():.2f}, {voids['Rv'].max():.2f}] Mpc/h")

# ═══════════════════════════════════════════════════════════════════════════
# 4.  FIGURE LAYOUT
# ═══════════════════════════════════════════════════════════════════════════
n_rows  = len(r_bins)
fig_h   = max(3.8 * n_rows, 8)
fig, axes = plt.subplots(n_rows, 2,
                         figsize=(13, fig_h),
                         sharex='col',
                         constrained_layout=False)
fig.subplots_adjust(hspace=0.45, wspace=0.30,
                    left=0.07, right=0.97, top=0.95, bottom=0.04)

fig.suptitle(
    f'Galaxy properties – inside vs. outside voids\n'
    f'{run}  HYDRO {mode}   z = {redshift}',
    fontsize=13, fontweight='semibold', y=0.985
)

# Styling for the three sub-samples
STYLE = {               # key: (color, lw, ls, zorder, alpha)
    'full':    ('#2c2c2c', 1.5, '-',  2, 0.85),
    'inside':  ('#1a6faf', 2.0, '--', 3, 0.95),
    'outside': ('#c0392b', 2.0, ':',  3, 0.95),
}
LABEL = {
    'full':    'Full sample',
    'inside':  'Inside voids',
    'outside': 'Outside voids',
}

# ═══════════════════════════════════════════════════════════════════════════
# 5.  PER-BIN LOOP
# ═══════════════════════════════════════════════════════════════════════════
for row_idx, (Rmin, Rmax) in enumerate(r_bins):
    print(f"\n{'─'*55}")
    print(f"Void radius bin  [{Rmin}, {Rmax})  Mpc/h")

    # ── select voids in this Rv bin ────────────────────────────────────────
    void_bin = voids[(voids['Rv'] >= Rmin) & (voids['Rv'] < Rmax)]
    n_voids  = len(void_bin)
    print(f"  Voids in bin : {n_voids:,}")

    # ── classify galaxies ──────────────────────────────────────────────────
    inside_mask = np.zeros(N_gal, dtype=bool)

    if n_voids > 0:
        centers = void_bin[['x', 'y', 'z']].values.astype(np.float64)
        radii   = void_bin['Rv'].values.astype(np.float64)

        # Vectorised query: array of radii supported by scipy >= 1.7
        # workers=-1 uses all available CPU cores
        try:
            hits = tree.query_ball_point(centers, radii, workers=-1)
        except TypeError:                       # older scipy fallback
            hits = tree.query_ball_point(centers, radii)

        idx_lists = [np.asarray(h, dtype=np.intp)
                     for h in hits if len(h) > 0]
        if idx_lists:
            inside_mask[np.unique(np.concatenate(idx_lists))] = True

    n_in  = int(inside_mask.sum())
    n_out = N_gal - n_in
    pct   = 100.0 * n_in / N_gal
    print(f"  Inside voids : {n_in:,}  ({pct:.1f} %)")
    print(f"  Outside voids: {n_out:,}  ({100-pct:.1f} %)")

    subsets = {
        'full':    gals,
        'inside':  gals[inside_mask],
        'outside': gals[~inside_mask],
    }

    # ── plotting helper ───────────────────────────────────────────────────
    def plot_pdf(ax, col, xlabel, col_title):
        """Draw KDE PDFs for all three sub-samples onto ax."""
        x_lo, x_hi = 0.0, 1.0      # q and e both live in (0, 1)
        xs = np.linspace(x_lo, x_hi, 600)

        plotted = False
        for key, subset in subsets.items():
            vals = subset[col].replace([np.inf, -np.inf], np.nan).dropna().values
            if len(vals) < 20:
                continue
            color, lw, ls, zo, alpha = STYLE[key]
            kde = gaussian_kde(vals, bw_method=kde_bw)
            ax.plot(xs, kde(xs),
                    color=color, lw=lw, ls=ls, zorder=zo, alpha=alpha,
                    label=f'{LABEL[key]}  (N={len(vals):,})')
            plotted = True

        if not plotted:
            ax.text(0.5, 0.5, 'insufficient data',
                    ha='center', va='center',
                    transform=ax.transAxes, color='grey', fontsize=9)

        bin_str = (f'$R_v \\in [{Rmin},\\,{Rmax})$\n'
                   f'Mpc/$h$')
        ax.set_ylabel('PDF', fontsize=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_title(f'{col_title}\n{bin_str}', fontsize=9.5, pad=5)
        ax.set_xlim(x_lo, x_hi)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, framealpha=0.75, loc='best')

        # light zero-line for reference
        ax.axhline(0, color='k', lw=0.4, alpha=0.3)

    plot_pdf(axes[row_idx, 0],
             col='q',
             xlabel=r'axis ratio  $q = b/a$',
             col_title='Axis ratio $q$')

    plot_pdf(axes[row_idx, 1],
             col='e',
             xlabel=r'ellipticity  $e = (1-q)/(1+q)$',
             col_title='Ellipticity $e$')

# ═══════════════════════════════════════════════════════════════════════════
# 6.  COLUMN HEADERS  (top row only, since x-axis is shared)
# ═══════════════════════════════════════════════════════════════════════════
# x-tick labels are only shown on the bottom row (sharex='col'),
# so the xlabel set inside plot_pdf on every row is overridden.
# Restore a clean xlabel on the bottom row:
axes[-1, 0].set_xlabel(r'axis ratio  $q = b/a$',         fontsize=11)
axes[-1, 1].set_xlabel(r'ellipticity  $e = (1-q)/(1+q)$', fontsize=11)

# ═══════════════════════════════════════════════════════════════════════════
# 7.  SAVE
# ═══════════════════════════════════════════════════════════════════════════
plt.savefig(output_png, dpi=150, bbox_inches='tight')
print(f"\n{'='*65}")
print(f"Figure saved  →  {output_png}")