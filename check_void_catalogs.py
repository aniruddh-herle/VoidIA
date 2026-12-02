import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from mnras import *

h = 0.681

base_path = '/disks/shear16/herle/voids/'

files = [
    'zobov-Flamingo_output_fulltracerFIDUCIAL_cat_new.txt',
    'zobov-Flamingo_output_fulltracerWEAK_AGN_cat_new.txt',
    'zobov-Flamingo_output_fulltracerSTRONG_AGN_cat_new.txt',
    'zobov-Flamingo_output_fulltracerSTRONGER_AGN_cat_new.txt',
    'zobov-Flamingo_output_fulltracerSTRONGEST_AGN_cat_new.txt',
    'zobov-Flamingo_output_fulltracerSTRONG_SUPERNOVA_cat_new.txt',
    'zobov-Flamingo_output_fulltracerJETS_published_cat_new.txt',
    'zobov-Flamingo_output_fulltracerSTRONG_JETS_published_cat_new.txt',
    'zobov-Flamingo_output_fulltracerFIDUCIAL_2gigabox_cat.txt',
]

# ── Color scheme ──────────────────────────────────────────────
# FIDUCIAL anchors : green (L1) / dark purple (L2p8)
# AGN series       : blue gradient, light → dark  =  weak → strong AGN
# Supernova        : burnt orange
# Jets             : teal gradient, light → dark
FLAMINGO_colors = ['#117733', '#ABD0E6', '#6AAED6', '#3787C0', '#105BA4', '#FF8C40', '#7EFF4B', '#55E18E', '#332288']


FLAMINGO_labels = [r"L1$\_$m9", r"fgas$+2\sigma$", r"fgas$-2\sigma$", r"fgas$-4\sigma$", r"fgas$-8\sigma$",
                   r"M*$-\sigma$", "Jets", r"Jets fgas$-4\sigma$", r"L2p8$\_$m9"]

box_sizes = [1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 2800]  # Mpc

# NN mean inter-tracer distance per simulation (Mpc/h), measured from KD-tree
# Order matches files / labels above
NN_MEAN = 0.9488
R_MIN_FACTOR = 2.5   # void radius cut in units of NN mean

# =============================================================
# Load catalogs + apply per-simulation radius cut
# =============================================================
catalogs_raw = []
for f in files:
    v = np.loadtxt(os.path.join(base_path, f))
    catalogs_raw.append(v)

catalogs_raw_clipped = []
for cat, label, L in zip(catalogs_raw, FLAMINGO_labels, box_sizes):
    box_extent = L * h
    inside = (
        (cat[:, 1] >= 0) & (cat[:, 1] <= box_extent) &
        (cat[:, 2] >= 0) & (cat[:, 2] <= box_extent) &
        (cat[:, 3] >= 0) & (cat[:, 3] <= box_extent)
    )
    cat_clipped = cat[inside]
    catalogs_raw_clipped.append(cat_clipped)
    print(f"  {label}: removed {(~inside).sum()} out-of-box voids"
          f"  ({len(cat_clipped):,} remaining)")

catalogs_raw = catalogs_raw_clipped

catalogs = []

for cat, label, L in zip(catalogs_raw, FLAMINGO_labels, box_sizes):
    r_min    = R_MIN_FACTOR * NN_MEAN
    mask     = cat[:, 4] > r_min
    cat_cut  = cat[mask]
    catalogs.append(cat_cut)

    box_extent = L * h
    outside = (
        (cat[:, 1] < 0) | (cat[:, 1] > box_extent) |
        (cat[:, 2] < 0) | (cat[:, 2] > box_extent) |
        (cat[:, 3] < 0) | (cat[:, 3] > box_extent)
    )

    print(f"\n  {label}  →  R_min = {R_MIN_FACTOR} × {NN_MEAN:.4f} = {r_min:.3f} Mpc/h")
    print(f"    Before : {len(cat):>9,}")
    print(f"    After  : {len(cat_cut):>9,}  ({100*mask.mean():.1f}% retained,"
          f"  {(~mask).sum():,} removed)")
    print(f"    x range: {cat[:, 1].min():.3f}  {cat[:, 1].max():.3f}")
    print(f"    y range: {cat[:, 2].min():.3f}  {cat[:, 2].max():.3f}")
    print(f"    z range: {cat[:, 3].min():.3f}  {cat[:, 3].max():.3f}")
    print(f"    Outside [0, {box_extent:.1f}]: {outside.sum():,} / {len(cat):,}"
          f"  ({100*outside.mean():.2f}%)")


print("=" * 65)
print(f"VOID RADIUS CUT:  R_v > {R_MIN_FACTOR} × NN_mean  (from 2p8 box)")
print("=" * 65)
for cat, label in zip(catalogs_raw, FLAMINGO_labels):
    r_min    = R_MIN_FACTOR * NN_MEAN
    mask     = cat[:, 4] > r_min
    cat_cut  = cat[mask]
    catalogs.append(cat_cut)
    print(f"\n  {label}  →  R_min = {R_MIN_FACTOR} × {NN_MEAN:.4f} = {r_min:.3f} Mpc/h")
    print(f"    Before : {len(cat):>9,}")
    print(f"    After  : {len(cat_cut):>9,}  ({100*mask.mean():.1f}% retained,"
          f"  {(~mask).sum():,} removed)")


# =============================================================
# 1. Number of voids + ratio
# =============================================================
n_voids = [len(c) for c in catalogs]
volume_ratio = (2800 / 1000) ** 3
observed_ratio = n_voids[1] / n_voids[0]

print("=" * 55)
print("VOID COUNTS")
print("=" * 55)
for label, n in zip(FLAMINGO_labels, n_voids):
    print(f"  {label}: {n} voids")
print(f"\n  Observed ratio  (L2p8 / L1):  {observed_ratio:.2f}")
print(f"  Expected ratio  (V2p8 / V1):  {volume_ratio:.2f}")
print(f"  Deficit factor:               {volume_ratio / observed_ratio:.2f}x fewer than expected")

# =============================================================
# 2. Min / max void radii
# =============================================================
print("\n" + "=" * 55)
print("VOID RADII")
print("=" * 55)
for label, cat in zip(FLAMINGO_labels, catalogs):
    rv = cat[:, 4]
    print(f"  {label}: min={rv.min():.2f}  max={rv.max():.2f}  "
          f"median={np.median(rv):.2f}  mean={rv.mean():.2f}  Mpc/h")

# =============================================================
# Figure 1: Radius distribution (original, density=True)
# =============================================================
fig, ax = plt.subplots(figsize=(6, 6))
for cat, color, label in zip(catalogs, FLAMINGO_colors, FLAMINGO_labels):
    ax.hist(
        cat[:, 4],
        bins=50, range=(0, 50),
        density=True,
        histtype='step', linewidth=2,
        color=color, label=label
    )

correct_tick_marks(ax)
ax.set_xlabel(r'Void radius, $R_v\;[{\rm Mpc}/h]$')
ax.set_ylabel('Probability Density')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(
    '/disks/shear16/herle/code/plots/voids_radius_pdf_1gpc_2p8gpc.pdf', bbox_inches='tight'
)
plt.close()

# # =============================================================
# # Figure 2: Void positions (x, y, z) — 3 subpanels
# # =============================================================
# coord_labels  = ['x', 'y', 'z']
# latex_coords  = [r'$x$', r'$y$', r'$z$']
# coord_cols   = [1, 2, 3]

# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# for ax, col, coord, latex in zip(axes, coord_cols, coord_labels, latex_coords):
#     for cat, color, label, L in zip(catalogs, FLAMINGO_colors, FLAMINGO_labels, box_sizes):
#         ax.hist(
#             cat[:, col],
#             bins=50, range=(0, L),
#             density=True,
#             histtype='step', linewidth=2,
#             color=color, label=label
#         )
#     ax.set_xlabel(fr'{latex} [Mpc/$h$]')
#     ax.set_ylabel('Probability Density')
#     ax.legend(frameon=False, fontsize=9)

# plt.suptitle('Void centre positions', y=1.01)
# plt.tight_layout()
# plt.savefig(
#     '/disks/shear16/herle/code/plots/voids_positions_1gpc_2p8gpc.png',
#     dpi=300, bbox_inches='tight'
# )
# plt.close()

# # =============================================================
# # Figure 2b: Void positions scatter — x vs y plane
# # =============================================================
# fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# for ax, cat, color, label, L in zip(axes, catalogs, FLAMINGO_colors, FLAMINGO_labels, box_sizes):
#     # subsample for plotting speed if needed
#     Nplot = min(10000, len(cat))
#     idx = np.random.choice(len(cat), size=Nplot, replace=False)

#     ax.scatter(
#         cat[idx, 1],  # x
#         cat[idx, 2],  # y
#         s=1,
#         alpha=0.3,
#         color=color,
#         rasterized=True
#     )
#     ax.set_xlim(0, L*h)
#     ax.set_ylim(0, L*h)
#     ax.set_xlabel(r'$x$ [Mpc/$h$]')
#     ax.set_ylabel(r'$y$ [Mpc/$h$]')
#     ax.set_title(label)
#     ax.set_aspect('equal')

# plt.suptitle('Void centre positions — $x$–$y$ plane', y=1.01)
# plt.tight_layout()
# plt.savefig(
#     '/disks/shear16/herle/code/plots/voids_positions_scatter_xy_1gpc_2p8gpc.png',
#     dpi=300, bbox_inches='tight'
# )
# plt.close()

# =============================================================
# 3. Void counts and mean radius per radius bin
# =============================================================

bins_1gpc   = [(0, 10), (10, 20), (20, 30)]
bins_2p8gpc = [(0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 50)]

print("\n" + "=" * 65)
print("VOID COUNTS, MEAN AND MEDIAN RADIUS PER BIN")
print("=" * 65)

for cat, label, L in zip(catalogs, FLAMINGO_labels, box_sizes):
    rv   = cat[:, 4]
    bins = bins_2p8gpc if L == 2800 else bins_1gpc

    print(f"\n  {label}  (box = {L} Mpc)")
    print(f"  {'Bin [Mpc/h]':<18}  {'N voids':>10}  {'Mean Rv [Mpc/h]':>16}  {'Median Rv [Mpc/h]':>18}")
    print(f"  {'-' * 66}")

    for lo, hi in bins:
        mask    = (rv > lo) & (rv <= hi)
        n       = mask.sum()
        mean_rv = rv[mask].mean() if n > 0 else float('nan')
        median_rv = np.median(rv[mask]) if n > 0 else float('nan')
        print(f"  {f'{lo}–{hi}':<18}  {n:>10,}  {mean_rv:>16.3f}  {median_rv:>18.3f}")


# =============================================================
# Figure 3: Void size function  n(Rv)  [counts per bin]
# =============================================================
rv_bins = np.linspace(0, 50, 51)
rv_centres = 0.5 * (rv_bins[:-1] + rv_bins[1:])

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# --- left: raw counts ---
ax = axes[0]
for cat, color, label in zip(catalogs, FLAMINGO_colors, FLAMINGO_labels):
    counts, _ = np.histogram(cat[:, 4], bins=rv_bins)
    ax.step(rv_centres, counts, where='mid', linewidth=2, color=color, label=label)
ax.set_xlabel(r'$R_v$ [Mpc/$h$]')
ax.set_ylabel(r'$N_{\rm voids}$')
ax.set_yscale('log')
correct_tick_marks(ax)
ax.legend(frameon=False, loc='upper right')
#ax.set_title('Raw counts')

# --- right: volume-normalised (void number density per bin) ---
ax = axes[1]
for cat, color, label, L in zip(catalogs, FLAMINGO_colors, FLAMINGO_labels, box_sizes):
    counts, _ = np.histogram(cat[:, 4], bins=rv_bins)
    dRv = np.diff(rv_bins)
    V = L ** 3
    dn_dRv = counts / (V * dRv)   # [h/Mpc]^3 / [Mpc/h] = [h/Mpc]^4
    ax.step(rv_centres, dn_dRv, where='mid', linewidth=2, color=color, label=label)
ax.set_xlabel(r'$R_v$ [Mpc/$h$]')
ax.set_ylabel(r'${\rm d}n/{\rm d}R_v$ [$h^4\,{\rm Mpc}^{-4}$]')
ax.set_yscale('log')
correct_tick_marks(ax)

#ax.set_title('Volume-normalised (void size function)')

plt.tight_layout()
plt.savefig(
    '/disks/shear16/herle/code/plots/voids_size_function_1gpc_2p8gpc.pdf', bbox_inches='tight'
)
plt.close()

print("\nAll plots saved.")

# =============================================================
# Figure 3: Void size function – normalised + ratio to fiducial
# =============================================================
rv_bins    = np.linspace(0, 50, 51)
rv_centres = 0.5 * (rv_bins[:-1] + rv_bins[1:])
dRv        = np.diff(rv_bins)

# --- pre-compute dn/dRv for every catalog ---
dn_dRv_all = []
for cat, L in zip(catalogs, box_sizes):
    counts, _ = np.histogram(cat[:, 4], bins=rv_bins)
    dn_dRv_all.append(counts / (L**3 * dRv))

# identify fiducial (2p8) once
fiducial_idx = next(i for i, lbl in enumerate(FLAMINGO_labels) if '2p8' in lbl.lower())
dn_fid       = dn_dRv_all[fiducial_idx]
fid_color    = FLAMINGO_colors[fiducial_idx]

# --- figure with shared x-axis ---
fig, axes = plt.subplots(
    2, 1, figsize=(7, 7),
    gridspec_kw={'height_ratios': [3, 1]},
    sharex=True
)
fig.subplots_adjust(hspace=0.05)

# ── top: normalised void size function ──────────────────────
ax = axes[0]
for dn_dRv, color, label in zip(dn_dRv_all, FLAMINGO_colors, FLAMINGO_labels):
    ax.step(rv_centres, dn_dRv, where='mid', linewidth=2, color=color, label=label)
ax.set_ylabel(r'${\rm d}n/{\rm d}R_v\;[h^4\,{\rm Mpc}^{-4}]$')
ax.set_yscale('log')
correct_tick_marks(ax)
ax.legend(frameon=False, loc='upper right')

# ── bottom: ratio to fiducial ───────────────────────────────
ax = axes[1]
ax.axhline(1.0, color=fid_color, linestyle='--', linewidth=1)
for i, (dn_dRv, color, label) in enumerate(
        zip(dn_dRv_all, FLAMINGO_colors, FLAMINGO_labels)):
    if i == fiducial_idx:
        continue
    mask  = dn_fid > 0
    ratio = np.full_like(dn_dRv, np.nan, dtype=float)
    ratio[mask] = dn_dRv[mask] / dn_fid[mask]
    ax.plot(rv_centres, ratio, linewidth=2, color=color)

ax.set_xlabel(r'$R_v\;[{\rm Mpc}/h]$')
ax.set_ylabel(r'ratio to 2p8')
ax.set_ylim(0, 2.5)
correct_tick_marks(ax)

plt.savefig(
    '/disks/shear16/herle/code/plots/voids_size_function_normalised_ratio.png',
    bbox_inches='tight'
)

plt.savefig(
    '/disks/shear16/herle/code/plots/voids_size_function_normalised_ratio.pdf',
    bbox_inches='tight'
)
plt.close()
print("Plot saved.")


# =============================================================
# Figure 3: Void size function – normalised + ratio to l1m9
# =============================================================
rv_bins    = np.linspace(0, 50, 51)
rv_centres = 0.5 * (rv_bins[:-1] + rv_bins[1:])
dRv        = np.diff(rv_bins)
n_boot     = 500
min_counts = 50   # mask ratio where either catalog has fewer than this

# --- pre-compute dn/dRv and raw counts for every catalog ---
dn_dRv_all  = []
counts_all  = []
for cat, L in zip(catalogs, box_sizes):
    counts, _ = np.histogram(cat[:, 4], bins=rv_bins)
    counts_all.append(counts)
    dn_dRv_all.append(counts / (L**3 * dRv))

# identify l1m9 reference once
ref_idx    = next(i for i, lbl in enumerate(FLAMINGO_labels) if 'l1' in lbl.lower())
dn_ref     = dn_dRv_all[ref_idx]
counts_ref = counts_all[ref_idx]
ref_color  = FLAMINGO_colors[ref_idx]
ref_cat    = catalogs[ref_idx]
ref_L      = box_sizes[ref_idx]

# --- bootstrap ratio bands ---
boot_ratio_bands = {}

for i, (cat, L) in enumerate(zip(catalogs, box_sizes)):
    if i == ref_idx:
        continue
    n_cat = len(cat)
    n_ref = len(ref_cat)
    boot_ratios = np.full((n_boot, len(rv_centres)), np.nan)

    for b in range(n_boot):
        idx_num       = np.random.randint(0, n_cat, n_cat)
        counts_num, _ = np.histogram(cat[idx_num, 4], bins=rv_bins)
        dn_num        = counts_num / (L**3 * dRv)

        idx_ref        = np.random.randint(0, n_ref, n_ref)
        counts_ref_b, _= np.histogram(ref_cat[idx_ref, 4], bins=rv_bins)
        dn_ref_b       = counts_ref_b / (ref_L**3 * dRv)

        mask = dn_ref_b > 0
        boot_ratios[b, mask] = dn_num[mask] / dn_ref_b[mask]

    boot_ratio_bands[i] = (
        np.nanpercentile(boot_ratios, 16, axis=0),
        np.nanpercentile(boot_ratios, 84, axis=0),
    )

# --- figure with shared x-axis ---
from matplotlib.lines import Line2D

fig, axes = plt.subplots(
    2, 1, figsize=(7, 7),
    gridspec_kw={'height_ratios': [3, 1]},
    sharex=True
)

fig.subplots_adjust(hspace=0.05, top=0.82)

# ── top: normalised void size function ──────────────────────
ax = axes[0]

for dn_dRv, color, label in zip(
        dn_dRv_all, FLAMINGO_colors, FLAMINGO_labels):
    ax.step(
        rv_centres, dn_dRv,
        where='mid', linewidth=2,
        color=color, label=label
    )

ax.set_ylabel(r'${\rm d}n/{\rm d}R_v\;[h^4\,{\rm Mpc}^{-4}]$', fontsize=16)
ax.set_yscale('log')
correct_tick_marks(ax)

# ── custom legend outside the plotting area ─────────────────
# ── custom legend inside top panel ──────────────────────────
handles = [
    Line2D([0], [0], color=color, linewidth=2)
    for color in FLAMINGO_colors
]

labels = FLAMINGO_labels

# Interleave handles to obtain the desired column ordering
n_left = 3
n_right = len(handles) - n_left

legend_handles = []
legend_labels = []

for i in range(max(n_left, n_right)):
    if i < n_left:
        legend_handles.append(handles[i])
        legend_labels.append(labels[i])
    if i < n_right:
        legend_handles.append(handles[n_left + i])
        legend_labels.append(labels[n_left + i])

axes[0].legend(
    legend_handles,
    legend_labels,
    frameon=False,
    loc='upper right',
    bbox_to_anchor=(0.99, 0.99),
    ncol=2,
    columnspacing=1.5,
    handlelength=2.0,
    handletextpad=0.5,
    fontsize=11
)

# ── bottom: ratio to l1m9 with bootstrap bands ──────────────
ax = axes[1]

ax.axhline(1.0, color=ref_color, linestyle='--', linewidth=1)

for i, (dn_dRv, color, label) in enumerate(
        zip(dn_dRv_all, FLAMINGO_colors, FLAMINGO_labels)):

    if i == ref_idx:
        continue

    # only show bins where both catalogs are well-sampled
    good = (
        (counts_all[i] >= min_counts) &
        (counts_ref >= min_counts)
    )

    mask = good & (dn_ref > 0)

    ratio = np.full_like(dn_dRv, np.nan, dtype=float)
    ratio[mask] = dn_dRv[mask] / dn_ref[mask]

    lo, hi = boot_ratio_bands[i]
    lo = np.where(good, lo, np.nan)
    hi = np.where(good, hi, np.nan)

    ax.fill_between(
        rv_centres, lo, hi,
        alpha=0.25, color=color
    )

    ax.plot(
        rv_centres, ratio,
        linewidth=2, color=color
    )

ax.set_xlabel(r'Void radius, $R_v\;[{\rm Mpc}/h]$', fontsize=16)
ax.set_ylabel(r'ratio to L1$\_$m9', fontsize=16)
ax.set_ylim(0.5, 2.5)
correct_tick_marks(ax)

# ── save ────────────────────────────────────────────────────
plt.savefig(
    '/disks/shear16/herle/code/plots/voids_size_function_normalised_ratio_l1m9.png',
    bbox_inches='tight'
)

plt.savefig(
    '/disks/shear16/herle/code/plots/voids_size_function_normalised_ratio_l1m9.pdf',
    bbox_inches='tight'
)

plt.close()
print("Plot saved.")


# voids = np.loadtxt('/disks/shear16/herle/voids/zobov-Flamingo_outputFIDUCIAL_2gigabox_cat.txt')
# print(voids[:10, 4])   # Rv of first 10 catalog entries
# print(voids[-10:, 4])  # Rv of last 10 catalog entries

