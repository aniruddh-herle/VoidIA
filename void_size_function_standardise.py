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



# =============================================================
# Match void size functions across all feedback modes
# =============================================================

def match_void_size_functions(catalogs, rv_bins, box_sizes, dRv, seed=42):
    rng = np.random.default_rng(seed)
    n_bins = len(rv_bins) - 1

    # Step 1: bin membership per catalog (unchanged)
    bin_membership = []
    for cat in catalogs:
        bin_ids = np.digitize(cat[:, 4], rv_bins) - 1
        bin_membership.append([np.where(bin_ids == b)[0] for b in range(n_bins)])

    # Step 2: compute normalised density per bin per catalog
    dn_per_bin = np.array([
        [len(bin_membership[c][b]) / (box_sizes[c]**3 * dRv[b])
         for b in range(n_bins)]
        for c in range(len(catalogs))
    ])  # shape: (n_cats, n_bins)

    # Target is the minimum normalised density in each bin
    target_dn = dn_per_bin.min(axis=0)

    # Step 3: convert target density back to counts for each catalog's volume
    target_counts_per_cat = np.outer(
        [L**3 for L in box_sizes],   # shape (n_cats,)
        target_dn * dRv              # shape (n_bins,)
    ).astype(int)                    # shape (n_cats, n_bins)

    # Step 4: subsample
    catalogs_matched = []
    for c, (cat, per_bin) in enumerate(zip(catalogs, bin_membership)):
        pieces = []
        for b in range(n_bins):
            idx    = per_bin[b]
            target = target_counts_per_cat[c, b]
            if len(idx) > target:
                idx = rng.choice(idx, size=target, replace=False)
            pieces.append(cat[idx])
        catalogs_matched.append(np.concatenate(pieces))

    return catalogs_matched, target_counts_per_cat


catalogs_matched, target_counts_per_cat = match_void_size_functions(
    catalogs, rv_bins, box_sizes, dRv
)

# --- diagnostic printout ---
print("\n" + "=" * 65)
print("MATCHED VOID SIZE FUNCTIONS  (target = minimum envelope)")
print("=" * 65)
for cat_orig, cat_new, label in zip(catalogs, catalogs_matched, FLAMINGO_labels):
    frac = 100 * len(cat_new) / len(cat_orig) if len(cat_orig) else 0
    print(f"  {label:30s}  {len(cat_orig):>8,} → {len(cat_new):>8,}  ({frac:.1f}% kept)")

# =============================================================
# Recompute size functions + bootstrap ratios for matched catalogs
# =============================================================

dn_dRv_matched  = []
counts_matched  = []
for cat, L in zip(catalogs_matched, box_sizes):
    counts, _ = np.histogram(cat[:, 4], bins=rv_bins)
    counts_matched.append(counts)
    dn_dRv_matched.append(counts / (L**3 * dRv))

ref_cat_m    = catalogs_matched[ref_idx]
dn_ref_m     = dn_dRv_matched[ref_idx]
counts_ref_m = counts_matched[ref_idx]

boot_ratio_bands_m = {}
for i, (cat, L) in enumerate(zip(catalogs_matched, box_sizes)):
    if i == ref_idx:
        continue
    n_cat = len(cat)
    n_ref = len(ref_cat_m)
    boot_ratios = np.full((n_boot, len(rv_centres)), np.nan)

    for b in range(n_boot):
        idx_num        = np.random.randint(0, n_cat, n_cat)
        counts_num, _  = np.histogram(cat[idx_num, 4], bins=rv_bins)
        dn_num         = counts_num / (L**3 * dRv)

        idx_ref         = np.random.randint(0, n_ref, n_ref)
        counts_ref_b, _ = np.histogram(ref_cat_m[idx_ref, 4], bins=rv_bins)
        dn_ref_b        = counts_ref_b / (ref_L**3 * dRv)

        mask = dn_ref_b > 0
        boot_ratios[b, mask] = dn_num[mask] / dn_ref_b[mask]

    boot_ratio_bands_m[i] = (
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
        dn_dRv_matched, FLAMINGO_colors, FLAMINGO_labels):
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
        zip(dn_dRv_matched, FLAMINGO_colors, FLAMINGO_labels)):

    if i == ref_idx:
        continue

    # only show bins where both catalogs are well-sampled
    good = (
        (counts_matched[i] >= min_counts) &
        (counts_ref_m >= min_counts)
    )

    mask = good & (dn_ref_m > 0)

    ratio = np.full_like(dn_dRv, np.nan, dtype=float)
    ratio[mask] = dn_dRv[mask] / dn_ref_m[mask]

    lo, hi = boot_ratio_bands_m[i]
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
ax.set_ylim(0.9, 1.1)
correct_tick_marks(ax)

# ── save ────────────────────────────────────────────────────
plt.savefig(
    '/disks/shear16/herle/code/plots/voids_size_function_normalised_ratio_l1m9_matched.png',
    bbox_inches='tight'
)
