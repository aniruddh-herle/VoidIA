# # compute_tracer_stats.py
# from scipy.spatial import KDTree
# import numpy as np
# from mnras import *

# # =============================================================
# # Settings
# # =============================================================
# h            = 0.681
# N_PATCHES    = 64
# Nsub         = int(round(N_PATCHES ** (1. / 3)))
# NN_SUBSAMPLE = 200_000
# rng          = np.random.default_rng(42)
# out_dir      = '/disks/shear16/herle/code/temp_data/'

# _base = '/disks/shear16/herle/shape_catalogues/HBT/new/mass_cut_10/'

# tracer_entries = [
#     dict(path=_base + 'L2800N5040_HYDRO_FIDUCIAL_0.0_tracer_positions_2.npy',
#          label=r'L2p8$\_$m9',          color='#332288', L=2800),
#     dict(path=_base + 'L1000N1800_HYDRO_FIDUCIAL_0.0_tracer_positions_2.npy',
#          label=r'L1$\_$m9',            color='#117733', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_WEAK_AGN_0.0_tracer_positions_2.npy',
#          label=r'fgas$+2\sigma$',       color='#ABD0E6', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_STRONG_AGN_0.0_tracer_positions_2.npy',
#          label=r'fgas$-2\sigma$',       color='#6AAED6', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_STRONGER_AGN_0.0_tracer_positions_2.npy',
#          label=r'fgas$-4\sigma$',       color='#3787C0', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_STRONGEST_AGN_0.0_tracer_positions_2.npy',
#          label=r'fgas$-8\sigma$',       color='#105BA4', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_STRONG_SUPERNOVA_0.0_tracer_positions_2.npy',
#          label=r'M*$-\sigma$',          color='#FF8C40', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_JETS_published_0.0_tracer_positions_2.npy',
#          label='Jets',                  color='#7EFF4B', L=1000),
#     dict(path=_base + 'L1000N1800_HYDRO_STRONG_JETS_published_0.0_tracer_positions_2.npy',
#          label=r'Jets fgas$-4\sigma$',  color='#55E18E', L=1000),
# ]

# # =============================================================
# # Compute
# # =============================================================
# nn_means    = []
# nn_errs     = []
# densities   = []
# dens_errs   = []
# n_tracers   = []

# print('=' * 70)
# print('NN INTER-TRACER DISTANCE  +  JACKKNIFE NUMBER DENSITY')
# print(f'  Patches : {Nsub}×{Nsub}×{Nsub} = {N_PATCHES}'
#       f'   NN subsample : {NN_SUBSAMPLE:,}')
# print('=' * 70)

# for entry in tracer_entries:

#     pos   = np.load(entry['path'])
#     L     = entry['L']
#     label = entry['label']
#     N     = len(pos)

#     box_extent = L * h
#     V_box      = box_extent ** 3
#     patch_size = box_extent / Nsub
#     V_patch    = V_box / N_PATCHES

#     # ── NN inter-tracer distance ──────────────────────────────
#     tree = KDTree(pos)

#     if N > NN_SUBSAMPLE:
#         idx       = rng.choice(N, size=NN_SUBSAMPLE, replace=False)
#         query_pos = pos[idx]
#     else:
#         query_pos = pos

#     dd, _   = tree.query(query_pos, k=2, workers=-1)
#     nn_dist = dd[:, 1]

#     nn_mean = nn_dist.mean()
#     nn_err  = nn_dist.std() / np.sqrt(len(nn_dist))

#     nn_means.append(nn_mean)
#     nn_errs.append(nn_err)

#     # ── jackknife number density ──────────────────────────────
#     ix       = np.clip(np.floor(pos[:, 0] / patch_size).astype(int), 0, Nsub - 1)
#     iy       = np.clip(np.floor(pos[:, 1] / patch_size).astype(int), 0, Nsub - 1)
#     iz       = np.clip(np.floor(pos[:, 2] / patch_size).astype(int), 0, Nsub - 1)
#     patch_id = ix + iy * Nsub + iz * Nsub ** 2

#     n_jk = np.array([
#         (N - (patch_id == k).sum()) / (V_box - V_patch)
#         for k in range(N_PATCHES)
#     ])

#     n_mean   = N / V_box
#     sigma_jk = np.sqrt(
#         (N_PATCHES - 1) / N_PATCHES
#         * np.sum((n_jk - n_jk.mean()) ** 2)
#     )

#     densities.append(n_mean)
#     dens_errs.append(sigma_jk)
#     n_tracers.append(N)

#     print(
#         f'\n  {label:<25}'
#         f'  N = {N:>12,}'
#         f'  NN = {nn_mean:.4f} ± {nn_err:.4f} Mpc/h'
#         f'   n = {n_mean:.4e} ± {sigma_jk:.2e} (h/Mpc)³'
#     )

# # =============================================================
# # Save
# # =============================================================
# np.savez(
#     out_dir + 'tracer_nn_density_jk.npz',
#     nn_means    = np.array(nn_means),
#     nn_errs     = np.array(nn_errs),
#     densities   = np.array(densities),
#     dens_errs   = np.array(dens_errs),
#     n_tracers   = np.array(n_tracers),
#     labels      = np.array([e['label'] for e in tracer_entries]),
#     colors      = np.array([e['color'] for e in tracer_entries]),
#     box_sizes   = np.array([e['L']     for e in tracer_entries]),
# )

# print(f'\nSaved to {out_dir}tracer_nn_density_jk.npz')

# plot_tracer_stats.py
import numpy as np
import matplotlib.pyplot as plt
from mnras import *

# =============================================================
# Load
# =============================================================
d = np.load(
    '/disks/shear16/herle/code/temp_data/tracer_nn_density_jk.npz',
    allow_pickle=True,
)

nn_means  = d['nn_means']
nn_errs   = d['nn_errs']
densities = d['densities']
dens_errs = d['dens_errs']
labels    = d['labels'].tolist()
colors    = d['colors'].tolist()
y_pos     = np.arange(len(labels))

# =============================================================
# Plot
# =============================================================
fig, axes = plt.subplots(
    2, 1,
    figsize=(5, 12),
    sharey=True,
)
fig.subplots_adjust(wspace=0.08)

# ── left: NN inter-tracer distance ───────────────────────────
ax = axes[0]
for i, (val, err, color) in enumerate(zip(nn_means, nn_errs, colors)):
    ax.errorbar(
        val, i,
        xerr=err,
        fmt='o',
        color=color,
        capsize=4, capthick=1.5,
        linewidth=1.5, markersize=3
    )
ax.set_yticks(y_pos)
ax.set_yticklabels(labels)
ax.set_xlabel(r'Inter-tracer distance, $\bar{d}_{\rm NN}\;[{\rm Mpc}\,h^{-1}]$', fontsize=15)
ax.set_yticklabels(labels, fontsize=15)
ax.tick_params(labelsize=15)
correct_tick_marks(ax)

# ── right: jackknife number density ──────────────────────────
ax = axes[1]
for i, (val, err, color) in enumerate(zip(densities, dens_errs, colors)):
    ax.errorbar(
        val, i,
        xerr=err,
        fmt='o',
        color=color,
        capsize=4, capthick=1.5,
        linewidth=1.5, markersize=3
    )
ax.set_yticks(y_pos)
ax.set_yticklabels([])
ax.set_xlabel(r'$\bar{n}_{\rm tracer}\;[(h\,{\rm Mpc}^{-1})^3]$', fontsize=15)
ax.set_yticklabels(labels, fontsize=15)
ax.tick_params(labelsize=15)
correct_tick_marks(ax)

plt.savefig(
    '/disks/shear16/herle/code/plots/tracer_nn_density_jk.pdf',
    bbox_inches='tight',
)
plt.savefig(
    '/disks/shear16/herle/code/plots/tracer_nn_density_jk.png',
    dpi=200,
    bbox_inches='tight',
)
plt.close()
print('Plot saved.')