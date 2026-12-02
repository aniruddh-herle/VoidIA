"""
Diagnostic: per-patch object counts for jackknife patching.

Mirrors ia_corr_joint_particles_vm_feedback.py verbatim up to the
compute_2p_corr call, then applies the box-patching logic from
compute_2p_corr.__init__ and reports how many voids / galaxies /
matter particles land in each patch.

Warnings chain:
  rr_jk[i,:] == 0  (empty patch)
  → divide by zero in xi_jk[i,:]
  → NaN in xi_diff
  → NaN in cov_jk
  → invalid divide in cov_norm
"""

import numpy as np
import pandas as pd
import sys, os

# ── same paths / settings as main script ────────────────────────────────────
path      = '/disks/shear16/herle/shape_catalogues/catalogs/mass_cut_12/'
run       = 'L1000N1800'
redshift  = '0.0'
h         = 0.681
box_size  = 1000          # L1000N1800

# patching parameters (verbatim from compute_2p_corr.__init__)
NPatches_cfg  = 125
Nsub_box      = int(round(NPatches_cfg ** (1. / 3)))   # = 5
NPatches      = int(Nsub_box ** 3)                      # = 125
patch_size    = (box_size * h) / Nsub_box               # in h^-1 Mpc

modes   = ['FIDUCIAL', 'WEAK_AGN', 'STRONG_AGN', 'STRONGER_AGN',
           'STRONGEST_AGN', 'STRONG_SUPERNOVA',
           'JETS_published', 'STRONG_JETS_published']

r_bins  = [(0, 10), (10, 20), (20, 30)]

# column names (verbatim)
col_names_box = ['halo_centre_x', 'halo_centre_y', 'halo_centre_z',
                 'e1', 'e2', 'weight']
x_col, y_col, z_col = col_names_box[0], col_names_box[1], col_names_box[2]


def assign_patches(df, x_col, y_col, z_col, patch_size, Nsub_box):
    """Verbatim from compute_2p_corr.__init__ (box branch)."""
    ix = np.clip(np.floor(df[x_col] / patch_size).astype(int), 0, Nsub_box - 1)
    iy = np.clip(np.floor(df[y_col] / patch_size).astype(int), 0, Nsub_box - 1)
    iz = np.clip(np.floor(df[z_col] / patch_size).astype(int), 0, Nsub_box - 1)
    return ix + iy * Nsub_box + iz * Nsub_box ** 2   # 0 … NPatches-1


def patch_stats(patch_ids, label, NPatches):
    counts = np.bincount(patch_ids, minlength=NPatches)
    empty  = int(np.sum(counts == 0))
    sparse = int(np.sum((counts > 0) & (counts < 5)))
    print(f"    [{label}]  min={counts.min():4d}  max={counts.max():5d}"
          f"  mean={counts.mean():.1f}  empty patches={empty}"
          f"  patches<5={sparse}")
    if empty > 0 or sparse > 0:
        bad = np.where(counts < 5)[0]
        print(f"      ↳ patch ids with <5 objects: {bad[:20]}"
              f"{'...' if len(bad) > 20 else ''}")
    return counts


# ── load matter positions once per mode (expensive) ─────────────────────────
# We cache per mode because the file is the same across r_bins.
matter_cache = {}

print(f"Patch layout: {Nsub_box}^3 = {NPatches} patches, "
      f"patch_size = {patch_size:.2f} h^-1 Mpc\n")
print("=" * 72)

for Rmin, Rmax in r_bins:
    print(f"\n{'='*72}")
    print(f"Rmin, Rmax = ({Rmin}, {Rmax})")
    print(f"{'='*72}")

    for mode in modes:
        print(f"\n  ── {mode} ──")

        # ── matter particles (verbatim from main script) ─────────────────
        if mode not in matter_cache:
            particle_file = (f"/disks/shear16/herle/particle_data/"
                             f"L1000N1800_HYDRO_{mode}_77.npy")
            pos_dm = np.load(particle_file)
            pos_dm = pos_dm.astype(np.float32)
            pos_dm *= np.float32(h)
            matter_positions = pd.DataFrame(
                pos_dm,
                columns=['halo_centre_x', 'halo_centre_y', 'halo_centre_z']
            )
            del pos_dm
            matter_positions['weight'] = np.float32(1.0)
            matter_positions['e1']     = np.float32(1.0)
            matter_positions['e2']     = np.float32(1.0)
            matter_cache[mode] = matter_positions
        else:
            matter_positions = matter_cache[mode]

        # ── galaxy shapes (verbatim from main script) ────────────────────
        data_file   = f'{path}{run}_HYDRO_{mode}_{redshift}_19aug.h5'
        data_shapes = pd.read_hdf(data_file)

        data_shapes['q'] = (data_shapes['b_stellar_it_2d'] /
                            data_shapes['a_stellar_it_2d'])
        data_shapes = data_shapes[data_shapes['N_stellar'] > 300]

        data_shapes['e'] = (1 - data_shapes.q) / (1 + data_shapes.q)
        theta = np.arctan2(data_shapes.e1y_stellar_it_2d,
                           data_shapes.e1x_stellar_it_2d)
        data_shapes['e1'] = -data_shapes.e * np.cos(2 * theta)
        data_shapes['e2'] = -data_shapes.e * np.sin(2 * theta)

        a = 1.0 / (1.0 + float(redshift))
        for coord in ['x', 'y', 'z']:
            data_shapes[f'halo_centre_{coord}'] = (
                data_shapes[f'halo_centre_{coord}'] * h * (1 / a)
            ) / 1e3

        data_shapes['weight'] = np.ones(len(data_shapes))

        # ── voids (verbatim from main script) ────────────────────────────
        voids = np.loadtxt(
            '/disks/shear16/herle/voids/zobov-Flamingo_output_fulltracer'
            + mode + '_cat.txt'
        )
        cols      = ["ID", "x", "y", "z", "Rv"]
        void_data = pd.DataFrame(voids[:, :5], columns=cols)
        void_data = void_data[(void_data['Rv'] >= Rmin) &
                              (void_data['Rv'] <  Rmax)]

        void_data = void_data.rename(columns={
            'x': 'halo_centre_x',
            'y': 'halo_centre_y',
            'z': 'halo_centre_z'
        })
        void_positions = void_data[['halo_centre_x',
                                    'halo_centre_y',
                                    'halo_centre_z']].copy()
        void_positions['weight'] = 1.0

        print(f"    N_voids={len(void_positions)}  "
              f"N_galaxies={len(data_shapes)}  "
              f"N_matter={len(matter_positions)}")

        # ── assign patches (verbatim from compute_2p_corr.__init__) ──────
        void_patches    = assign_patches(void_positions,
                                         x_col, y_col, z_col,
                                         patch_size, Nsub_box)
        galaxy_patches  = assign_patches(data_shapes,
                                         x_col, y_col, z_col,
                                         patch_size, Nsub_box)
        matter_patches  = assign_patches(matter_positions,
                                         x_col, y_col, z_col,
                                         patch_size, Nsub_box)

        void_counts   = patch_stats(void_patches,   "voids",   NPatches)
        galaxy_counts = patch_stats(galaxy_patches, "galaxies", NPatches)
        matter_counts = patch_stats(matter_patches, "matter",  NPatches)

        # ── jackknife leave-one-out: how many objects remain? ────────────
        # The risk: when patch i is excluded, the remaining random catalogue
        # in some r-bins may still be empty → rr_jk = 0 → divide-by-zero.
        # Here we just flag the worst-case void patch removal.
        print(f"    JK leave-one-out void counts: "
              f"min remaining = {void_counts.sum() - void_counts.max():d}  "
              f"(removing the largest patch of "
              f"{void_counts.max()} voids)")
        print(f"    JK leave-one-out min remaining (smallest patch excluded)"
              f" = {void_counts.sum() - void_counts.min():d}")

        # ── full per-patch table for the void catalogue ───────────────────
        print(f"\n    Per-patch void counts (patch_id: count) — "
              f"showing patches with < 10 objects:")
        few = {pid: cnt for pid, cnt in enumerate(void_counts) if cnt < 10}
        if few:
            for pid, cnt in sorted(few.items()):
                print(f"      patch {pid:3d}: {cnt} voids")
        else:
            print("      None — all patches have ≥ 10 voids.")

print("\nDone.")