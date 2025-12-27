#!/usr/bin/env python3
"""
Synthetic HRTEM image generator with joblib parallelism
and random supercell per image.

Generates N_IMAGES synthetic HRTEM-like images + masks from a single CIF
structure using a randomised set of imaging parameters and random
supercells. Designed for non-interactive use on HPC clusters.

Dependencies:
    pip install ase numpy scipy pillow scikit-image joblib
"""

import os
from math import ceil
import numpy as np
from PIL import Image
from joblib import Parallel, delayed
from ase.io import read as ase_read
from ase.build import make_supercell
from skimage.draw import disk
from scipy.ndimage import gaussian_filter, shift as nd_shift, convolve
from scipy.spatial import cKDTree
import multiprocessing

# ===================== USER / HPC CONFIG =====================

# Single CIF file to use (override via env if desired)
CIF_PATH = os.environ.get("CIF_PATH", "/data/oums-mats-zeolite-ml/spet5347/projected_atoms/cifs/MFI.cif")

# Output root directory (will contain images/ and masks/)
OUT_DIR = os.environ.get("OUT_DIR", "/data/oums-mats-zeolite-ml/spet5347/projected_atoms/mfi_output")

# Total number of images to generate
N_IMAGES = int(os.environ.get("N_IMAGES", "100000"))  # 100_000

# Parallelism: number of parallel workers
DEFAULT_N_JOBS = max(multiprocessing.cpu_count() - 1, 1)
N_JOBS = int(os.environ.get("N_JOBS", str(DEFAULT_N_JOBS)))

# Supercell replication range (random per image)
REP_A_MIN = int(os.environ.get("REP_A_MIN", "4"))
REP_A_MAX = int(os.environ.get("REP_A_MAX", "8"))
REP_B_MIN = int(os.environ.get("REP_B_MIN", "4"))
REP_B_MAX = int(os.environ.get("REP_B_MAX", "8"))
REP_C_MIN = int(os.environ.get("REP_C_MIN", "4"))
REP_C_MAX = int(os.environ.get("REP_C_MAX", "8"))

# angstroms per pixel: random per image in this range
ANG_MIN = float(os.environ.get("ANG_MIN", "0.2"))
ANG_MAX = float(os.environ.get("ANG_MAX", "0.4"))

# Per-atom gaussian sigma (Å): random per image in these ranges
SIGMA_X_MIN = float(os.environ.get("SIGMA_X_MIN", "0.7"))
SIGMA_X_MAX = float(os.environ.get("SIGMA_X_MAX", "1.0"))
SIGMA_Y_MIN = float(os.environ.get("SIGMA_Y_MIN", "0.7"))
SIGMA_Y_MAX = float(os.environ.get("SIGMA_Y_MAX", "1.0"))

# Padding around structure in Å
PADDING_A = float(os.environ.get("PADDING_A", "3.0"))

# Whether to weight atom intensity by Z (False = all atoms equal)
AMPLITUDE_BY_Z = bool(int(os.environ.get("AMPLITUDE_BY_Z", "0")))  # 0 or 1

# Mask params
ATOM_MASK_RADIUS_A = float(os.environ.get("ATOM_MASK_RADIUS_A", "0.6"))
ELEMENT_WHITELIST = ('Si', 'Al')

# RNG seed base (controls reproducible randomness)
RNG_SEED_BASE = int(os.environ.get("RNG_SEED_BASE", "12345"))

# Output crop size
OUT_SIZE = (256, 256)

# Safety limit on image size
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", str(5000 * 5000)))

# HRTEM style defaults
DOG_SIGMA_A1 = 0.3
DOG_SIGMA_A2 = 2.0
DOG_SCALE    = 1.2

# ============================================================
#                     HELPER FUNCTIONS
# ============================================================

def load_cif_as_atoms(cif_path):
    atoms = ase_read(cif_path)
    if atoms.cell is None:
        raise RuntimeError("No cell information found in CIF: " + cif_path)
    return atoms

def make_supercell_from_atoms(atoms, reps=(1,1,1)):
    if tuple(reps) == (1,1,1):
        return atoms.get_positions(), np.array(atoms.get_cell()), list(atoms.get_chemical_symbols())
    M = np.diag(reps)
    super_atoms = make_supercell(atoms, M)
    return super_atoms.get_positions(), np.array(super_atoms.get_cell()), list(super_atoms.get_chemical_symbols())

def get_projection_axes(cell):
    a = cell[0]; b = cell[1]; c = cell[2]
    proj = b / np.linalg.norm(b)   # [010] direction
    e1 = a - np.dot(a, proj) * proj
    if np.linalg.norm(e1) < 1e-8:
        e1 = c - np.dot(c, proj) * proj
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(proj, e1); e2 /= np.linalg.norm(e2)
    return e1, e2, proj

def make_gaussian_kernel(shape, sigma_x, sigma_y=None):
    if sigma_y is None:
        sigma_y = sigma_x
    ny, nx = shape
    y = np.arange(ny) - ny//2
    x = np.arange(nx) - nx//2
    X, Y = np.meshgrid(x, y)
    kern = np.exp(-0.5 * ((X/sigma_x)**2 + (Y/sigma_y)**2))
    return kern

def positions_to_image(positions, cell, symbols=None,
                       angstrom_per_pixel=0.5,
                       sigma_x_A=0.7, sigma_y_A=None,
                       padding_A=5.0, amplitude_by_Z=False,
                       Zmap=None, edge_mode='reflect', max_pixels=MAX_PIXELS):
    if sigma_y_A is None:
        sigma_y_A = sigma_x_A
    if Zmap is None:
        Zmap = {"Si":14, "Al":13, "O":8, "C":6, "H":1, "Na":11, "K":19}

    e1, e2, proj = get_projection_axes(cell)
    u = positions.dot(e1)
    v = positions.dot(e2)

    umin, umax = float(u.min() - padding_A), float(u.max() + padding_A)
    vmin, vmax = float(v.min() - padding_A), float(v.max() + padding_A)

    nx = max(int(ceil((umax - umin) / angstrom_per_pixel)), 1)
    ny = max(int(ceil((vmax - vmin) / angstrom_per_pixel)), 1)

    if nx * ny > max_pixels:
        raise MemoryError(f"Requested image would be too large: {nx} x {ny} = {nx*ny} px; reduce replicate or increase angstrom_per_pixel")

    x = (u - umin) / angstrom_per_pixel
    y = (v - vmin) / angstrom_per_pixel

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = x - x0
    fy = y - y0

    if amplitude_by_Z and symbols is not None:
        amps = np.array([float(Zmap.get(sym, 8)) for sym in symbols], dtype=float)
    else:
        amps = np.ones(len(x), dtype=float)

    w00 = (1 - fx) * (1 - fy)
    w10 = fx * (1 - fy)
    w01 = (1 - fx) * fy
    w11 = fx * fy

    x00 = x0;     y00 = y0
    x10 = x0 + 1; y10 = y0
    x01 = x0;     y01 = y0 + 1
    x11 = x0 + 1; y11 = y0 + 1

    def accum_to_grid(xs, ys, weights):
        valid = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny) & np.isfinite(weights)
        if not np.any(valid):
            return None
        xsv = xs[valid].astype(np.int64)
        ysv = ys[valid].astype(np.int64)
        wv = weights[valid].astype(np.float64)
        lin = ysv * nx + xsv
        acc = np.bincount(lin, weights=wv, minlength=nx*ny)
        return acc

    acc00 = accum_to_grid(x00, y00, amps * w00)
    acc10 = accum_to_grid(x10, y10, amps * w10)
    acc01 = accum_to_grid(x01, y01, amps * w01)
    acc11 = accum_to_grid(x11, y11, amps * w11)

    total = np.zeros(nx*ny, dtype=float)
    for acc in (acc00, acc10, acc01, acc11):
        if acc is not None:
            total += acc

    img = total.reshape((ny, nx))

    sigma_x_px = max(sigma_x_A / angstrom_per_pixel, 0.1)
    sigma_y_px = max(sigma_y_A / angstrom_per_pixel, 0.1)
    img = gaussian_filter(img, sigma=(sigma_y_px, sigma_x_px), mode=edge_mode)

    maxv = float(np.nanmax(img)) if img.size > 0 else 0.0
    if maxv > 0:
        img = img / maxv

    extent = (umin, umax, vmin, vmax)
    return img, extent, (ny, nx)

def atomic_mask_from_positions(positions, cell, angstrom_per_pixel=0.5,
                               padding_A=5.0, radius_A=0.6, element_whitelist=('Si','Al'),
                               symbols=None):
    if symbols is None:
        raise ValueError("atomic_mask_from_positions requires 'symbols' list from ASE atoms")
    def _norm(s):
        s = str(s).strip()
        letters = ''.join(ch for ch in s if ch.isalpha())
        return letters[0].upper() + letters[1:].lower() if letters else s
    whitelist = set(_norm(s) for s in element_whitelist)
    e1, e2, proj = get_projection_axes(cell)
    u = positions.dot(e1); v = positions.dot(e2)
    umin, umax = float(u.min() - padding_A), float(u.max() + padding_A)
    vmin, vmax = float(v.min() - padding_A), float(v.max() + padding_A)
    nx = max(int(ceil((umax - umin) / angstrom_per_pixel)), 1)
    ny = max(int(ceil((vmax - vmin) / angstrom_per_pixel)), 1)
    mask = np.zeros((ny, nx), dtype=float)
    r_px = max(radius_A / angstrom_per_pixel, 1.0)
    norm_symbols = [_norm(s) for s in symbols]
    idx_iter = [i for i, sym in enumerate(norm_symbols) if sym in whitelist]
    for i in idx_iter:
        ui = u[i]; vi = v[i]
        x = (ui - umin) / angstrom_per_pixel
        y = (vi - vmin) / angstrom_per_pixel
        cx = int(round(x)); cy = int(round(y))
        rr, cc = disk((cy, cx), r_px, shape=mask.shape)
        if rr.size > 0:
            mask[rr, cc] = 1.0
    extent = (umin, umax, vmin, vmax)
    return mask, extent, (ny, nx)

def prune_mask_by_nearest_atom(mask_full, positions, symbols, cell,
                               angstrom_per_pixel, padding_A,
                               whitelist=('Si','Al')):
    def _norm(s):
        s = str(s).strip()
        letters = ''.join(ch for ch in s if ch.isalpha())
        return letters[0].upper() + letters[1:].lower() if letters else s
    WL = set(_norm(w) for w in whitelist)
    e1, e2, _ = get_projection_axes(cell)
    u = positions.dot(e1); v = positions.dot(e2)
    umin = float(u.min() - padding_A); vmin = float(v.min() - padding_A)
    x_px = (u - umin) / angstrom_per_pixel
    y_px = (v - vmin) / angstrom_per_pixel
    atom_cols = np.round(x_px).astype(int); atom_rows = np.round(y_px).astype(int)
    ny_full, nx_full = mask_full.shape
    valid = (atom_cols >= 0) & (atom_cols < nx_full) & (atom_rows >= 0) & (atom_rows < ny_full)
    if not np.any(valid):
        return mask_full.copy()
    pts = np.column_stack((atom_cols[valid], atom_rows[valid]))
    atom_idx_map = np.nonzero(valid)[0]
    tree = cKDTree(pts)
    rows, cols = np.nonzero(mask_full > 0.5)
    if rows.size == 0:
        return mask_full.copy()
    mask_pts = np.column_stack((cols, rows))
    _, nn = tree.query(mask_pts, k=1)
    nearest_atom_global_idx = atom_idx_map[nn]
    def _norm_sym(s):
        s = str(s).strip()
        letters = ''.join(ch for ch in s if ch.isalpha())
        return letters[0].upper() + letters[1:].lower() if letters else s
    nearest_syms = [_norm_sym(symbols[i]) for i in nearest_atom_global_idx]
    keep = np.array([ (s in WL) for s in nearest_syms ], dtype=bool)
    pruned = mask_full.copy()
    pruned[rows[~keep], cols[~keep]] = 0.0
    return pruned

def apply_hrtem_style(img,
                      angstrom_per_pixel=0.5,
                      dog_sigma_A1=0.3,
                      dog_sigma_A2=2.0,
                      dog_scale=1.2,
                      detector_blur_A=1.0,
                      contrast_scaling=0.5,
                      photon_counts=300.0,
                      read_noise_std=0.01,
                      add_jitter_px=0.4,
                      invert_intensity=False,
                      rng=None):
    if rng is None:
        rng = np.random.default_rng()
    img0 = np.clip(img.astype(np.float32), 0.0, 1.0)
    sigma_px1 = max(dog_sigma_A1 / angstrom_per_pixel, 0.5)
    sigma_px2 = max(dog_sigma_A2 / angstrom_per_pixel, sigma_px1*2.0)
    ksize = int(max(3, np.ceil(sigma_px2 * 6)))
    if ksize % 2 == 0:
        ksize += 1
    g1 = make_gaussian_kernel((ksize, ksize), sigma_px1, sigma_px1)
    g2 = make_gaussian_kernel((ksize, ksize), sigma_px2, sigma_px2)
    g1 /= (g1.sum() + 1e-12); g2 /= (g2.sum() + 1e-12)
    dog_kernel = g1 - dog_scale * g2
    img_dog = convolve(img0, dog_kernel, mode='reflect')
    mix = 0.6
    img_mixed = (1.0 - mix) * img0 + mix * img_dog
    if invert_intensity:
        img_mixed = 1.0 - img_mixed
    img_mixed = img_mixed * contrast_scaling
    img_mixed = np.clip(img_mixed, 0.0, 1.0)
    det_sigma_px = max(detector_blur_A / angstrom_per_pixel, 0.3)
    img_blur = gaussian_filter(img_mixed, sigma=det_sigma_px, mode='reflect')
    dx = 0.0; dy = 0.0
    if add_jitter_px > 0:
        dy = float(rng.normal(scale=add_jitter_px))
        dx = float(rng.normal(scale=add_jitter_px))
        img_blur = nd_shift(img_blur, shift=(dy, dx), order=1, mode='reflect')
    counts = np.clip(img_blur, 0.0, 1.0) * photon_counts
    counts = rng.poisson(np.maximum(counts, 0.0)).astype(np.float32)
    read_noise_photons = read_noise_std * photon_counts
    counts = counts + rng.normal(scale=read_noise_photons, size=counts.shape)
    img_noisy = counts / (photon_counts + 1e-12)
    gamma = 0.95
    img_final = np.clip(img_noisy, 0.0, None) ** gamma
    lo, hi = np.percentile(img_final, [1.0, 99.0])
    if hi - lo > 1e-8:
        img_final = (img_final - lo) / (hi - lo)
    img_final = np.clip(img_final, 0.0, 1.0)
    return img_final, (dx, dy)

def save_image_png(img, out_png):
    arr = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(arr).save(out_png)

def crop_center(img, target=(256,256), pad_value=None, pad_border_width=5,
                match_noise=True, pad_fill_method='bootstrap', rng=None):
    if img is None:
        raise ValueError("img is None")
    img = np.asarray(img)
    h, w = img.shape
    th, tw = target
    if h >= th and w >= tw:
        y0 = (h - th) // 2
        x0 = (w - tw) // 2
        return img[y0:y0+th, x0:x0+tw]
    if rng is None:
        rng = np.random.default_rng()
    need_pad_y = h < th
    need_pad_x = w < tw
    fill_mode = 'constant'
    mean_b = std_b = None
    border_vals = np.array([], dtype=img.dtype)
    if (need_pad_y or need_pad_x) and pad_value is None:
        bw = int(max(1, min(pad_border_width, max(0, h//4), max(0, w//4))))
        strips = []
        if bw > 0:
            strips.append(img[0:bw, :].ravel())
            strips.append(img[max(h-bw,0):h, :].ravel())
            strips.append(img[:, 0:bw].ravel())
            strips.append(img[:, max(w-bw,0):w].ravel())
        strips = [s for s in strips if s.size > 0]
        if strips:
            border_vals = np.concatenate(strips)
        if border_vals.size == 0 or not match_noise:
            fill_mode = 'constant'
            pad_value = float(np.nanmedian(img)) if img.size > 0 else 0.0
        else:
            mean_b = float(np.nanmean(border_vals))
            std_b  = float(np.nanstd(border_vals))
            fill_mode = pad_fill_method.lower()
    elif pad_value is not None:
        fill_mode = 'constant'
    if fill_mode == 'constant':
        out = np.full((th, tw), pad_value if pad_value is not None else (float(np.nanmedian(img)) if img.size>0 else 0.0), dtype=img.dtype)
    elif fill_mode == 'gaussian':
        samp = rng.normal(loc=mean_b, scale=max(std_b, 1e-12), size=(th, tw))
        vmin = float(np.nanmin(img)) if img.size>0 else 0.0
        vmax = float(np.nanmax(img)) if img.size>0 else 1.0
        samp = np.clip(samp, vmin, vmax)
        out = samp.astype(img.dtype)
    elif pad_fill_method.lower() == 'bootstrap':
        draws = rng.choice(border_vals, size=(th, tw), replace=True)
        out = draws.astype(img.dtype)
    else:
        out = np.full((th, tw), float(np.nanmedian(img)) if img.size>0 else 0.0, dtype=img.dtype)
    src_y_len = min(h, th)
    src_x_len = min(w, tw)
    src_y0 = (h - src_y_len) // 2 if h > src_y_len else 0
    src_x0 = (w - src_x_len) // 2 if w > src_x_len else 0
    src_y1 = src_y0 + src_y_len
    src_x1 = src_x0 + src_x_len
    dst_y0 = (th - src_y_len) // 2 if th > src_y_len else 0
    dst_x0 = (tw - src_x_len) // 2 if tw > src_x_len else 0
    dst_y1 = dst_y0 + src_y_len
    dst_x1 = dst_x0 + src_x_len
    out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out

# ============================================================
#                      WORKER FUNCTION
# ============================================================

def generate_one_image(idx,
                       atoms_base,
                       basename, images_dir, masks_dir,
                       rng_seed_base=RNG_SEED_BASE):
    """Generate ONE image+mask pair with random supercell + random imaging params, and save to disk."""

    # per-image RNG (seeded by base + idx)
    rng_global = np.random.default_rng(rng_seed_base + idx)

    # 0) random supercell replicate for this image
    rep_a = int(rng_global.integers(REP_A_MIN, REP_A_MAX + 1))
    rep_b = int(rng_global.integers(REP_B_MIN, REP_B_MAX + 1))
    rep_c = int(rng_global.integers(REP_C_MIN, REP_C_MAX + 1))
    reps = (rep_a, rep_b, rep_c)

    positions, cell, symbols = make_supercell_from_atoms(atoms_base, reps=reps)

    # 1) random angstrom_per_pixel and sigmas
    ang_pix = float(rng_global.uniform(ANG_MIN, ANG_MAX))
    sx = float(rng_global.uniform(SIGMA_X_MIN, SIGMA_X_MAX))
    sy = float(rng_global.uniform(SIGMA_Y_MIN, SIGMA_Y_MAX))
    tag = f"rep{rep_a}x{rep_b}x{rep_c}_ap{ang_pix:.3f}_sx{sx:.3f}_sy{sy:.3f}"

    # 2) create mask for this ang_pix and prune to whitelist
    mask_full_base, _, _ = atomic_mask_from_positions(
        positions, cell,
        angstrom_per_pixel=ang_pix,
        padding_A=PADDING_A,
        radius_A=ATOM_MASK_RADIUS_A,
        element_whitelist=ELEMENT_WHITELIST,
        symbols=symbols
    )
    mask_full_base = prune_mask_by_nearest_atom(
        mask_full_base, positions, symbols, cell,
        angstrom_per_pixel=ang_pix, padding_A=PADDING_A,
        whitelist=ELEMENT_WHITELIST
    )

    # 3) generate raw image for this ang_pix and sigmas
    img_raw, _, _ = positions_to_image(
        positions, cell,
        symbols=symbols,
        angstrom_per_pixel=ang_pix,
        sigma_x_A=sx, sigma_y_A=sy,
        padding_A=PADDING_A,
        amplitude_by_Z=AMPLITUDE_BY_Z,
        max_pixels=MAX_PIXELS
    )

    # set vacuum background
    vacuum_gray = 0.25
    img_raw = img_raw * (1 - vacuum_gray) + vacuum_gray

    # 4) per-image RNG for noise
    rng_image = np.random.default_rng(rng_global.integers(0, 2**31 - 1))

    # Randomize HRTEM noise parameters
    photon_counts = float(max(300.0, rng_image.normal(loc=300.0, scale=60.0)))
    read_noise_std = float(max(0.01, rng_image.normal(loc=0.01, scale=0.006)))
    detector_blur_A = float(max(1.0, rng_image.normal(loc=1.0, scale=0.05)))
    contrast_scaling = float(np.clip(rng_image.normal(loc=0.5, scale=0.12), 0.1, 1.5))
    add_jitter_px = float(max(0.0, rng_image.normal(loc=0.4, scale=0.05)))

    # 5) apply HRTEM style
    img_hrtem, (dx, dy) = apply_hrtem_style(
        img_raw,
        angstrom_per_pixel=ang_pix,
        dog_sigma_A1=DOG_SIGMA_A1,
        dog_sigma_A2=DOG_SIGMA_A2,
        dog_scale=DOG_SCALE,
        detector_blur_A=detector_blur_A,
        contrast_scaling=contrast_scaling,
        photon_counts=photon_counts,
        read_noise_std=read_noise_std,
        add_jitter_px=add_jitter_px,
        invert_intensity=True,
        rng=rng_image
    )

    # 6) shift mask to match jitter and crop both to OUT_SIZE
    mask_shifted = nd_shift(mask_full_base, shift=(dy, dx), order=0, mode='reflect')

    rng_for_crop = np.random.default_rng(rng_global.integers(0, 2**31 - 1))
    img_crop = crop_center(img_hrtem, OUT_SIZE, pad_value=None, rng=rng_for_crop)
    mask_crop = crop_center(mask_shifted, OUT_SIZE, pad_value=0.0, match_noise=False, rng=rng_for_crop)

    # 7) build filenames
    n_str = f"{idx:06d}"   # zero-padded index
    img_name  = f"{basename}_proj_010_{OUT_SIZE[0]}_{tag}_{n_str}.png"
    mask_name = f"{basename}_proj_010_{OUT_SIZE[0]}_{tag}_mask_{n_str}.png"

    out_png  = os.path.join(images_dir, img_name)
    mask_png = os.path.join(masks_dir,  mask_name)

    # save PNGs
    save_image_png(img_crop, out_png)
    mask_u8 = (np.clip(mask_crop, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(mask_u8).save(mask_png)

    return 0

# ============================================================
#                           MAIN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    images_dir = os.path.join(OUT_DIR, "images")
    masks_dir  = os.path.join(OUT_DIR, "masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)

    if not os.path.exists(CIF_PATH):
        raise FileNotFoundError(f"CIF not found: {CIF_PATH}")

    atoms = load_cif_as_atoms(CIF_PATH)
    basename = os.path.splitext(os.path.basename(CIF_PATH))[0]

    print("CIF:", CIF_PATH)
    print("Base cell (Å):\n", np.array(atoms.get_cell()))
    print(f"Random replicate per image in ranges: "
          f"a={REP_A_MIN}-{REP_A_MAX}, "
          f"b={REP_B_MIN}-{REP_B_MAX}, "
          f"c={REP_C_MIN}-{REP_C_MAX}")
    print(f"Generating {N_IMAGES} images with {N_JOBS} parallel workers...")
    print("Output dir:", OUT_DIR)

    Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(generate_one_image)(
            idx,
            atoms,
            basename, images_dir, masks_dir,
            rng_seed_base=RNG_SEED_BASE
        )
        for idx in range(N_IMAGES)
    )

    print("Done.")
    print("Images:", images_dir)
    print("Masks: ", masks_dir)

if __name__ == "__main__":
    main()

