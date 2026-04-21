"""
Visualization utilities for registration results.

Includes:
  - Dice curve plots (per-slice Dice vs slice index)
  - Deformation field visualization
  - NIfTI savers for predictions and overlays
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib


def plot_dice_curve(zs, dice_vals, seed_idx, out_path, case_tag=""):
    """
    Plot per-slice Dice score vs slice index.

    Args:
        zs: array of slice indices
        dice_vals: array of Dice values
        seed_idx: annotated slice index (vertical line)
        out_path: save path for PNG
        case_tag: case identifier for title
    """
    plt.figure(figsize=(10, 4))
    plt.plot(zs, dice_vals, marker='o', markersize=3)
    plt.axvline(seed_idx, linestyle='--', color='r', label='Seed slice')
    plt.xlabel('Slice index (z)')
    plt.ylabel('Dice score')
    plt.title(f'{case_tag}: Dice vs slice distance')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_registration_panel(moving, fixed, warped, deformation, title=""):
    """
    Build a sanity-check figure for a registration forward pass.

    Mirrors the warped-vs-target grid from MORPH_LER's train2Dregistration.py
    so we can visually confirm the moving image is being deformed toward the
    fixed image during training. Panels:
        moving | fixed | warped
        |warped - fixed| | deformation magnitude | log |det(J)|

    Args:
        moving:      (1, H, W) or (H, W) numpy array, moving/source image.
        fixed:       (1, H, W) or (H, W) numpy array, fixed/target image.
        warped:      (1, H, W) or (H, W) numpy array, warped moving image.
        deformation: (2, H, W) numpy array, pixel-space displacement field.
        title:       figure suptitle.

    Returns:
        matplotlib Figure. Caller is responsible for closing it.
    """
    from utils.jacobian import jacobian_determinant_2d
    import torch

    def _as2d(x):
        x = np.asarray(x)
        return x[0] if x.ndim == 3 else x

    mov = _as2d(moving)
    fix = _as2d(fixed)
    war = _as2d(warped)

    disp_mag = np.sqrt(np.asarray(deformation)[0] ** 2 +
                       np.asarray(deformation)[1] ** 2)

    flow_t = torch.from_numpy(np.asarray(deformation)[None].astype(np.float32))
    det_J = jacobian_determinant_2d(flow_t)[0, 0].numpy()
    log_det = np.log(np.clip(np.abs(det_J), 1e-6, None))

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])

    axes[0, 0].imshow(mov, cmap='gray'); axes[0, 0].set_title('moving')
    axes[0, 1].imshow(fix, cmap='gray'); axes[0, 1].set_title('fixed (target)')
    axes[0, 2].imshow(war, cmap='gray'); axes[0, 2].set_title('warped moving')

    diff = np.abs(war - fix)
    axes[1, 0].imshow(diff, cmap='magma'); axes[1, 0].set_title('|warped - fixed|')
    m1 = axes[1, 1].imshow(disp_mag, cmap='viridis')
    axes[1, 1].set_title('‖deformation‖ (px)')
    plt.colorbar(m1, ax=axes[1, 1], fraction=0.046, pad=0.04)
    m2 = axes[1, 2].imshow(log_det, cmap='RdBu_r')
    axes[1, 2].set_title('log |det(J)|')
    plt.colorbar(m2, ax=axes[1, 2], fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_metric_comparison(zs, vals_before, vals_after, seed_idx, ylabel,
                           title, out_path, label_before="before",
                           label_after="after"):
    """Overlay two metric curves on the same axes (e.g. before vs. refined).

    Useful for visually checking whether slice-wise degradation from the seed
    persists after refinement.
    """
    plt.figure(figsize=(10, 4))
    plt.plot(zs, vals_before, marker='o', markersize=3, alpha=0.8,
             label=label_before)
    plt.plot(zs, vals_after, marker='o', markersize=3, alpha=0.8,
             label=label_after)
    plt.axvline(seed_idx, linestyle='--', color='r', label='Seed slice')
    plt.xlabel('Slice index (z)')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_metric_curve(zs, vals, seed_idx, ylabel, title, out_path):
    """Generic metric curve plotter."""
    plt.figure(figsize=(10, 4))
    plt.plot(zs, vals, marker='o', markersize=3)
    plt.axvline(seed_idx, linestyle='--', color='r', label='Seed slice')
    plt.xlabel('Slice index (z)')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_nifti(vol_zhw, out_path, dtype=np.int16):
    """Save a [Z, H, W] volume as NIfTI."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    nii = nib.Nifti1Image(vol_zhw.astype(dtype), np.eye(4))
    nib.save(nii, out_path)


def save_overlap_nifti(gt_zhw, pred_zhw, out_path):
    """
    Save GT+Pred overlap as NIfTI for visualization.

    Labels: 0=background, 1=GT only, 2=Pred only, 3=overlap
    """
    gt_fg = (gt_zhw > 0).astype(np.uint8)
    pr_fg = (pred_zhw > 0).astype(np.uint8)
    overlay = gt_fg + pr_fg * 2  # 0, 1, 2, 3
    save_nifti(overlay, out_path, dtype=np.uint8)


def boxplot_metrics(values_list, ylabel, title, out_path):
    """Create a boxplot from a list of values."""
    plt.figure()
    plt.boxplot(values_list, vert=True, showfliers=False)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def boxplot_by_source(values_by_source, ylabel, title, out_path):
    """
    Create a grouped boxplot, one box per source.

    Args:
        values_by_source: dict { source_name: list of values }
        ylabel, title: plot labels
        out_path: save path for PNG
    """
    sources = sorted(values_by_source.keys())
    data = [np.asarray(values_by_source[s], dtype=np.float32) for s in sources]
    # Drop NaNs from each group
    data = [d[np.isfinite(d)] for d in data]

    plt.figure(figsize=(max(4, len(sources) * 1.5), 5))
    bp = plt.boxplot(data, vert=True, showfliers=False, patch_artist=True,
                     labels=sources)
    for patch, color in zip(bp['boxes'], plt.cm.tab10(np.linspace(0, 1, len(sources)))):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def summary_stats(values):
    """Return {'mean','std','median','min','max','n'} for finite values."""
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {'n': 0, 'mean': float('nan'), 'std': float('nan'),
                'median': float('nan'), 'min': float('nan'), 'max': float('nan')}
    return {
        'n': int(arr.size),
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'median': float(np.median(arr)),
        'min': float(arr.min()),
        'max': float(arr.max()),
    }


def write_aggregate_stats(stats_by_source, stats_overall, out_path):
    """
    Write human-readable aggregate stats text file.

    Args:
        stats_by_source: dict { source_name: {metric_name: stats_dict} }
        stats_overall: dict { metric_name: stats_dict }
        out_path: save path (.txt)
    """
    lines = []
    lines.append("=" * 72)
    lines.append("AGGREGATE EVALUATION METRICS")
    lines.append("=" * 72)

    def _fmt(s):
        if s['n'] == 0:
            return "n=0 (no data)"
        return (f"n={s['n']:3d}  mean={s['mean']:.4f}  std={s['std']:.4f}  "
                f"median={s['median']:.4f}  min={s['min']:.4f}  max={s['max']:.4f}")

    for src in sorted(stats_by_source.keys()):
        lines.append("")
        lines.append(f"[{src}]")
        for metric, s in stats_by_source[src].items():
            lines.append(f"  {metric:<12s}: {_fmt(s)}")

    lines.append("")
    lines.append("[OVERALL]")
    for metric, s in stats_overall.items():
        lines.append(f"  {metric:<12s}: {_fmt(s)}")
    lines.append("")

    with open(out_path, 'w') as f:
        f.write("\n".join(lines))


def _normalize_for_display(img, lo_pct=1.0, hi_pct=99.0):
    """Percentile-based contrast stretch for display."""
    lo = np.percentile(img, lo_pct)
    hi = np.percentile(img, hi_pct)
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    img_n = (img - lo) / (hi - lo)
    return np.clip(img_n, 0.0, 1.0)


def save_overlay_montage(img_zhw, gt_zhw, pred_zhw, seed_idx, z_start, z_end,
                         out_path, num_slices=9, title=""):
    """
    Save a montage of slice-level GT + Pred overlays on top of CT intensity.

    Picks `num_slices` evenly spaced slice indices within [z_start, z_end],
    overlays GT (green) and Pred (red) outlines on each slice, and saves as
    a single PNG.

    Args:
        img_zhw: (Z, H, W) CT volume
        gt_zhw: (Z, H, W) integer ground-truth labels
        pred_zhw: (Z, H, W) integer predicted labels
        seed_idx: seed slice index (marked)
        z_start, z_end: organ slice range
        out_path: save path (.png)
        num_slices: how many slices to show (default 9)
        title: optional montage title
    """
    Z = img_zhw.shape[0]
    z_start = max(0, int(z_start))
    z_end = min(Z - 1, int(z_end))

    if z_end <= z_start:
        return

    # Evenly spaced slice indices, always including seed
    slice_ids = np.linspace(z_start, z_end, num_slices).astype(int)
    # Ensure seed slice is included
    if seed_idx not in slice_ids and z_start <= seed_idx <= z_end:
        slice_ids = np.sort(np.unique(np.append(slice_ids, seed_idx)))
    n = len(slice_ids)

    # Layout: grid roughly sqrt(n) wide
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 2.8, nrows * 3.0),
                             squeeze=False)
    for i, z in enumerate(slice_ids):
        r, c = i // ncols, i % ncols
        ax = axes[r][c]
        img = _normalize_for_display(img_zhw[z])
        ax.imshow(img, cmap='gray', interpolation='nearest')

        gt = (gt_zhw[z] > 0).astype(np.float32)
        pr = (pred_zhw[z] > 0).astype(np.float32)

        # GT outline (green) and Pred outline (red) via contour
        if gt.any():
            ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.0)
        if pr.any():
            ax.contour(pr, levels=[0.5], colors='red', linewidths=1.0)

        is_seed = (z == seed_idx)
        tag = f"z={z}" + ("  [seed]" if is_seed else "")
        ax.set_title(tag, fontsize=9, color='red' if is_seed else 'black')
        ax.axis('off')

    # Fill unused cells
    for j in range(n, nrows * ncols):
        r, c = j // ncols, j % ncols
        axes[r][c].axis('off')

    if title:
        fig.suptitle(title, fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        plt.tight_layout()

    plt.savefig(out_path, dpi=120)
    plt.close()
