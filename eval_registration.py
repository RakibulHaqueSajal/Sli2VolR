"""
Evaluation script for registration backends.

Performs slice-by-slice mask propagation from an annotated seed slice
and computes Dice, surface distance, and Hausdorff metrics.

Supports:
  --backend sli2vol     (correlation-based warping, stepwise propagation)
  --backend transmorph  (deformation field warping, stepwise propagation)

Usage example:
    python eval_registration.py \
        --backend sli2vol \
        --ckpt checkpoints/sli2vol_baseline/best_model.pth \
        --sourceA_root /path/to/sourceA \
        --sourceB_root /path/to/sourceB \
        --setting B --train_sources SourceA --test_sources SourceB \
        --out_root results/sli2vol_baseline
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from scipy.ndimage import binary_dilation, binary_fill_holes, binary_erosion, distance_transform_edt
from skimage.measure import label

from models.sli2vol_original import Sli2VolRegistration, weight_init, edge_profile
from models.spatial_transformer import warp_image
from utils.visualization import (
    plot_dice_curve, plot_metric_curve, save_nifti, save_overlap_nifti, boxplot_metrics,
    boxplot_by_source, summary_stats, write_aggregate_stats, save_overlay_montage,
)
from comet_utils import add_comet_args, init_comet_experiment, log_metrics, log_summary_stats, end_experiment


# ============================================================
# Verification module (from original Sli2Vol)
# ============================================================
def verification_module(mask_img, mask_collection, img, img_collection, template):
    """
    Refine predicted mask using intensity-based likelihood and morphological operations.

    Args:
        mask_img: (H, W) predicted mask for current slice
        mask_collection: (F, H, W) history of predicted masks
        img: (1, H, W) current slice image
        img_collection: (F, 1, H, W) history of slice images
        template: unused (kept for API compatibility)

    Returns:
        (refined_mask, template)
    """
    num_class = int(np.max(mask_collection[-1]))
    mask_refine = np.zeros(mask_img.shape, dtype=np.int32)

    for nc in range(1, num_class + 1):
        mask_history = (mask_collection[-1] == nc).astype(np.float32)
        mask_img_temp = (mask_img == nc).astype(np.float32)

        mask_neg = binary_dilation(mask_history, iterations=5).astype(np.float32) - mask_history
        mask_neg = (mask_neg > 0).astype(np.float32)

        mask_neg_c = np.tile(mask_neg[None, ...], (img.shape[0], 1, 1))
        mask_pos_c = np.tile(mask_history[None, ...], (img.shape[0], 1, 1))

        pos_means, neg_means = [], []
        for ci in range(mask_pos_c.shape[0]):
            pos_vals = img_collection[-1, ci][mask_pos_c[ci] == 1]
            neg_vals = img_collection[-1, ci][mask_neg_c[ci] == 1]
            pos_means.append(np.mean(pos_vals) if pos_vals.size > 0 else np.nan)
            neg_means.append(np.mean(neg_vals) if neg_vals.size > 0 else np.nan)

        pos_means = np.array(pos_means, dtype=np.float32)
        neg_means = np.array(neg_means, dtype=np.float32)

        feature_positive = np.ones_like(img, dtype=np.float32) * pos_means[:, None, None]
        feature_negative = np.ones_like(img, dtype=np.float32) * neg_means[:, None, None]

        feature_positive = np.sum((img - feature_positive) ** 2, axis=0)
        feature_negative = np.sum((img - feature_negative) ** 2, axis=0)

        positive_likelihood = np.zeros_like(feature_positive, dtype=np.float32)
        positive_likelihood[feature_positive < feature_negative] = 1.0
        positive_likelihood = positive_likelihood * mask_img_temp
        positive_likelihood[positive_likelihood > 0] = 1.0
        positive_likelihood[~np.isfinite(positive_likelihood)] = 0.0

        positive_likelihood = binary_fill_holes(positive_likelihood).astype(np.int32)
        positive_likelihood = binary_dilation(positive_likelihood, iterations=2)
        positive_likelihood = binary_erosion(positive_likelihood, iterations=2)
        positive_likelihood = binary_fill_holes(positive_likelihood).astype(np.int32)

        mask_refine[positive_likelihood > 0] = nc

    return mask_refine, template


# ============================================================
# Metric helpers
# ============================================================
def dice_binary(pred, gt, eps=1e-8):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    den = pred.sum() + gt.sum()
    return float((2.0 * inter + eps) / (den + eps))


def dice_multiclass_slice(pred_hw, gt_hw):
    cls = np.unique(gt_hw)
    cls = cls[cls != 0]
    if cls.size == 0:
        return 1.0 if np.max(pred_hw) == 0 else 0.0
    return float(np.mean([dice_binary(pred_hw == c, gt_hw == c) for c in cls]))


def surface_mask(binary_hw):
    fg = binary_hw.astype(bool)
    if not fg.any():
        return np.zeros_like(fg, dtype=bool)
    er = binary_erosion(fg, iterations=1, border_value=0)
    return np.logical_and(fg, np.logical_not(er))


def symmetric_hausdorff(pred_hw, gt_hw):
    pred_fg = (pred_hw > 0)
    gt_fg = (gt_hw > 0)
    if (not pred_fg.any()) and (not gt_fg.any()):
        return 0.0
    if pred_fg.any() != gt_fg.any():
        return np.nan

    pred_s = surface_mask(pred_fg)
    gt_s = surface_mask(gt_fg)
    if not pred_s.any():
        pred_s = pred_fg
    if not gt_s.any():
        gt_s = gt_fg

    dt_pred = distance_transform_edt(~pred_s)
    dt_gt = distance_transform_edt(~gt_s)

    d1 = dt_pred[gt_s].max() if gt_s.any() else np.nan
    d2 = dt_gt[pred_s].max() if pred_s.any() else np.nan
    return float(max(d1, d2))


def symmetric_mean_surface_distance(pred_hw, gt_hw):
    pred_fg = (pred_hw > 0)
    gt_fg = (gt_hw > 0)
    if (not pred_fg.any()) and (not gt_fg.any()):
        return 0.0
    if pred_fg.any() != gt_fg.any():
        return np.nan

    pred_s = surface_mask(pred_fg)
    gt_s = surface_mask(gt_fg)
    if not pred_s.any() or not gt_s.any():
        pred_s, gt_s = pred_fg, gt_fg

    dt_pred = distance_transform_edt(~pred_s)
    dt_gt = distance_transform_edt(~gt_s)

    d1 = dt_pred[gt_s].mean() if gt_s.any() else np.nan
    d2 = dt_gt[pred_s].mean() if pred_s.any() else np.nan
    return float(0.5 * (d1 + d2))


# ============================================================
# Mask propagation
# ============================================================
def propagate_mask_sli2vol(model, img_zhw, seed_idx, seed_mask,
                           use_verification=True, device='cuda'):
    """
    Propagate mask bidirectionally using Sli2Vol correlation-based warping.

    Args:
        model: Sli2VolRegistration in eval mode
        img_zhw: (Z, H, W) numpy float32 image volume
        seed_idx: int, annotated slice index
        seed_mask: (H, W) numpy int32 mask at seed slice
        use_verification: apply verification module
        device: torch device

    Returns:
        pred_zhw: (Z, H, W) numpy int32 predicted masks
    """
    Z, H, W = img_zhw.shape
    pred_zhw = np.zeros((Z, H, W), dtype=np.int32)
    pred_zhw[seed_idx] = seed_mask.copy()

    img_gpu = torch.from_numpy(img_zhw[None, ...]).float().to(device)  # (1, Z, H, W)

    # Backward propagation (seed -> 0)
    template = []
    mask_collection = pred_zhw[seed_idx:seed_idx + 1].copy()
    img_collection = img_zhw[seed_idx:seed_idx + 1][:, None, ...].copy()

    for i in range(seed_idx, 0, -1):
        frame1 = img_gpu[:, i:i + 1]    # source
        frame2 = img_gpu[:, i - 1:i]    # target
        mask1 = torch.from_numpy(pred_zhw[i:i + 1]).unsqueeze(0).float().to(device)

        warped_mask, logits = model.forward_with_mask(frame1, frame2, mask1)
        out = warped_mask.squeeze().cpu().numpy().astype(np.int32)

        if use_verification:
            img_next = img_zhw[i - 1:i]
            out, template = verification_module(out, mask_collection, img_next, img_collection, template)

        pred_zhw[i - 1] = out
        mask_collection = np.concatenate([mask_collection, out[None, ...]], axis=0)
        img_collection = np.concatenate([img_collection, img_zhw[i - 1:i][:, None, ...]], axis=0)

        if np.max(out) == 0:
            break

    # Forward propagation (seed -> Z-1)
    template = []
    mask_collection = pred_zhw[seed_idx:seed_idx + 1].copy()
    img_collection = img_zhw[seed_idx:seed_idx + 1][:, None, ...].copy()

    for i in range(seed_idx, Z - 1):
        frame1 = img_gpu[:, i:i + 1]
        frame2 = img_gpu[:, i + 1:i + 2]
        mask1 = torch.from_numpy(pred_zhw[i:i + 1]).unsqueeze(0).float().to(device)

        warped_mask, logits = model.forward_with_mask(frame1, frame2, mask1)
        out = warped_mask.squeeze().cpu().numpy().astype(np.int32)

        if use_verification:
            img_next = img_zhw[i + 1:i + 2]
            out, template = verification_module(out, mask_collection, img_next, img_collection, template)

        pred_zhw[i + 1] = out
        mask_collection = np.concatenate([mask_collection, out[None, ...]], axis=0)
        img_collection = np.concatenate([img_collection, img_zhw[i + 1:i + 2][:, None, ...]], axis=0)

        if np.max(out) == 0:
            break

    return pred_zhw


def _register_pair_with_resize(model, source_full, target_full, model_size, device):
    """
    Run a deformation-based registration model on a downsampled slice pair, then
    return a deformation field at the FULL resolution in pixel units.

    Args:
        source_full: (1, 1, H_full, W_full) tensor
        target_full: (1, 1, H_full, W_full) tensor
        model_size: (H_m, W_m) the model's configured spatial size
        device: torch device

    Returns:
        flow_full: (1, 2, H_full, W_full) pixel-space displacement at full res
    """
    H_full, W_full = source_full.shape[2], source_full.shape[3]
    H_m, W_m = model_size

    if (H_full, W_full) != (H_m, W_m):
        source_m = F.interpolate(source_full, size=(H_m, W_m),
                                 mode='bilinear', align_corners=False)
        target_m = F.interpolate(target_full, size=(H_m, W_m),
                                 mode='bilinear', align_corners=False)
    else:
        source_m, target_m = source_full, target_full

    outputs = model(source_m, target_m)
    flow_m = outputs['deformation']  # (1, 2, H_m, W_m) pixel units at model res

    if (H_full, W_full) != (H_m, W_m):
        # Resize the flow tensor and rescale magnitudes so they remain in pixel
        # units of the FULL resolution.
        flow_full = F.interpolate(flow_m, size=(H_full, W_full),
                                  mode='bilinear', align_corners=False)
        scale_y = (H_full - 1) / max(H_m - 1, 1)
        scale_x = (W_full - 1) / max(W_m - 1, 1)
        flow_full = flow_full.clone()
        flow_full[:, 0] *= scale_y
        flow_full[:, 1] *= scale_x
    else:
        flow_full = flow_m

    return flow_full


def propagate_mask_deformation(model, img_zhw, seed_idx, seed_mask,
                               model_size=(256, 256), device='cuda',
                               use_verification=False):
    """
    Propagate mask bidirectionally using deformation field warping.
    For TransMorph, GradICON, and MORPH-LER backends.

    Args:
        model: registration model (TransMorph / GradICON / Morphler backend)
        img_zhw: (Z, H, W) numpy float32 image volume
        seed_idx: int, annotated slice index
        seed_mask: (H, W) numpy int32 mask at seed slice
        model_size: (H_m, W_m) the model's configured input size
        device: torch device
        use_verification: if True, refine each warped mask with the same
            intensity-likelihood + morphology verification module that
            `propagate_mask_sli2vol` uses. Defaults to False so existing
            deformation-backend eval numbers remain unchanged unless
            explicitly opted in via --use_verification.

    Returns:
        pred_zhw: (Z, H, W) numpy int32 predicted masks
    """
    Z, H, W = img_zhw.shape
    pred_zhw = np.zeros((Z, H, W), dtype=np.int32)
    pred_zhw[seed_idx] = seed_mask.copy()

    def warp_one(i_src, i_tgt):
        """Run model on slices (i_src, i_tgt) and warp pred_zhw[i_src] -> i_tgt."""
        source = torch.from_numpy(img_zhw[i_src:i_src + 1][None]).float().to(device)
        target = torch.from_numpy(img_zhw[i_tgt:i_tgt + 1][None]).float().to(device)

        flow_full = _register_pair_with_resize(model, source, target, model_size, device)

        mask_tensor = torch.from_numpy(pred_zhw[i_src:i_src + 1][None]).float().to(device)
        warped_mask = warp_image(mask_tensor, flow_full, mode='nearest',
                                 padding_mode='zeros')
        return warped_mask.squeeze().cpu().numpy().astype(np.int32)

    # Backward propagation (seed -> 0). Maintain a sliding history of
    # predicted masks + source images so verification_module can pull
    # appearance statistics from the most recently accepted slice.
    template = []
    mask_collection = pred_zhw[seed_idx:seed_idx + 1].copy()
    img_collection = img_zhw[seed_idx:seed_idx + 1][:, None, ...].copy()

    for i in range(seed_idx, 0, -1):
        out = warp_one(i, i - 1)

        if use_verification:
            img_next = img_zhw[i - 1:i]
            out, template = verification_module(
                out, mask_collection, img_next, img_collection, template
            )

        pred_zhw[i - 1] = out
        mask_collection = np.concatenate([mask_collection, out[None, ...]], axis=0)
        img_collection = np.concatenate(
            [img_collection, img_zhw[i - 1:i][:, None, ...]], axis=0
        )

        if np.max(out) == 0:
            break

    # Forward propagation (seed -> Z-1). Reset history so the forward
    # chain doesn't inherit appearance stats from slices below the seed.
    template = []
    mask_collection = pred_zhw[seed_idx:seed_idx + 1].copy()
    img_collection = img_zhw[seed_idx:seed_idx + 1][:, None, ...].copy()

    for i in range(seed_idx, Z - 1):
        out = warp_one(i, i + 1)

        if use_verification:
            img_next = img_zhw[i + 1:i + 2]
            out, template = verification_module(
                out, mask_collection, img_next, img_collection, template
            )

        pred_zhw[i + 1] = out
        mask_collection = np.concatenate([mask_collection, out[None, ...]], axis=0)
        img_collection = np.concatenate(
            [img_collection, img_zhw[i + 1:i + 2][:, None, ...]], axis=0
        )

        if np.max(out) == 0:
            break

    return pred_zhw


# ============================================================
# Full evaluation run
# ============================================================
def run_eval(eval_loader, model, backend, out_root,
             use_verification=True, device='cuda', model_size=(256, 256)):
    """
    Run evaluation on all cases in eval_loader.

    Returns:
        summary: dict of per-case results
    """
    os.makedirs(out_root, exist_ok=True)
    plots_dir = os.path.join(out_root, "plots")
    nifti_dir = os.path.join(out_root, "niftis")
    overlay_dir = os.path.join(out_root, "overlay_montages")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(nifti_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    model.eval()
    summary = {}
    # Per-source tracking for aggregated metrics and boxplots
    by_source_dice = {}
    by_source_sd = {}
    by_source_hd = {}
    all_dice = []
    all_sd = []
    all_hd = []

    with torch.no_grad():
        for bidx, batch in enumerate(eval_loader):
            if batch is None:
                continue

            (img_vol, lab_full, lab_seed,
             seed_idx, z_start, z_end, case_id, source) = batch

            # Unwrap
            case_id = case_id[0] if isinstance(case_id, (list, tuple)) else case_id
            source = source[0] if isinstance(source, (list, tuple)) else source
            seed = int(seed_idx.item()) if torch.is_tensor(seed_idx) else int(seed_idx)
            z0 = int(z_start.item()) if torch.is_tensor(z_start) else int(z_start)
            z1 = int(z_end.item()) if torch.is_tensor(z_end) else int(z_end)

            img_zhw = img_vol[0].cpu().numpy().astype(np.float32)
            gt_zhw = lab_full[0].cpu().numpy().astype(np.int32)
            seed_zhw = lab_seed[0].cpu().numpy().astype(np.int32)

            Z = min(img_zhw.shape[0], gt_zhw.shape[0])
            img_zhw = img_zhw[:Z]
            gt_zhw = gt_zhw[:Z]
            seed_zhw = seed_zhw[:Z]
            seed = min(seed, Z - 1)
            z0 = min(z0, Z - 1)
            z1 = min(z1, Z - 1)

            # Propagate
            if backend == 'sli2vol':
                pred_zhw = propagate_mask_sli2vol(
                    model, img_zhw, seed, seed_zhw[seed],
                    use_verification=use_verification, device=device,
                )
            else:
                pred_zhw = propagate_mask_deformation(
                    model, img_zhw, seed, seed_zhw[seed],
                    model_size=model_size, device=device,
                    use_verification=use_verification,
                )

            # Compute slice-wise metrics in organ range
            zs = np.arange(z0, z1 + 1)
            dice_vals = np.array([dice_multiclass_slice(pred_zhw[z], gt_zhw[z]) for z in zs])
            sd_vals = np.array([symmetric_mean_surface_distance(pred_zhw[z], gt_zhw[z]) for z in zs])
            hd_vals = np.array([symmetric_hausdorff(pred_zhw[z], gt_zhw[z]) for z in zs])

            mean_dice = float(np.nanmean(dice_vals))
            mean_sd = float(np.nanmean(sd_vals))
            mean_hd = float(np.nanmean(hd_vals))

            all_dice.append(mean_dice)
            all_sd.append(mean_sd)
            all_hd.append(mean_hd)

            src_key = str(source)
            by_source_dice.setdefault(src_key, []).append(mean_dice)
            by_source_sd.setdefault(src_key, []).append(mean_sd)
            by_source_hd.setdefault(src_key, []).append(mean_hd)

            case_tag = f"{source}_{case_id}"

            # Plots
            plot_dice_curve(zs, dice_vals, seed,
                           os.path.join(plots_dir, f"{case_tag}_dice.png"), case_tag)
            plot_metric_curve(zs, sd_vals, seed, "Surface Distance (px)",
                             f"{case_tag}: Surface Distance",
                             os.path.join(plots_dir, f"{case_tag}_sd.png"))
            plot_metric_curve(zs, hd_vals, seed, "Hausdorff Distance (px)",
                             f"{case_tag}: Hausdorff",
                             os.path.join(plots_dir, f"{case_tag}_hd.png"))

            # NIfTI
            src_out = os.path.join(nifti_dir, str(source))
            os.makedirs(src_out, exist_ok=True)
            save_nifti(gt_zhw, os.path.join(src_out, f"{case_id}_gt.nii.gz"))
            save_nifti(pred_zhw, os.path.join(src_out, f"{case_id}_pred.nii.gz"))
            save_overlap_nifti(gt_zhw, pred_zhw, os.path.join(src_out, f"{case_id}_overlap.nii.gz"))

            # Slice-level overlay montage (9 slices spanning the organ range)
            overlay_src = os.path.join(overlay_dir, str(source))
            os.makedirs(overlay_src, exist_ok=True)
            save_overlay_montage(
                img_zhw=img_zhw,
                gt_zhw=gt_zhw,
                pred_zhw=pred_zhw,
                seed_idx=seed,
                z_start=z0,
                z_end=z1,
                out_path=os.path.join(overlay_src, f"{case_id}_overlay.png"),
                num_slices=9,
                title=f"{case_tag}  dice={mean_dice:.3f}  (green=GT, red=Pred)",
            )

            summary[case_tag] = {
                "source": str(source), "case_id": str(case_id),
                "seed_idx": seed, "z_start": z0, "z_end": z1,
                "mean_dice": mean_dice, "mean_sd_px": mean_sd, "mean_hd_px": mean_hd,
            }
            print(f"[{bidx}] {case_tag} | dice={mean_dice:.4f} | sd={mean_sd:.2f} | hd={mean_hd:.2f}")

    # Boxplots (overall + per source)
    box_dir = os.path.join(out_root, "boxplots")
    os.makedirs(box_dir, exist_ok=True)
    if all_dice:
        boxplot_metrics(all_dice, "Dice", "Dice Distribution (overall)",
                       os.path.join(box_dir, "boxplot_dice.png"))
    if all_sd:
        sd_clean = [x for x in all_sd if np.isfinite(x)]
        if sd_clean:
            boxplot_metrics(sd_clean, "Surface Distance (px)", "SD Distribution (overall)",
                           os.path.join(box_dir, "boxplot_sd.png"))
    if all_hd:
        hd_clean = [x for x in all_hd if np.isfinite(x)]
        if hd_clean:
            boxplot_metrics(hd_clean, "Hausdorff Distance (px)", "HD Distribution (overall)",
                           os.path.join(box_dir, "boxplot_hd.png"))

    if by_source_dice:
        boxplot_by_source(by_source_dice, "Dice", "Dice by Source",
                          os.path.join(box_dir, "boxplot_dice_by_source.png"))
    if by_source_sd:
        boxplot_by_source(by_source_sd, "Surface Distance (px)", "SD by Source",
                          os.path.join(box_dir, "boxplot_sd_by_source.png"))
    if by_source_hd:
        boxplot_by_source(by_source_hd, "Hausdorff Distance (px)", "HD by Source",
                          os.path.join(box_dir, "boxplot_hd_by_source.png"))

    # Aggregated stats per source + overall
    stats_by_source = {}
    for src in sorted(by_source_dice.keys()):
        stats_by_source[src] = {
            'dice': summary_stats(by_source_dice[src]),
            'sd_px': summary_stats(by_source_sd[src]),
            'hd_px': summary_stats(by_source_hd[src]),
        }
    stats_overall = {
        'dice': summary_stats(all_dice),
        'sd_px': summary_stats(all_sd),
        'hd_px': summary_stats(all_hd),
    }

    write_aggregate_stats(
        stats_by_source=stats_by_source,
        stats_overall=stats_overall,
        out_path=os.path.join(out_root, "aggregate_stats.txt"),
    )
    with open(os.path.join(out_root, "aggregate_stats.json"), "w") as f:
        json.dump({'by_source': stats_by_source, 'overall': stats_overall}, f, indent=2)

    # Summary JSON (per-case)
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_root, "eval_manifest.json"), "w") as f:
        json.dump([
            {
                "case_id": v["case_id"],
                "source": v["source"],
                "z_start": v["z_start"],
                "z_end": v["z_end"],
            }
            for v in summary.values()
        ], f)
    # Print overall summary to stdout
    print("\n" + "=" * 60)
    print("AGGREGATE STATS (overall)")
    print("=" * 60)
    for metric, s in stats_overall.items():
        if s['n'] > 0:
            print(f"  {metric:<8s}: mean={s['mean']:.4f} +/- {s['std']:.4f}  "
                  f"median={s['median']:.4f}  (n={s['n']})")
    print("=" * 60)

    return summary


# ============================================================
# Model factory for eval
# ============================================================
def build_eval_model(args, device):
    if args.backend == 'sli2vol':
        use_edge = not args.no_edge_profile
        model = Sli2VolRegistration(
            R=args.R,
            is_training=False,
            use_edge_profile=use_edge,
            edge_radius=args.edge_radius,
            edge_interval=args.edge_interval,
            temperature=args.corr_temperature,
        ).to(device)
    elif args.backend == 'transmorph':
        from models.transmorph_backend import TransMorphRegistration
        model = TransMorphRegistration(
            img_size=(args.img_size, args.img_size),
            config_name=args.transmorph_config,
        ).to(device)
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    return model


# ============================================================
# CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser("Registration evaluation (sli2vol / transmorph)")

    p.add_argument('--backend', choices=['sli2vol', 'transmorph'], default='sli2vol')
    p.add_argument("--ckpt", type=str, required=True)

    # Data
    p.add_argument("--sourceA_root", type=str, required=True)
    p.add_argument("--sourceB_root", type=str, required=True)
    p.add_argument("--sourceC_root", type=str, default=None)
    p.add_argument("--sourceD_root", type=str, default=None)
    p.add_argument("--sourceE_root", type=str, default=None)
    p.add_argument("--sourceF_root", type=str, default=None)

    p.add_argument("--setting", type=str, default="B", choices=["A", "B"])
    p.add_argument("--train_sources", type=str, default="SourceA")
    p.add_argument("--test_sources", type=str, default="SourceB")

    # Sli2Vol-specific
    p.add_argument("--R", type=int, default=6)
    p.add_argument("--no_edge_profile", action="store_true")
    p.add_argument("--edge_radius", type=int, default=3)
    p.add_argument("--edge_interval", type=int, default=1)
    p.add_argument("--corr_temperature", type=float, default=1.0,
                   help="Softmax temperature for correlation attention. "
                        "Must match the value used at training time.")

    # TransMorph-specific
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--transmorph_config", type=str, default="TransMorph")

    # Eval
    p.add_argument("--no_verification", action="store_true",
                   help="Disable the intensity-likelihood + morphology "
                        "verification module. Applies to both backends. "
                        "Verification is ON by default.")
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--run_name", type=str, default="Registration_Eval")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda")

    # Comet ML logging
    add_comet_args(p, default_project="sli2vol-eval")

    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    # Data
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '_reference_sli2vol'))
    from data_creator.pancreas_dataset import build_multi_source_loaders

    source_roots = [("SourceA", args.sourceA_root), ("SourceB", args.sourceB_root)]
    if args.sourceC_root:
        source_roots.append(("SourceC", args.sourceC_root))
    if args.sourceD_root:
        source_roots.append(("SourceD", args.sourceD_root))
    if args.sourceE_root:
        source_roots.append(("SourceE", args.sourceE_root))
    if args.sourceF_root:
        source_roots.append(("SourceF", args.sourceF_root))

    train_sources = [s.strip() for s in args.train_sources.split(",") if s.strip()]
    test_sources = [s.strip() for s in args.test_sources.split(",") if s.strip()]

    _, _, test_loader = build_multi_source_loaders(
        source_roots=source_roots,
        setting=args.setting.upper(),
        train_sources=train_sources if args.setting.upper() == "B" else None,
        test_sources=test_sources if args.setting.upper() == "B" else None,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_cache_rate=0.0,
        test_cache_rate=0.0,
    )

    # Model
    model = build_eval_model(args, device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    # Comet experiment
    experiment = init_comet_experiment(args, run_name=args.run_name, params=vars(args))

    # Run
    summary = run_eval(
        test_loader, model, args.backend, args.out_root,
        use_verification=not args.no_verification,
        device=device,
        model_size=(args.img_size, args.img_size),
    )

    log_summary_stats(experiment, summary, prefix="eval/")
    end_experiment(experiment)
    print(f"\nDone. Outputs at: {args.out_root}")


if __name__ == "__main__":
    main()
