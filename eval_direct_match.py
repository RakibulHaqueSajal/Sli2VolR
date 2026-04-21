"""
Direct-match evaluation script (Sli2Vol-direct relaxed baseline).

Same registration model and weights as the standard Sli2Vol eval, but
replaces stepwise propagation with DIRECT MATCHING:

    For every target slice k:
        register(seed_slice, slice_k)  -> warp(seed_mask) -> mask_k

The seed slice and seed mask are fixed; intermediate slices are never
visited and predictions never depend on previously warped masks. This
removes the compositional chain identified as the structural prior in
the methodology, while keeping the pairwise registration module unchanged.

Usage:
    python eval_direct_match.py \
        --ckpt checkpoints/sli2vol/<RUN>/best_model.pth \
        --sourceA_root <...> --sourceB_root <...> \
        ... (same args as eval_registration.py) \
        --out_root results/sli2vol_direct/<RUN>
"""

import os
import json
import argparse
import numpy as np
import torch

# Reuse helpers from the main eval module so we never diverge on metrics,
# data loading, plotting, or the model factory.
from eval_registration import (
    verification_module,
    dice_multiclass_slice,
    symmetric_hausdorff,
    symmetric_mean_surface_distance,
    build_eval_model,
)
from utils.visualization import (
    plot_dice_curve, plot_metric_curve, save_nifti, save_overlap_nifti,
    boxplot_metrics, boxplot_by_source, summary_stats, write_aggregate_stats,
    save_overlay_montage,
)
from comet_utils import (
    add_comet_args, init_comet_experiment, log_summary_stats, end_experiment,
)


# ============================================================
# Direct-match propagation (Sli2Vol)
# ============================================================
def propagate_mask_sli2vol_direct(model, img_zhw, seed_idx, seed_mask,
                                  use_verification=True, device='cuda'):
    """
    Direct-match mask propagation for the Sli2Vol backend.

    For every slice k != seed_idx, register(seed, k) and warp the ORIGINAL
    seed mask once. No chaining, no compounding error, no dependence on
    previously warped masks.

    Verification (if enabled) compares against the seed slice only, since
    that is the only "previously accepted" reference under direct matching.

    Args:
        model: Sli2VolRegistration in eval mode
        img_zhw: (Z, H, W) numpy float32 image volume
        seed_idx: int, annotated slice index
        seed_mask: (H, W) numpy int32 mask at seed slice
        use_verification: apply verification module against the seed
        device: torch device

    Returns:
        pred_zhw: (Z, H, W) numpy int32 predicted masks
    """
    Z, H, W = img_zhw.shape
    pred_zhw = np.zeros((Z, H, W), dtype=np.int32)
    pred_zhw[seed_idx] = seed_mask.copy()

    img_gpu = torch.from_numpy(img_zhw[None, ...]).float().to(device)  # (1, Z, H, W)

    seed_frame = img_gpu[:, seed_idx:seed_idx + 1]                      # (1, 1, H, W)
    seed_mask_t = (
        torch.from_numpy(seed_mask).unsqueeze(0).unsqueeze(0).float().to(device)
    )                                                                   # (1, 1, H, W)

    # Reference history for verification: under direct matching, the only
    # "trusted" reference is the seed slice itself, so the verification
    # module always compares the candidate to seed appearance statistics.
    seed_mask_collection = pred_zhw[seed_idx:seed_idx + 1].copy()       # (1, H, W)
    seed_img_collection = img_zhw[seed_idx:seed_idx + 1][:, None, ...].copy()  # (1, 1, H, W)
    template = []

    for k in range(Z):
        if k == seed_idx:
            continue

        target_frame = img_gpu[:, k:k + 1]
        warped_mask, _ = model.forward_with_mask(
            seed_frame, target_frame, seed_mask_t
        )
        out = warped_mask.squeeze().cpu().numpy().astype(np.int32)

        if use_verification:
            img_next = img_zhw[k:k + 1]
            out, template = verification_module(
                out, seed_mask_collection, img_next, seed_img_collection, template
            )

        pred_zhw[k] = out
        # Note: we deliberately do NOT append `out` to mask/img collections.
        # Direct matching means each slice is independent of all others
        # except the seed.

    return pred_zhw


# ============================================================
# Eval runner
# ============================================================
def run_eval_direct(eval_loader, model, out_root,
                    use_verification=True, device='cuda'):
    """
    Run direct-match evaluation on all cases in eval_loader.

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

            pred_zhw = propagate_mask_sli2vol_direct(
                model, img_zhw, seed, seed_zhw[seed],
                use_verification=use_verification, device=device,
            )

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

            plot_dice_curve(zs, dice_vals, seed,
                            os.path.join(plots_dir, f"{case_tag}_dice.png"), case_tag)
            plot_metric_curve(zs, sd_vals, seed, "Surface Distance (px)",
                              f"{case_tag}: Surface Distance",
                              os.path.join(plots_dir, f"{case_tag}_sd.png"))
            plot_metric_curve(zs, hd_vals, seed, "Hausdorff Distance (px)",
                              f"{case_tag}: Hausdorff",
                              os.path.join(plots_dir, f"{case_tag}_hd.png"))

            src_out = os.path.join(nifti_dir, str(source))
            os.makedirs(src_out, exist_ok=True)
            save_nifti(gt_zhw, os.path.join(src_out, f"{case_id}_gt.nii.gz"))
            save_nifti(pred_zhw, os.path.join(src_out, f"{case_id}_pred.nii.gz"))
            save_overlap_nifti(gt_zhw, pred_zhw,
                               os.path.join(src_out, f"{case_id}_overlap.nii.gz"))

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
                title=f"{case_tag}  dice={mean_dice:.3f}  (green=GT, red=Pred) [direct]",
            )

            summary[case_tag] = {
                "source": str(source), "case_id": str(case_id),
                "seed_idx": seed, "z_start": z0, "z_end": z1,
                "mean_dice": mean_dice, "mean_sd_px": mean_sd, "mean_hd_px": mean_hd,
                "propagation": "direct",
            }
            print(f"[{bidx}] {case_tag} | dice={mean_dice:.4f} | "
                  f"sd={mean_sd:.2f} | hd={mean_hd:.2f}  [direct]")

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

    print("\n" + "=" * 60)
    print("AGGREGATE STATS (overall, direct-match)")
    print("=" * 60)
    for metric, s in stats_overall.items():
        if s['n'] > 0:
            print(f"  {metric:<8s}: mean={s['mean']:.4f} +/- {s['std']:.4f}  "
                  f"median={s['median']:.4f}  (n={s['n']})")
    print("=" * 60)

    return summary


# ============================================================
# CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(
        "Direct-match registration evaluation (Sli2Vol-direct relaxed baseline)."
    )

    p.add_argument('--backend', choices=['sli2vol'], default='sli2vol',
                   help="Only sli2vol is supported in this script.")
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

    # Sli2Vol model knobs (must match training)
    p.add_argument("--R", type=int, default=6)
    p.add_argument("--no_edge_profile", action="store_true")
    p.add_argument("--edge_radius", type=int, default=3)
    p.add_argument("--edge_interval", type=int, default=1)
    p.add_argument("--corr_temperature", type=float, default=1.0)

    # Carried so build_eval_model from eval_registration is happy.
    # Not used by sli2vol direct matching but required by the shared factory.
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--transmorph_config", type=str, default="TransMorph")

    # Eval
    p.add_argument("--no_verification", action="store_true",
                   help="Disable the intensity-likelihood verification module.")
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--run_name", type=str, default="Sli2Vol_DirectMatch_Eval")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda")

    add_comet_args(p, default_project="sli2vol-eval-direct")

    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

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

    model = build_eval_model(args, device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    experiment = init_comet_experiment(args, run_name=args.run_name, params=vars(args))

    summary = run_eval_direct(
        test_loader, model, args.out_root,
        use_verification=not args.no_verification,
        device=device,
    )

    log_summary_stats(experiment, summary, prefix="eval_direct/")
    end_experiment(experiment)


if __name__ == "__main__":
    main()
