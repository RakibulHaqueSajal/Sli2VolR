"""
Three-way comparison: Sli2Vol-direct vs Sli2Vol-edge (stepwise) vs TransMorph-LNCC.

Reads per-case `summary.json` and the per-case `niftis/<source>/<case>_pred.nii.gz`
+ `_gt.nii.gz` written by `eval_registration.py` / `eval_direct_match.py`,
recomputes slice-wise Dice / Surface Distance / Hausdorff distance from the
NIfTI volumes, classifies each case as liver or pancreas by source, and
produces:

  Boxplots (case-level mean per metric):
    boxplot_<organ>_<metric>.png         (one box per model)
    panel_boxplot_<organ>.png            (3 metrics in one figure)

  Degradation curves (mean +/- IQR vs absolute distance from seed slice):
    degradation_<organ>_<metric>.png     (one line per model)
    panel_degradation_<organ>.png        (3 metrics in one figure)

  Aggregate text/JSON:
    aggregate_compare.txt
    aggregate_compare.json

Usage:
    python compare_models.py \
        --sli2vol_direct_dir   results/sli2vol_direct/<RUN> \
        --sli2vol_edge_dir     results/sli2vol/<RUN>       \
        --transmorph_lncc_dir  results/transmorph/<RUN>    \
        --out_dir              results/comparison/<RUN_TAG>
"""

import os
import json
import argparse
from collections import defaultdict

import numpy as np
import nibabel as nib
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from eval_registration import (
    dice_multiclass_slice,
    symmetric_hausdorff,
    symmetric_mean_surface_distance,
)


# ============================================================
# Data classification
# ============================================================
LIVER_SOURCES = {"SourceA", "SourceB", "SourceC", "SourceD"}
PANCREAS_SOURCES = {"SourceE", "SourceF"}


def organ_of(source):
    if source in LIVER_SOURCES:
        return "liver"
    if source in PANCREAS_SOURCES:
        return "pancreas"
    return None


# ============================================================
# Plot styling (consistent across figures)
# ============================================================
MODEL_COLORS = {
    "Sli2Vol-direct":     "#4C72B0",   # blue
    "Sli2Vol-edge":       "#DD8452",   # orange
    "TransMorph-LNCC":    "#55A868",   # green
}
METRIC_LABELS = {
    "dice": "Dice",
    "sd": "Surface Distance (px)",
    "hd": "Hausdorff Distance (px)",
}
METRIC_DIRECTIONS = {
    "dice": "higher is better",
    "sd": "lower is better",
    "hd": "lower is better",
}

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "legend.fontsize": 10,
})


# ============================================================
# Loading: per-case + per-slice metrics from one model's results dir
# ============================================================
def _load_volume(path):
    """Load NIfTI as numpy (Z, H, W) int32. Returns None if missing."""
    if not os.path.exists(path):
        return None
    arr = nib.load(path).get_fdata().astype(np.int32)
    return arr


def _per_slice_metrics(pred_zhw, gt_zhw, z_start, z_end):
    """Compute slice-wise dice / sd / hd over [z_start, z_end] inclusive."""
    Z = min(pred_zhw.shape[0], gt_zhw.shape[0])
    z_end = min(z_end, Z - 1)
    z_start = min(z_start, Z - 1)
    zs = np.arange(z_start, z_end + 1)

    dice = np.array([dice_multiclass_slice(pred_zhw[z], gt_zhw[z]) for z in zs])
    sd = np.array([symmetric_mean_surface_distance(pred_zhw[z], gt_zhw[z]) for z in zs])
    hd = np.array([symmetric_hausdorff(pred_zhw[z], gt_zhw[z]) for z in zs])
    return zs, dice, sd, hd


def collect_model_data(results_dir, model_label, verbose=True):
    """
    Returns:
        per_case: list of dicts with case-level mean metrics + organ
        per_slice: list of dicts with slice-wise arrays + organ + seed_idx
    """
    summary_path = os.path.join(results_dir, "summary.json")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"No summary.json under {results_dir}")

    with open(summary_path) as f:
        summary = json.load(f)

    per_case = []
    per_slice = []

    for case_tag, info in summary.items():
        source = info["source"]
        case_id = info["case_id"]
        seed_idx = int(info["seed_idx"])
        z_start = int(info["z_start"])
        z_end = int(info["z_end"])

        organ = organ_of(source)
        if organ is None:
            if verbose:
                print(f"  [skip] {case_tag}: source={source} not mapped to liver/pancreas")
            continue

        nifti_dir = os.path.join(results_dir, "niftis", source)
        pred = _load_volume(os.path.join(nifti_dir, f"{case_id}_pred.nii.gz"))
        gt = _load_volume(os.path.join(nifti_dir, f"{case_id}_gt.nii.gz"))
        if pred is None or gt is None:
            if verbose:
                print(f"  [skip] {case_tag}: NIfTI missing under {nifti_dir}")
            continue

        zs, dice_z, sd_z, hd_z = _per_slice_metrics(pred, gt, z_start, z_end)

        per_case.append({
            "model": model_label,
            "organ": organ,
            "source": source,
            "case_id": case_id,
            "mean_dice": float(np.nanmean(dice_z)),
            "mean_sd": float(np.nanmean(sd_z)),
            "mean_hd": float(np.nanmean(hd_z)),
        })

        per_slice.append({
            "model": model_label,
            "organ": organ,
            "source": source,
            "case_id": case_id,
            "seed_idx": seed_idx,
            "zs": zs,
            "dice": dice_z,
            "sd": sd_z,
            "hd": hd_z,
        })

    if verbose:
        print(f"  [{model_label}] {len(per_case)} cases loaded "
              f"({sum(1 for c in per_case if c['organ'] == 'liver')} liver, "
              f"{sum(1 for c in per_case if c['organ'] == 'pancreas')} pancreas)")
    return per_case, per_slice


# ============================================================
# Boxplots
# ============================================================
def _boxplot(ax, values_by_model, metric, title=None, hide_xticklabels=False):
    labels = list(values_by_model.keys())
    data = [values_by_model[m] for m in labels]

    bp = ax.boxplot(
        data,
        labels=labels,
        showfliers=True,
        patch_artist=True,
        widths=0.6,
        medianprops=dict(color="black", linewidth=1.6),
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
    )
    for patch, lbl in zip(bp["boxes"], labels):
        patch.set_facecolor(MODEL_COLORS.get(lbl, "#888"))
        patch.set_edgecolor("black")
        patch.set_alpha(0.85)

    # Scatter individual points lightly for context
    for i, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue
        x = np.random.normal(i, 0.05, size=len(vals))
        ax.scatter(x, vals, s=10, color="black", alpha=0.35, zorder=3)

    ax.set_ylabel(METRIC_LABELS[metric], fontweight="bold", fontsize=12)
    if title is not None:
        ax.set_title(f"{title}  ({METRIC_DIRECTIONS[metric]})",
                     fontweight="bold", fontsize=12)
    if hide_xticklabels:
        ax.set_xticklabels([])
    else:
        for tick in ax.get_xticklabels():
            tick.set_fontweight("bold")
    if metric == "dice":
        ax.set_ylim(-0.02, 1.02)


def make_boxplots(per_case_all, out_dir):
    """One PNG per (organ, metric) plus a combined panel per organ."""
    organs = ["liver", "pancreas"]
    metrics = ["dice", "sd", "hd"]
    metric_keys = {"dice": "mean_dice", "sd": "mean_sd", "hd": "mean_hd"}

    # Per-(organ, model) lists
    grouped = defaultdict(lambda: defaultdict(list))  # grouped[organ][model] = [values]
    for c in per_case_all:
        grouped[c["organ"]]  # touch
    for c in per_case_all:
        for m in metrics:
            grouped[(c["organ"], m)].setdefault(c["model"], []).append(c[metric_keys[m]])

    box_dir = os.path.join(out_dir, "boxplots")
    os.makedirs(box_dir, exist_ok=True)

    # Individual figures
    for organ in organs:
        for metric in metrics:
            values_by_model = grouped.get((organ, metric), {})
            values_by_model = {
                k: [v for v in vals if np.isfinite(v)]
                for k, vals in values_by_model.items()
            }
            if not any(values_by_model.values()):
                continue
            fig, ax = plt.subplots(figsize=(6, 5))
            _boxplot(ax, values_by_model, metric,
                     title=f"{organ.capitalize()}  --  {METRIC_LABELS[metric]}")
            fig.tight_layout()
            fig.savefig(os.path.join(box_dir, f"boxplot_{organ}_{metric}.png"))
            plt.close(fig)

    # Panel figure per organ (3 subplots, shared bottom x-tick labels).
    # Compact layout: only the bottom row of x-ticks is shown; each subplot
    # title carries the metric, and a single bold suptitle gives the organ.
    for organ in organs:
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6))
        for ax, metric in zip(axes, metrics):
            values_by_model = grouped.get((organ, metric), {})
            values_by_model = {
                k: [v for v in vals if np.isfinite(v)]
                for k, vals in values_by_model.items()
            }
            if not any(values_by_model.values()):
                ax.set_title(f"{METRIC_LABELS[metric]} (no data)",
                             fontweight="bold", fontsize=12)
                ax.set_xticks([])
                continue
            _boxplot(ax, values_by_model, metric,
                     title=METRIC_LABELS[metric])
        fig.suptitle(f"{organ.capitalize()} -- Case-level Comparison",
                     fontsize=14, fontweight="bold", y=1.00)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(os.path.join(box_dir, f"panel_boxplot_{organ}.png"),
                    bbox_inches="tight")
        plt.close(fig)


# ============================================================
# Degradation curves (mean +/- IQR vs |distance from seed|)
# ============================================================
def _aggregate_by_distance(per_slice_records, model_label, organ, metric, max_dist=80):
    """
    Pool slice-level metric values across cases at each absolute distance d
    from the seed slice. Returns:
        ds:      array of distances actually present
        means:   per-distance mean
        q25:     per-distance 25th percentile
        q75:     per-distance 75th percentile
        ns:      per-distance number of cases contributing
    """
    bucket = defaultdict(list)  # distance -> list of metric values

    for rec in per_slice_records:
        if rec["model"] != model_label or rec["organ"] != organ:
            continue
        seed = rec["seed_idx"]
        zs = rec["zs"]
        vals = rec[metric]
        d_arr = np.abs(zs - seed)
        for d, v in zip(d_arr, vals):
            if not np.isfinite(v):
                continue
            if d > max_dist:
                continue
            bucket[int(d)].append(float(v))

    if not bucket:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    ds = np.array(sorted(bucket.keys()))
    means = np.array([np.mean(bucket[d]) for d in ds])
    q25 = np.array([np.percentile(bucket[d], 25) for d in ds])
    q75 = np.array([np.percentile(bucket[d], 75) for d in ds])
    ns = np.array([len(bucket[d]) for d in ds])
    return ds, means, q25, q75, ns


def _degradation_subplot(ax, per_slice_records, organ, metric, model_labels,
                         max_dist=80, min_n=3, show_legend=True,
                         panel_title=None):
    plotted_handles = []
    for label in model_labels:
        ds, means, q25, q75, ns = _aggregate_by_distance(
            per_slice_records, label, organ, metric, max_dist=max_dist
        )
        if len(ds) == 0:
            continue
        keep = ns >= min_n
        if not keep.any():
            continue
        ds_k = ds[keep]
        means_k = means[keep]
        q25_k = q25[keep]
        q75_k = q75[keep]

        color = MODEL_COLORS.get(label, "#888")
        line, = ax.plot(ds_k, means_k, color=color, linewidth=2.2, label=label)
        ax.fill_between(ds_k, q25_k, q75_k, color=color, alpha=0.18, linewidth=0)
        plotted_handles.append(line)

    ax.set_xlabel("|slice distance from seed|", fontweight="bold", fontsize=12)
    ax.set_ylabel(METRIC_LABELS[metric], fontweight="bold", fontsize=12)
    title = panel_title if panel_title is not None else (
        f"{organ.capitalize()} -- {METRIC_LABELS[metric]}  "
        f"({METRIC_DIRECTIONS[metric]})"
    )
    ax.set_title(title, fontweight="bold", fontsize=12)
    if show_legend and plotted_handles:
        ax.legend(loc="best")
    if metric == "dice":
        ax.set_ylim(-0.02, 1.02)
    return plotted_handles


def make_degradation_curves(per_slice_all, out_dir, model_labels, max_dist=80):
    organs = ["liver", "pancreas"]
    metrics = ["dice", "sd", "hd"]

    deg_dir = os.path.join(out_dir, "degradation")
    os.makedirs(deg_dir, exist_ok=True)

    # Individual figures (legend kept on each since they stand alone)
    for organ in organs:
        for metric in metrics:
            fig, ax = plt.subplots(figsize=(7.5, 5))
            _degradation_subplot(ax, per_slice_all, organ, metric, model_labels,
                                 max_dist=max_dist, show_legend=True)
            fig.tight_layout()
            fig.savefig(os.path.join(deg_dir, f"degradation_{organ}_{metric}.png"))
            plt.close(fig)

    # Panel figure per organ: one shared legend at the bottom of the figure,
    # bolder axis titles, more compact layout.
    for organ in organs:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        all_handles = []
        for ax, metric in zip(axes, metrics):
            handles = _degradation_subplot(
                ax, per_slice_all, organ, metric, model_labels,
                max_dist=max_dist, show_legend=False,
                panel_title=f"{METRIC_LABELS[metric]}  ({METRIC_DIRECTIONS[metric]})",
            )
            if handles and not all_handles:
                all_handles = handles  # only need one set for the shared legend

        fig.suptitle(
            f"{organ.capitalize()} -- Degradation vs. Distance from Seed",
            fontsize=14, fontweight="bold", y=1.00,
        )
        if all_handles:
            fig.legend(
                handles=all_handles,
                loc="lower center",
                ncol=len(all_handles),
                bbox_to_anchor=(0.5, -0.04),
                frameon=False,
                fontsize=11,
            )
        fig.tight_layout(rect=[0, 0.04, 1, 0.97])
        fig.savefig(os.path.join(deg_dir, f"panel_degradation_{organ}.png"),
                    bbox_inches="tight")
        plt.close(fig)


# ============================================================
# Aggregate stats (text + JSON)
# ============================================================
def _stats(vals):
    arr = np.array([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def write_aggregate(per_case_all, out_dir, model_labels):
    organs = ["liver", "pancreas"]
    metric_keys = {"dice": "mean_dice", "sd": "mean_sd", "hd": "mean_hd"}

    out_json = {}
    out_lines = []
    for organ in organs:
        out_json[organ] = {}
        out_lines.append(f"\n=== {organ.upper()} ===")
        for label in model_labels:
            out_json[organ][label] = {}
            out_lines.append(f"  -- {label} --")
            cases = [c for c in per_case_all if c["organ"] == organ and c["model"] == label]
            for metric, key in metric_keys.items():
                vals = [c[key] for c in cases]
                s = _stats(vals)
                out_json[organ][label][metric] = s
                out_lines.append(
                    f"    {metric:>5s}: n={s['n']:3d}  "
                    f"mean={s['mean']:.4f}+/-{s['std']:.4f}  "
                    f"median={s['median']:.4f}  "
                    f"IQR=[{s['q25']:.4f},{s['q75']:.4f}]"
                )

    txt_path = os.path.join(out_dir, "aggregate_compare.txt")
    json_path = os.path.join(out_dir, "aggregate_compare.json")
    with open(txt_path, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)

    print("\n".join(out_lines))


# ============================================================
# Main
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(
        "Three-way comparison: Sli2Vol-direct vs Sli2Vol-edge vs TransMorph-LNCC."
    )
    p.add_argument("--sli2vol_direct_dir", required=True,
                   help="Path to results dir for Sli2Vol direct-match eval.")
    p.add_argument("--sli2vol_edge_dir", required=True,
                   help="Path to results dir for Sli2Vol stepwise (with edge) eval.")
    p.add_argument("--transmorph_lncc_dir", required=True,
                   help="Path to results dir for TransMorph-LNCC stepwise eval.")
    p.add_argument("--out_dir", required=True,
                   help="Where to write boxplots, degradation curves, aggregate stats.")
    p.add_argument("--max_dist", type=int, default=80,
                   help="Max |distance from seed| to display on degradation curves.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model_specs = [
        ("Sli2Vol-direct", args.sli2vol_direct_dir),
        ("Sli2Vol-edge", args.sli2vol_edge_dir),
        ("TransMorph-LNCC", args.transmorph_lncc_dir),
    ]
    model_labels = [m[0] for m in model_specs]

    per_case_all = []
    per_slice_all = []
    print("Loading model results...")
    for label, path in model_specs:
        print(f"  - {label}: {path}")
        cases, slices = collect_model_data(path, label)
        per_case_all.extend(cases)
        per_slice_all.extend(slices)

    if not per_case_all:
        raise SystemExit("No cases loaded from any model. Check the result dir paths.")

    print("\nWriting boxplots...")
    make_boxplots(per_case_all, args.out_dir)

    print("Writing degradation curves...")
    make_degradation_curves(per_slice_all, args.out_dir, model_labels,
                            max_dist=args.max_dist)

    print("\nAggregate stats:")
    write_aggregate(per_case_all, args.out_dir, model_labels)

    print(f"\nDone. Output written to: {args.out_dir}")


if __name__ == "__main__":
    main()
