"""
Per-case overlap montage comparison across three models.

For each case present in all three result dirs, builds a single PNG with:
    rows    = models (Sli2Vol-direct, Sli2Vol-edge, TransMorph-LNCC)
    columns = N evenly-spaced slices spanning the organ range (seed included)
    cells   = colorized overlap mask
                  white   = background (TN)
                  red     = GT only       (false negative -- model missed it)
                  blue    = Pred only     (false positive -- model hallucinated)
                  green   = GT and Pred   (true positive  -- correct)

The colorization uses the `*_overlap.nii.gz` volumes already written by
eval_registration.py / eval_direct_match.py (encoding: 0=neither, 1=GT,
2=Pred, 3=both). Slice indices are computed once per case from the first
model's z_start/z_end so all three rows show the same anatomical levels.

Usage:
    python compare_overlap_montages.py \
        --sli2vol_direct_dir   results/sli2vol_direct/<RUN> \
        --sli2vol_edge_dir     results/sli2vol/<RUN>       \
        --transmorph_lncc_dir  results/transmorph/<RUN>    \
        --out_dir              results/comparison_montages/<RUN_TAG> \
        --num_slices           9
"""

import os
import json
import argparse

import numpy as np
import nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from compare_models import organ_of, LIVER_SOURCES, PANCREAS_SOURCES  # noqa: F401


# ============================================================
# Color encoding for overlap labels (matches save_overlap_nifti)
# ============================================================
OVERLAP_CMAP = ListedColormap([
    "#ffffff",   # 0 = TN  (background)
    "#e63946",   # 1 = FN  (GT only)         red
    "#3a86ff",   # 2 = FP  (Pred only)       blue
    "#2a9d8f",   # 3 = TP  (overlap)         green
])
OVERLAP_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], OVERLAP_CMAP.N)
OVERLAP_LEGEND = [
    Patch(facecolor=OVERLAP_CMAP(1), edgecolor="black", label="GT only (FN)"),
    Patch(facecolor=OVERLAP_CMAP(2), edgecolor="black", label="Pred only (FP)"),
    Patch(facecolor=OVERLAP_CMAP(3), edgecolor="black", label="Overlap (TP)"),
]


# ============================================================
# Plot styling
# ============================================================
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 10,
})


# ============================================================
# Helpers
# ============================================================
def load_summary(results_dir):
    path = os.path.join(results_dir, "summary.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing summary.json under {results_dir}")
    with open(path) as f:
        return json.load(f)


def overlap_path(results_dir, source, case_id):
    return os.path.join(results_dir, "niftis", source, f"{case_id}_overlap.nii.gz")


def load_overlap(results_dir, source, case_id):
    p = overlap_path(results_dir, source, case_id)
    if not os.path.exists(p):
        return None
    return nib.load(p).get_fdata().astype(np.int32)


def slice_dice_from_overlap(overlap_z):
    """Dice on a single slice from the overlap encoding."""
    tp = float(np.sum(overlap_z == 3))
    fn = float(np.sum(overlap_z == 1))
    fp = float(np.sum(overlap_z == 2))
    den = 2 * tp + fn + fp
    if den == 0:
        return 1.0  # both empty
    return 2 * tp / den


def select_slices(z_start, z_end, seed, num_slices, Z):
    """Evenly spaced slice indices across [z_start, z_end], seed forced in."""
    z_start = max(0, int(z_start))
    z_end = min(Z - 1, int(z_end))
    if z_end <= z_start:
        return np.array([seed])
    ids = np.linspace(z_start, z_end, num_slices).astype(int)
    if z_start <= seed <= z_end and seed not in ids:
        ids = np.sort(np.unique(np.append(ids, seed)))
    return ids


# ============================================================
# Per-case figure
# ============================================================
def render_case_montage(case_tag, source, case_id, seed_idx,
                        slice_ids, overlap_by_model, model_labels,
                        out_path):
    """
    overlap_by_model: dict { model_label: (Z, H, W) overlap volume }
    """
    n_rows = len(model_labels)
    n_cols = len(slice_ids)

    # Pre-compute per-row mean Dice across the displayed slices so the
    # left-margin labels can show "model name" on top and "Dice=..." below.
    per_row_dice = {}
    for label in model_labels:
        vol = overlap_by_model[label]
        vals = []
        if vol is not None:
            for z in slice_ids:
                if z < vol.shape[0]:
                    vals.append(slice_dice_from_overlap(vol[z]))
        per_row_dice[label] = (float(np.mean(vals)) if vals else None)

    # Slightly shorter rows than cells are wide so the figure is more
    # compact vertically without cropping the image content.
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 1.9, n_rows * 1.7),
        squeeze=False,
    )

    for r, label in enumerate(model_labels):
        vol = overlap_by_model[label]
        for c, z in enumerate(slice_ids):
            ax = axes[r][c]
            if vol is None or z >= vol.shape[0]:
                ax.imshow(np.zeros((10, 10)), cmap="gray")
                ax.text(0.5, 0.5, "missing", transform=ax.transAxes,
                        ha="center", va="center", fontsize=9, color="red")
            else:
                ax.imshow(vol[z], cmap=OVERLAP_CMAP, norm=OVERLAP_NORM,
                          interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            # Top row: column header = z index (seed marked, bolder)
            if r == 0:
                is_seed = (z == seed_idx)
                tag = f"z={z}" + ("  [seed]" if is_seed else "")
                ax.set_title(tag, fontsize=12, fontweight="bold",
                             color="darkred" if is_seed else "black")

    # Make room on the left for the two-line per-row label, then place
    # "Model name" (top) and "Dice=..." (bottom) horizontally and bold.
    fig.subplots_adjust(left=0.10, wspace=0.04, hspace=0.06)
    for r, label in enumerate(model_labels):
        ax = axes[r][0]
        d = per_row_dice[label]
        d_line = f"Dice={d:.3f}" if d is not None else "Dice=N/A"
        bbox = ax.get_position()
        y_center = (bbox.y0 + bbox.y1) / 2
        # Model name on top
        fig.text(0.085, y_center + 0.018, label,
                 ha="right", va="center",
                 fontsize=12, fontweight="bold")
        # Dice below
        fig.text(0.085, y_center - 0.020, d_line,
                 ha="right", va="center",
                 fontsize=11, color="#333333")

    fig.suptitle(
        f"{source} -- {case_id}   (seed z={seed_idx})",
        fontsize=13, fontweight="bold", y=1.005,
    )
    fig.legend(handles=OVERLAP_LEGEND, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=10)

    fig.tight_layout(rect=[0, 0.03, 1, 0.99])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main loop over cases
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(
        "Per-case overlap montage comparison: 3 models stacked as rows."
    )
    p.add_argument("--sli2vol_direct_dir", required=True)
    p.add_argument("--sli2vol_edge_dir", required=True)
    p.add_argument("--transmorph_lncc_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_slices", type=int, default=9,
                   help="Slices per row (evenly spaced across organ range; seed forced in).")
    p.add_argument("--case_ids", type=str, default=None,
                   help="Optional comma-separated list of case_ids to render. "
                        "Default: every case present in all three model dirs.")
    p.add_argument("--organ", choices=["all", "liver", "pancreas"], default="all",
                   help="Restrict rendering to one organ.")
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

    summaries = {label: load_summary(path) for label, path in model_specs}

    # Intersect cases (key = "<source>_<case_id>") across the three models
    common = set(summaries[model_labels[0]].keys())
    for label in model_labels[1:]:
        common &= set(summaries[label].keys())

    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        common = {k for k in common
                  if summaries[model_labels[0]][k]["case_id"] in wanted}

    if not common:
        raise SystemExit("No cases are present in all three result dirs.")

    print(f"{len(common)} cases common to all three models.")

    # Per-case rendering
    rendered = 0
    for case_tag in sorted(common):
        # Use the first model's metadata for source/case/seed (they should match)
        ref = summaries[model_labels[0]][case_tag]
        source = ref["source"]
        case_id = ref["case_id"]
        seed_idx = int(ref["seed_idx"])
        z_start = int(ref["z_start"])
        z_end = int(ref["z_end"])

        organ = organ_of(source)
        if args.organ != "all" and organ != args.organ:
            continue

        # Load overlap vols
        overlap_by_model = {}
        skip_case = False
        for label, path in model_specs:
            vol = load_overlap(path, source, case_id)
            if vol is None:
                print(f"  [skip] {case_tag}: missing overlap nifti for {label}")
                skip_case = True
                break
            overlap_by_model[label] = vol
        if skip_case:
            continue

        # Slice indices from the first model's volume shape
        Z = overlap_by_model[model_labels[0]].shape[0]
        slice_ids = select_slices(z_start, z_end, seed_idx,
                                  args.num_slices, Z)

        # Output path: <out_dir>/<organ>/<case_tag>.png
        organ_dir = os.path.join(args.out_dir, organ or "unknown")
        os.makedirs(organ_dir, exist_ok=True)
        out_path = os.path.join(organ_dir, f"{case_tag}.png")

        render_case_montage(
            case_tag, source, case_id, seed_idx,
            slice_ids, overlap_by_model, model_labels,
            out_path,
        )
        rendered += 1
        print(f"  [{rendered}] {case_tag}  ({organ})  -> {out_path}")

    print(f"\nDone. Rendered {rendered} montages under {args.out_dir}/")


if __name__ == "__main__":
    main()
