#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --open-mode=append
#SBATCH --time=0-02:00:00
#SBATCH --mem=32G
#SBATCH --partition=general-gpu
#SBATCH --output=log_compare_%J.txt
#SBATCH --job-name=compare3

# Activate conda environment
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass

cd /uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR

# ============================================================
# Three-way comparison:
#   1. Sli2Vol-direct      (relaxed direct-match baseline)
#   2. Sli2Vol-edge        (correspondence-based stepwise propagation)
#   3. TransMorph-LNCC     (deformation-based stepwise propagation)
#
# Reads each model's per-case summary.json + NIfTI predictions, recomputes
# slice-wise metrics, and writes:
#   <OUT_DIR>/boxplots/{boxplot_<organ>_<metric>.png, panel_boxplot_<organ>.png}
#   <OUT_DIR>/degradation/{degradation_<organ>_<metric>.png, panel_degradation_<organ>.png}
#   <OUT_DIR>/aggregate_compare.{txt,json}
# ============================================================

# >>> EDIT THESE THREE PATHS to point at your eval result dirs <<<
SLI2VOL_DIRECT_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/sli2vol_direct/sli2vol_LP_B_ep350_lr1e4_adj_edge"
SLI2VOL_EDGE_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/sli2vol/sli2vol_LP_B_ep350_lr1e4_adj_edge_tau07"
TRANSMORPH_LNCC_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/transmorph/transmorph_LP_B_ep350_lr1e4_lncc"

OUT_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/comparison/three_way_LP_B"
mkdir -p "$OUT_DIR"

python compare_models.py \
  --sli2vol_direct_dir   "$SLI2VOL_DIRECT_DIR" \
  --sli2vol_edge_dir     "$SLI2VOL_EDGE_DIR" \
  --transmorph_lncc_dir  "$TRANSMORPH_LNCC_DIR" \
  --out_dir              "$OUT_DIR" \
  --max_dist             80
