#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH --time=0-02:00:00
#SBATCH --mem=32G
#SBATCH --partition=general-gpu
#SBATCH --output=log_compare_montage_%J.txt
#SBATCH --job-name=cmp_overlay

# Activate conda environment
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass

cd /uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR

# ============================================================
# Per-case overlap montage comparison across three models.
#
# Builds one PNG per case under:
#   <OUT_DIR>/liver/<source>_<case>.png
#   <OUT_DIR>/pancreas/<source>_<case>.png
#
# Each PNG: 3 rows (one per model) x N columns (slice indices).
# Cell colors: white=TN, red=FN, blue=FP, green=TP.
#
# By default renders every case present in all three result dirs.
# Set --case_ids to restrict (comma-separated case_ids).
# Set --organ to restrict to liver or pancreas only.
# ============================================================

# >>> EDIT THESE PATHS to point at your eval result dirs <<<
SLI2VOL_DIRECT_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/sli2vol_direct/sli2vol_LP_B_ep350_lr1e4_adj_edge"
SLI2VOL_EDGE_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/sli2vol/sli2vol_LP_B_ep350_lr1e4_adj_edge_tau07"
TRANSMORPH_LNCC_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/transmorph/transmorph_LP_B_ep350_lr1e4_lncc"

OUT_DIR="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/comparison_montages/three_way_LP_B"
mkdir -p "$OUT_DIR"

python compare_overlap_montages.py \
  --sli2vol_direct_dir   "$SLI2VOL_DIRECT_DIR" \
  --sli2vol_edge_dir     "$SLI2VOL_EDGE_DIR" \
  --transmorph_lncc_dir  "$TRANSMORPH_LNCC_DIR" \
  --out_dir              "$OUT_DIR" \
  --num_slices           9 \
  --organ                all
