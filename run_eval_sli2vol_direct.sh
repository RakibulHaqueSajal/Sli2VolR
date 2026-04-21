#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH --time=0-23:50:00
#SBATCH --mem=100G
#SBATCH --partition=general-gpu
#SBATCH --nodelist=spartacus-12
#SBATCH --output=log_eval_direct_%J.txt
#SBATCH --job-name=eval_direct_tau07

# Activate conda environment
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass

cd /uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR

# ============================================================
# Direct-match (weakened propagation) evaluation: Sli2Vol baseline.
# Same checkpoint, same data, same metrics as run_eval_sli2vol.sh,
# but every slice is registered DIRECTLY against the seed slice
# instead of being chained through neighbors.
# ============================================================
RUN_NAME="sli2vol_LP_B_ep350_lr1e4_adj_edge"

CKPT_ROOT="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/checkpoints/sli2vol"
RESULTS_ROOT="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/sli2vol_direct"

CKPT="${CKPT_ROOT}/${RUN_NAME}/best_model.pth"
OUT_DIR="${RESULTS_ROOT}/${RUN_NAME}"
mkdir -p "$OUT_DIR"

# ---- Data roots ----
SA=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/Chaos
SB=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/SLiver07
SC=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/DecathLiver/Decatholon_Train
SD=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/DecathLiver/Deactholon_Test
SE=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Pancreas/CT-Pancreas
SF=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Pancreas/DecathPancreas

# ---- Liver + Pancreas Setting B: Evaluate ----
# Test on: SourceB (SLiver07), SourceD (DecathLiver Test), SourceF (DecathPancreas)
python eval_direct_match.py \
  --backend sli2vol \
  --ckpt "$CKPT" \
  --sourceA_root "$SA" \
  --sourceB_root "$SB" \
  --sourceC_root "$SC" \
  --sourceD_root "$SD" \
  --sourceE_root "$SE" \
  --sourceF_root "$SF" \
  --setting B \
  --train_sources SourceA,SourceD,SourceE \
  --test_sources SourceB,SourceD,SourceF \
  --out_root "$OUT_DIR" \
  --run_name "${RUN_NAME}_eval_direct" \
  --R 6 \
  --edge_radius 3 \
  --edge_interval 1 \
  --corr_temperature 0.7 \
  --img_size 256 \
  --num_workers 4 \
  --batch_size 16 \
  --seed 10 \
  --use_comet \
  --comet_project sli2vol-eval-direct
