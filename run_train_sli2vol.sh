#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH --time=0-23:50:00
#SBATCH --mem=100G
#SBATCH --partition=general-gpu
#SBATCH --nodelist=spartacus-13
#SBATCH --output=log_train_%J.txt
#SBATCH --job-name=sli2vol_train

# Activate conda environment
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass

cd /uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR

# ============================================================
# Sli2Vol-edge: correspondence-based registration with edge-profile
# features (48 neighbor-difference channels) and sharpened correlation
# attention (corr_temperature=0.7).
# ============================================================
RUN_NAME="sli2vol_LP_B_ep350_lr1e4_adj_edge_tau07"

CKPT_ROOT="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/checkpoints/sli2vol"
SAVE_DIR="${CKPT_ROOT}/${RUN_NAME}"
mkdir -p "$CKPT_ROOT"

# ---- Data roots ----
SA=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/Chaos
SB=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/SLiver07
SC=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/DecathLiver/Decatholon_Train
SD=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/DecathLiver/Deactholon_Test
SE=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Pancreas/CT-Pancreas
SF=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Pancreas/DecathPancreas

# ---- Liver + Pancreas Setting B ----
# Train on: SourceA (Chaos), SourceD (DecathLiver Test), SourceE (CT-Pancreas)
# Test on:  SourceB (SLiver07), SourceD (DecathLiver Test), SourceF (DecathPancreas)
python train_registration.py \
  --backend sli2vol \
  --sourceA_root "$SA" \
  --sourceB_root "$SB" \
  --sourceC_root "$SC" \
  --sourceD_root "$SD" \
  --sourceE_root "$SE" \
  --sourceF_root "$SF" \
  --setting B \
  --train_sources SourceA,SourceD,SourceE \
  --test_sources SourceB,SourceD,SourceF \
  --save_dir "$SAVE_DIR" \
  --run_name "$RUN_NAME" \
  --batch_size 16 \
  --num_workers 4 \
  --max_epochs 350 \
  --lr 1e-4 \
  --step_size 2 \
  --gamma 0.5 \
  --similarity_loss smooth_l1 \
  --slice_interval 1 \
  --R 6 \
  --corr_temperature 0.7 \
  --val_every 1 \
  --early_stop \
  --patience 50 \
  --min_delta 1e-4 \
  --use_comet \
  --comet_project sli2vol \
  --comet_tags edge_profile,liver_pancreas,setting_B,tau0.7
