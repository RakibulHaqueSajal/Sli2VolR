#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH --time=0-23:50:00
#SBATCH --mem=100G
#SBATCH --partition=general-gpu
#SBATCH --output=log_train_%J.txt
#SBATCH --job-name=transmorph_train_lncc

# Activate conda environment
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass

cd /uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR

# ============================================================
# TransMorph with LNCC similarity loss (structure-aware).
# LNCC matches local structure, not absolute intensities, so it
# is robust to scanner brightness variation and avoids the
# "intensity overfitting" failure mode.
# ============================================================
RUN_NAME="transmorph_LP_B_ep350_lr1e4_lncc"

CKPT_ROOT="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/checkpoints/transmorph"
SAVE_DIR="${CKPT_ROOT}/${RUN_NAME}"
mkdir -p "$CKPT_ROOT"

# ---- Data roots ----
SA=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/Chaos
SB=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/SLiver07
SC=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/DecathLiver/Decatholon_Train
SD=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Liver/DecathLiver/Deactholon_Test
SE=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Pancreas/CT-Pancreas
SF=/uufs/sci.utah.edu/scratch/Rakib_data/3D-Segmentation/Pancreas/DecathPancreas

python train_registration.py \
  --backend transmorph \
  --transmorph_config TransMorph \
  --img_size 256 \
  --lambda_transmorph_reg 0.01 \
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
  --batch_size 8 \
  --num_workers 4 \
  --max_epochs 350 \
  --lr 1e-4 \
  --step_size 50 \
  --gamma 0.5 \
  --similarity_loss lncc \
  --slice_interval 1 \
  --val_every 1 \
  --early_stop \
  --patience 50 \
  --min_delta 1e-4 \
  --use_comet \
  --comet_project transmorph \
  --comet_tags lncc,liver_pancreas,setting_B
