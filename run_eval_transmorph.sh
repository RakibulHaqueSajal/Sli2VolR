#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
#SBATCH --time=0-23:50:00
#SBATCH --mem=100G
#SBATCH --partition=medvic
#SBATCH --output=log_eval_%J.txt
#SBATCH --job-name=eval_tm_mse

# Activate conda environment
source /uufs/sci.utah.edu/projects/medvic-lab/Rakib/miniconda3/etc/profile.d/conda.sh
conda activate lge_mri_qc_multiclass

cd /uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR

# ============================================================
# Evaluate: TransMorph trained with MSE similarity (Setting B, LP)
# Mirrors run_config.json in the matching checkpoint directory.
# ============================================================
RUN_NAME="transmorph_LP_B_ep350_lr1e4_lncc"

CKPT_ROOT="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/checkpoints/transmorph"
RESULTS_ROOT="/uufs/sci.utah.edu/projects/medvic-lab/Rakib/Sli2VolR/results/transmorph"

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
python eval_registration.py \
  --backend transmorph \
  --transmorph_config TransMorph \
  --img_size 256 \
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
  --run_name "${RUN_NAME}_eval" \
  --num_workers 4 \
  --batch_size 1 \
  --seed 10 \
  --use_comet \
  --comet_project transmorph-eval
