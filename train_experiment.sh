#!/bin/bash
#SBATCH --job-name=MNF_SR_single
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -p radiology,a100_short,a100_long
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=joblogs/MNF_SR_single_%A.out

module load miniconda3/gpu/4.9.2 gcc12/12.2.0
conda activate envNA
cd ~/labspace/MNF_SR_hydra
python src/train.py experiment=$EXP > "joblogs/$EXP _$SLURM_JOB_ID.log"
