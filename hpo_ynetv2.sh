#!/bin/bash
#SBATCH --job-name=YNet_HPO
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -p radiology
#SBATCH --gres=gpu:0
#SBATCH --time=48:00:00
#SBATCH --output=joblogs/ynet_hpo_%A.out

# Initialize environment using the same setup as in HPO config
module load miniconda3/gpu/4.9.2 gcc12/12.2.0
source /gpfs/home/demouh01/.conda/envs/envNA/etc/profile.d/conda.sh
conda activate envNA

cd ~/labspace/MNF_SR_hydra
export PYTHONPATH=/gpfs/home/demouh01/labspace
export PROJECT_ROOT=/gpfs/home/demouh01/labspace/MNF_SR_hydra

# Run hyperparameter optimization using the corrected command format
# Starting with Y-Net + Attention Gates HPO

# python src/train.py hparams_search=ynet_attention_optuna
# python src/train.py hparams_search=ynet_rrdb_optuna
python src/train.py hparams_search=ynet_attention_rrdb_optuna