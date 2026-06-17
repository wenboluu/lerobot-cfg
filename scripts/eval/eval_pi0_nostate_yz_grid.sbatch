#!/bin/bash
#SBATCH --job-name=pi0-nostate-yz-grid
#SBATCH --output=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.out
#SBATCH --error=/scratch/wl2707/research/robotics/lerobot/outputs/logs/%x_%j.err
#SBATCH --time=1:00:00
#SBATCH --account=torch_pr_1002_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mail-user=wl2707@nyu.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G

# Run the Option-A yz placement sweep (5 dy × 5 dz = 25 cells, 1 ep each)
# against the pi0 no-state continue-FT ckpt, with the no-state-patched
# modeling_pi0.py on PYTHONPATH so the server runs the right policy.
# Writes raw videos, per-cell labeled videos, and a 5x5 contact sheet.
source ~/.bashrc
mamba activate lerobot

chmod +x /scratch/wl2707/research/robotics/lerobot/scripts/eval/_sp_optA_yz_pi0_nostate.sh
exec bash /scratch/wl2707/research/robotics/lerobot/scripts/eval/_sp_optA_yz_pi0_nostate.sh
