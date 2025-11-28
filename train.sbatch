#!/bin/bash
#SBATCH --job-name=monai_kade_multi
#SBATCH --partition=dgx
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:v100:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=logs/monai_kade_%j.out
#SBATCH --error=logs/monai_kade_%j.err

echo "Starting job on $(hostname) at $(date)"
echo "Job ID: $SLURM_JOB_ID"

# No need to "source activate" — skip it because it's missing on compute nodes

# Set master address for multi-node communication
export MASTER_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

# Set NCCL environment variables (best practices for DDP over Ethernet)
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=^docker,lo
export NCCL_IB_DISABLE=1

# Correct way: call the conda environment's python directly
srun /data/csc4611/conda-csc4611/bin/python /home/swensonk/bardunias-team-13/monai_kade.py

echo "Job complete at $(date)"
