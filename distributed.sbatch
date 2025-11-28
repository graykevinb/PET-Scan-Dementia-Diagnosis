#!/bin/bash
#SBATCH --job-name=multi-node-monai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1     # One task per GPU
#SBATCH --cpus-per-task=4       # Depends on your workload
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=dgx
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j_%t.out

# Load modules or activate conda
source /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate dl
jupyter nbconvert --to script monai_adni_kevin.ipynb

#MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n 1)
# MASTER_ADDR=$(getent ahostsv4 | grep '\.ipmi\.hpc\.msoe\.edu' | grep -v ipmi | awk '{ print $1; exit }')
#MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=^docker,lo
export NCCL_IB_DISABLE=1


srun --ntasks=1 python3 monai_adni_kevin.py
echo "___________________SDJLKFSDJ:FKLSDJ"

netstat -tuln | grep 29500