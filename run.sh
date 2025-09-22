#!/bin/bash

#SBATCH --account=normal
#SBATCH --partition=scavenger_8h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=14
#SBATCH --mem=512G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

source ~/.bashrc
source activate /scratch/sam2u17/finlay/env/data-extraction

##########################################
## Run Multi-Node Distributed Processes ##
##########################################

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$(($SLURM_JOB_ID % 10000 + 10000))
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / SLURM_GPUS_ON_NODE))
export NO_ALBUMENTATIONS_UPDATE=1

torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE \
         --nnodes=$SLURM_NNODES \
         --rdzv_id=$SLURM_JOB_ID \
         --rdzv_backend=c10d \
         --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
         main.py