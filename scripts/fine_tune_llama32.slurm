#!/bin/bash

#SBATCH --job-name=fine_tune_llama32              # Descriptive name for the job
#SBATCH --gres=gpu:8                   # <-- Request **4 GPUs**
#SBATCH --ntasks=1                     # One task (most GPU jobs are single-task)
#SBATCH --mem=1024G
#SBATCH --cpus-per-task=128              # CPU cores the task can use
#SBATCH --output=logs/%x_%j.out        # Stdout + stderr (%x=job-name, %j=job-ID)



# 2) Make sure Conda initialisation scripts are available
#    (needed on many clusters so that `conda activate` works inside Slurm)
source "$HOME/.bashrc"

# 3) Activate the desired Conda environment
conda activate geochat1                  # <-- replace with your env name

###############################################################################
# Optional: show diagnostic info
###############################################################################
echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi


###############################################################################
# Your job command(s) go below
###############################################################################
#cd ChatEarthNet && python generate_instruction_dataset.py --scenes_json maps_full_data_35_val.json --conv_type simple --batch_size 5
./scripts/fine_tune_llama32.sh

