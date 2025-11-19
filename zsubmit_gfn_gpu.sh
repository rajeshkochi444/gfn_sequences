#!/bin/bash
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -e  # exit on error.
echo "Date:     $(date)"
echo "Hostname: $(hostname)"



module --quiet purge
module --quiet load anaconda/3
conda activate gfn

echo "Starting at "`date`
HYDRA_FULL_ERROR=1 python main.py user=$USER +experiments=dna/pigeon.yaml 
echo "Ending at "`date`
