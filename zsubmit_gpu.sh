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
#module --quiet load anaconda/3

#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib
source /network/scratch/r/rajesh.raju/miniforge3/etc/profile.d/conda.sh
conda activate light-new

echo "Starting Pretraing at "`date`
srun python -u  train.py > result_train.out
echo "Ending Pretraing at "`date`

