#!/bin/bash
#SBATCH --partition=long                           # Ask for unkillable job
#SBATCH --ntasks=1                                # Ask for 2 CPUs
#SBATCH --mem=48G                                        # Ask for 10 GB of RAM
#SBATCH --time=24:00:00                                   # The job will run for 3 hours

set -e  # exit on error.
echo "Date:     $(date)"
echo "Hostname: $(hostname)"

module --quiet purge
#module --quiet load anaconda/3

#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib

#conda activate light-new
#source activate gflownet-dev

source ~/scratch/.virtualenvs/gfn_dna_py3.10_cu11.8_torch2.0.1/bin/activate
echo "Starting at "`date`
HYDRA_FULL_ERROR=1 python main.py user=$USER +experiments=dna/parrot 
echo "Ending at "`date`
