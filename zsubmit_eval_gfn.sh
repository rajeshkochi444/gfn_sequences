#!/bin/bash
#SBATCH --partition=long                           # Ask for unkillable job
#SBATCH --ntasks=1                                # Ask for 2 CPUs
#SBATCH --mem=160G                                        # Ask for 10 GB of RAM
#SBATCH --time=24:00:00                                   # The job will run for 3 hours

set -e  # exit on error.
echo "Date:     $(date)"
echo "Hostname: $(hostname)"

module --quiet purge
module --quiet load anaconda/3
#conda activate gfn
conda activate gfn_torch2.51cuda118

echo "Starting at "`date`
#python eval.py --run_path /network/scratch/r/rajesh.raju/logs/gflownet/debug/dna/2025-11-07_12-50-48/  --n_samples 1000
#python scripts/eval_gflownet.py --run_path /network/scratch/r/rajesh.raju/logs/gflownet/debug/dna/2025-11-07_12-50-48/  --n_samples 1000
python scripts/eval_gflownet.py \
  --run_path /network/scratch/r/rajesh.raju/logs/gflownet/debug/dna/2025-11-07_12-50-48/ \
  --output_dir ./eval_runs/run1 \
  --n_samples 1000 \
  --sampling_batch_size 100 \
  --device cuda

echo "Ending at "`date`
