#!/bin/bash
#SBATCH --job-name=train_bc
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --gres=shard:5


# Run the command (will be replaced by actual command in the script)
$1 