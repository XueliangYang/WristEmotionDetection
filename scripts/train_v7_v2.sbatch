#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=09:00:00
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --account=pr_199_general
#SBATCH --output=/scratch/xy2593/Logs/WristEmotionDetection/%j.out
#SBATCH --error=/scratch/xy2593/Logs/WristEmotionDetection/%j.err
#SBATCH --job-name=WristEmotion_train_v7_5fold

module purge

export MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=12
export NUMEXPR_NUM_THREADS=12
export OMP_NUM_THREADS=12

PROJECT_DIR=/scratch/xy2593/projects/WristEmotionDetection_GithubPackage
LOG_DIR=/scratch/xy2593/Logs/WristEmotionDetection

mkdir -p ${LOG_DIR}

singularity exec --nv \
            --overlay /scratch/xy2593/pytorch-example/my_pytorch.ext3:rw \
            /scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
            /bin/bash -lc "set -e; source /ext3/env.sh; \
                cd ${PROJECT_DIR}/scripts; \
                export OMP_NUM_THREADS=12; \
                python -u train_v7_v2.py"
