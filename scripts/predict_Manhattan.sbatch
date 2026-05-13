#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --account=pr_199_general
#SBATCH --output=/scratch/xy2593/Logs/WristEmotionDetection/%j.out
#SBATCH --error=/scratch/xy2593/Logs/WristEmotionDetection/%j.err
#SBATCH --job-name=WristEmotion_v7_predict_Manhattan

module purge

export MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=12
export NUMEXPR_NUM_THREADS=12
export OMP_NUM_THREADS=12

PROJECT_DIR=/scratch/xy2593/projects/WristEmotionDetection_GithubPackage
PARTICIPANTS_DIR=/scratch/xy2593/WristEmotionDetection/ParticipantData/Manhattan/ParticipantData
SCALER_PATH=${PROJECT_DIR}/models/scaler_v7_9a964bb8b5.pkl
# Comma-separated 5-fold model paths (match Brooklyn config)
FOLD_MODELS=${PROJECT_DIR}/models/v7_cv/fold_1_best_state.pth,${PROJECT_DIR}/models/v7_cv/fold_2_best_state.pth,${PROJECT_DIR}/models/v7_cv/fold_3_best_state.pth,${PROJECT_DIR}/models/v7_cv/fold_4_best_state.pth,${PROJECT_DIR}/models/v7_cv/fold_5_best_state.pth
MERGED_OUT=/scratch/xy2593/WristEmotionDetection/ParticipantData/Manhattan/merged_v7_v2_labeled.csv
LOG_DIR=/scratch/xy2593/Logs/WristEmotionDetection

mkdir -p ${LOG_DIR}

singularity exec --nv \
            --overlay /scratch/xy2593/pytorch-example/my_pytorch.ext3:rw \
            /scratch/work/public/singularity/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
            /bin/bash -lc "set -euo pipefail; source /ext3/env.sh; \
                cd ${PROJECT_DIR}/scripts; \
                export OMP_NUM_THREADS=12; \
                echo '[1/4] Preparing participant features...'; \
                python -u process_participant_data_v7_v2.py --participants_dir ${PARTICIPANTS_DIR}; \
                echo '[2/4] Predicting window and center labels with 5-fold ensemble...'; \
                python -u process_and_predict_v7_v2.py --participants_dir ${PARTICIPANTS_DIR} --model_paths ${FOLD_MODELS} --scaler_path ${SCALER_PATH} --assign center; \
                echo '[3/4] Merging predictions into withDatetime...'; \
                python -u post_label_process_v7_v2.py --participants_dir ${PARTICIPANTS_DIR}; \
                echo '[4/4] Aggregating all participants into one CSV...'; \
                python -u merge_participant_data_v7_v2.py --participants_dir ${PARTICIPANTS_DIR} --output ${MERGED_OUT}; \
                echo 'Done.'"
