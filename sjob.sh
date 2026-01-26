#!/bin/bash
#SBATCH --job-name=OrienterNet
#SBATCH --partition=h800_batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# -------------------------------------------
# 自动等待空闲 GPU 并开始训练
# -------------------------------------------
source /home/yc57480/anaconda3/etc/profile.d/conda.sh
conda activate torch2
# source activate torch2
# nvidia-smi
# echo $CUDA_VISIBLE_DEVICES

# python -m maploc.train experiment.name=OrienterNet_1003_caption_attn data=boreas \
# training.finetune_from_checkpoint="'/data/huikong/dongcan/experiment/OrienterNet_1003_caption_pre/checkpoint-epoch=134.ckpt'"

# python -m maploc.train experiment.name=OrienterNet_1003_caption data=boreas \
#     training.finetune_from_checkpoint='"/data/huikong/dongcan/experiment/OrienterNet_1003_caption_attn/checkpoint-epoch=37.ckpt"'

python -m maploc.train experiment.name=OrienterNet_test1110 data=boreas