#!/bin/bash

# 激活conda环境（需提前创建：conda create -n transformer python=3.10）
source activate transformer

# 确保结果目录存在
mkdir -p results
mkdir -p datasets
mkdir -p configs

# 1. 训练模型（固定随机种子42，使用GPU）
echo "Starting training..."
python src/train.py

# 2. 测试模型（计算BLEU分数）
echo "Starting evaluation (BLEU score)..."
python src/evaluate.py

# 3. 提示完成
echo "Training and evaluation completed! Results are saved in 'results/' directory."