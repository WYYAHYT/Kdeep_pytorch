#!/bin/bash
# PyTorch版本训练脚本 - 使用数据增强
# 适用于CUDA 12.8 + PyTorch 2.9

echo "=========================================="
echo "KDEEP PyTorch 训练 (带数据增强)"
echo "=========================================="

# 检查data.h5是否存在
DATA_FILE="../dataset/data.h5"

if [ ! -f "$DATA_FILE" ]; then
    echo "错误: 数据文件 $DATA_FILE 不存在！"
    echo "请先运行特征提取生成 data.h5"
    exit 1
fi

echo "数据文件: $DATA_FILE"
echo ""

# 设置GPU
GPU_ID=0
if [ ! -z "$1" ]; then
    GPU_ID=$1
fi

echo "使用GPU: $GPU_ID"
echo ""

# 方案1: 使用完整24旋转增强 (推荐，精度最高)
echo "方案1: 完整24旋转增强 (推荐)"
echo "----------------------------------------"
echo "命令:"
echo "python main.py $DATA_FILE \\"
echo "    --model cnnscore \\"
echo "    --augmented \\"
echo "    --epochs 100 \\"
echo "    --batch-size 32 \\"
echo "    --lr 1e-4 \\"
echo "    --gpu $GPU_ID"
echo ""

read -p "使用此方案训练? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python main.py $DATA_FILE \
        --model cnnscore \
        --augmented \
        --epochs 100 \
        --batch-size 32 \
        --lr 1e-4 \
        --gpu $GPU_ID
    exit 0
fi

# 方案2: 使用随机旋转增强 (更省内存)
echo ""
echo "方案2: 随机旋转增强 (更省内存)"
echo "----------------------------------------"
echo "命令:"
echo "python main.py $DATA_FILE \\"
echo "    --model cnnscore \\"
echo "    --random-augment \\"
echo "    --epochs 100 \\"
echo "    --batch-size 32 \\"
echo "    --lr 1e-4 \\"
echo "    --gpu $GPU_ID"
echo ""

read -p "使用此方案训练? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python main.py $DATA_FILE \
        --model cnnscore \
        --random-augment \
        --epochs 100 \
        --batch-size 32 \
        --lr 1e-4 \
        --gpu $GPU_ID
    exit 0
fi

# 方案3: 不使用增强 (快速测试)
echo ""
echo "方案3: 不使用增强 (快速测试，精度较低)"
echo "----------------------------------------"
echo "命令:"
echo "python main.py $DATA_FILE \\"
echo "    --model cnnscore \\"
echo "    --epochs 100 \\"
echo "    --batch-size 32 \\"
echo "    --lr 1e-4 \\"
echo "    --gpu $GPU_ID"
echo ""

read -p "使用此方案训练? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python main.py $DATA_FILE \
        --model cnnscore \
        --epochs 100 \
        --batch-size 32 \
        --lr 1e-4 \
        --gpu $GPU_ID
    exit 0
fi

echo ""
echo "未选择任何方案，退出。"

