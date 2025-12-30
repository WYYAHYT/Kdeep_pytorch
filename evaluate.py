#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
KDEEP模型评估脚本
用于加载训练好的模型并在测试集上评估

使用方法:
    python evaluate.py --checkpoint model_best.pth.tar --data ../dataset/data.h5
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

from model import cnnscore, vggnet
from dataset import H5Dataset


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='KDEEP模型评估')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint路径 (model_best.pth.tar)')
    parser.add_argument('--data', type=str, default='../dataset/data.h5',
                        help='数据文件路径')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'valid', 'test'],
                        help='评估哪个数据集 (默认: test)')
    parser.add_argument('--model', type=str, default='cnnscore', choices=['cnnscore', 'vggnet'],
                        help='模型架构')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU编号')
    parser.add_argument('--save-predictions', type=str, default=None,
                        help='保存预测结果的路径 (可选)')
    parser.add_argument('--plot', action='store_true',
                        help='绘制预测vs真实值的散点图')

    return parser.parse_args()


def load_model(checkpoint_path, model_name='cnnscore', gpu=0):
    """
    加载训练好的模型

    Args:
        checkpoint_path: checkpoint文件路径
        model_name: 模型名称 ('cnnscore' 或 'vggnet')
        gpu: GPU编号

    Returns:
        model: 加载好的模型
    """
    print(f"从 {checkpoint_path} 加载模型...")

    # 创建模型
    if model_name == 'cnnscore':
        model = cnnscore()
    else:
        model = vggnet()

    # 加载checkpoint
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{gpu}')

        # 处理 DataParallel 保存的模型（键名有 'module.' 前缀）
        state_dict = checkpoint['state_dict']
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            # 移除 'module.' 前缀
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        # 加载模型权重
        model.load_state_dict(new_state_dict)

        print(f"✅ 成功加载模型")
        print(f"   训练epoch: {checkpoint['epoch']}")
        print(f"   最佳loss: {checkpoint.get('best_loss', 'N/A')}")
    else:
        raise FileNotFoundError(f"找不到checkpoint文件: {checkpoint_path}")

    # 移到GPU
    model = model.cuda(gpu)
    model.eval()

    return model


def evaluate(model, dataloader, criterion, gpu=0):
    """
    在数据集上评估模型

    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        gpu: GPU编号

    Returns:
        metrics: 包含各种指标的字典
        predictions: 预测值
        targets: 真实值
    """
    model.eval()

    all_predictions = []
    all_targets = []
    total_loss = 0.0

    print("\n开始评估...")
    with torch.no_grad():
        for i, (input, target) in enumerate(dataloader):
            input = input.cuda(gpu, non_blocking=True)
            target = target.cuda(gpu, non_blocking=True)

            # 前向传播
            output, _ = model(input)
            loss = criterion(output, target)

            # 收集预测和真实值
            all_predictions.append(output.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            total_loss += loss.item()

            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{len(dataloader)}")

    # 合并所有批次
    predictions = np.concatenate(all_predictions).flatten()
    targets = np.concatenate(all_targets).flatten()

    # 计算指标
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    pearson_r, pearson_p = pearsonr(targets, predictions)
    avg_loss = total_loss / len(dataloader)

    metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'avg_loss': avg_loss,
        'n_samples': len(predictions)
    }

    return metrics, predictions, targets


def print_metrics(metrics, dataset_name='测试集'):
    """打印评估指标"""
    print("\n" + "="*70)
    print(f"{dataset_name}评估结果")
    print("="*70)
    print(f"样本数量:        {metrics['n_samples']}")
    print(f"Pearson R:      {metrics['pearson_r']:.4f} (p={metrics['pearson_p']:.2e})")
    print(f"R² Score:       {metrics['r2']:.4f}")
    print(f"RMSE:           {metrics['rmse']:.4f}")
    print(f"MAE:            {metrics['mae']:.4f}")
    print(f"MSE:            {metrics['mse']:.4f}")
    print(f"平均Loss:       {metrics['avg_loss']:.4f}")
    print("="*70)

    # 与论文对比
    print("\n📊 与论文对比:")
    print(f"  论文 Pearson R: 0.82")
    print(f"  本次 Pearson R: {metrics['pearson_r']:.4f}")
    diff = metrics['pearson_r'] - 0.82
    if diff >= 0:
        print(f"  差距: +{diff:.4f} (超过论文!) 🎉")
    else:
        print(f"  差距: {diff:.4f} (接近论文 {'✅' if abs(diff) < 0.05 else '⚠️'})")


def plot_predictions(predictions, targets, save_path=None):
    """绘制预测vs真实值的散点图"""
    plt.figure(figsize=(10, 8))

    # 散点图
    plt.scatter(targets, predictions, alpha=0.5, s=20)

    # 理想线 (y=x)
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测')

    # 计算Pearson R
    pearson_r, _ = pearsonr(targets, predictions)

    plt.xlabel('真实值 (pKd)', fontsize=12)
    plt.ylabel('预测值 (pKd)', fontsize=12)
    plt.title(f'预测 vs 真实值\nPearson R = {pearson_r:.4f}', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    # 设置相同的坐标轴范围
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.gca().set_aspect('equal', adjustable='box')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 散点图已保存到: {save_path}")
    else:
        plt.savefig('prediction_plot.png', dpi=300, bbox_inches='tight')
        print(f"\n📊 散点图已保存到: prediction_plot.png")

    plt.close()


def save_predictions_to_file(predictions, targets, save_path):
    """保存预测结果到文件"""
    import pandas as pd

    df = pd.DataFrame({
        'True_Value': targets,
        'Predicted_Value': predictions,
        'Absolute_Error': np.abs(targets - predictions),
        'Squared_Error': (targets - predictions) ** 2
    })

    df.to_csv(save_path, index=False)
    print(f"\n💾 预测结果已保存到: {save_path}")
    print(f"   包含 {len(df)} 个样本的预测值和误差")


def main():
    """主函数"""
    args = parse_args()

    print("="*70)
    print("KDEEP 模型评估")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"数据文件:   {args.data}")
    print(f"数据集:     {args.split}")
    print(f"模型:       {args.model}")
    print(f"GPU:        {args.gpu}")
    print("="*70)

    # 1. 加载模型
    model = load_model(args.checkpoint, args.model, args.gpu)

    # 2. 加载数据
    print(f"\n加载{args.split}数据集...")
    dataset = H5Dataset(args.data, split=args.split)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    print(f"✅ 数据集大小: {len(dataset)}")

    # 3. 评估模型
    criterion = nn.MSELoss().cuda(args.gpu)
    metrics, predictions, targets = evaluate(model, dataloader, criterion, args.gpu)

    # 4. 打印结果
    print_metrics(metrics, f'{args.split}集')

    # 5. 保存预测结果
    if args.save_predictions:
        save_predictions_to_file(predictions, targets, args.save_predictions)

    # 6. 绘制散点图
    if args.plot:
        plot_path = args.save_predictions.replace('.csv', '.png') if args.save_predictions else 'prediction_plot.png'
        plot_predictions(predictions, targets, plot_path)

    print("\n✅ 评估完成！\n")

    return metrics


if __name__ == '__main__':
    main()

