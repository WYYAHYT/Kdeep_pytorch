#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
KDEEP模型推理脚本
用于对新的蛋白质-配体复合物进行结合亲和力预测

使用方法:
    # 对单个样本推理
    python inference.py --checkpoint model_best.pth.tar --sample-index 0

    # 对多个样本推理
    python inference.py --checkpoint model_best.pth.tar --sample-indices 0,1,2,3,4

    # 从数据文件批量推理
    python inference.py --checkpoint model_best.pth.tar --data ../dataset/data.h5 --split test
"""

import argparse
import torch
import numpy as np
import os

from model import cnnscore, vggnet
from dataset import H5Dataset


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='KDEEP模型推理')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint路径')
    parser.add_argument('--data', type=str, default='../dataset/data.h5',
                        help='数据文件路径')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'valid', 'test'],
                        help='使用哪个数据集')
    parser.add_argument('--sample-index', type=int, default=None,
                        help='单个样本索引')
    parser.add_argument('--sample-indices', type=str, default=None,
                        help='多个样本索引，逗号分隔，如: 0,1,2,3')
    parser.add_argument('--model', type=str, default='cnnscore', choices=['cnnscore', 'vggnet'],
                        help='模型架构')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU编号')
    parser.add_argument('--output', type=str, default=None,
                        help='保存预测结果的文件路径')

    return parser.parse_args()


def load_model(checkpoint_path, model_name='cnnscore', gpu=0):
    """加载训练好的模型"""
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
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        model.load_state_dict(new_state_dict)
        print(f"✅ 模型加载成功 (训练epoch: {checkpoint['epoch']})")
    else:
        raise FileNotFoundError(f"找不到checkpoint: {checkpoint_path}")

    model = model.cuda(gpu)
    model.eval()

    return model


def predict_single(model, sample, gpu=0):
    """
    对单个样本进行预测

    Args:
        model: 模型
        sample: 样本张量 (C, H, W, D)
        gpu: GPU编号

    Returns:
        prediction: 预测的pKd值
    """
    model.eval()

    with torch.no_grad():
        # 添加batch维度
        if len(sample.shape) == 4:
            sample = sample.unsqueeze(0)  # (1, C, H, W, D)

        sample = sample.cuda(gpu)
        output, _ = model(sample)
        prediction = output.cpu().numpy()[0, 0]

    return prediction


def predict_batch(model, samples, gpu=0, batch_size=32):
    """
    批量预测

    Args:
        model: 模型
        samples: 样本列表或张量
        gpu: GPU编号
        batch_size: 批次大小

    Returns:
        predictions: 预测值列表
    """
    model.eval()
    predictions = []

    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            if isinstance(batch, list):
                batch = torch.stack(batch)

            batch = batch.cuda(gpu)
            output, _ = model(batch)
            predictions.extend(output.cpu().numpy().flatten())

    return np.array(predictions)


def format_prediction_output(index, prediction, true_value=None):
    """格式化输出预测结果"""
    output = f"样本 #{index}:\n"
    output += f"  预测pKd: {prediction:.4f}\n"

    if true_value is not None:
        error = prediction - true_value
        abs_error = abs(error)
        output += f"  真实pKd: {true_value:.4f}\n"
        output += f"  误差:    {error:+.4f} (绝对误差: {abs_error:.4f})\n"

    return output


def main():
    """主函数"""
    args = parse_args()

    print("="*70)
    print("KDEEP 模型推理")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"数据文件:   {args.data}")
    print(f"模型:       {args.model}")
    print("="*70 + "\n")

    # 1. 加载模型
    model = load_model(args.checkpoint, args.model, args.gpu)

    # 2. 加载数据
    print(f"加载{args.split}数据集...")
    dataset = H5Dataset(args.data, split=args.split)
    print(f"✅ 数据集大小: {len(dataset)}\n")

    # 3. 确定要推理的样本
    if args.sample_index is not None:
        # 单个样本
        indices = [args.sample_index]
    elif args.sample_indices is not None:
        # 多个样本
        indices = [int(x.strip()) for x in args.sample_indices.split(',')]
    else:
        # 默认：前5个样本
        indices = list(range(min(5, len(dataset))))
        print(f"⚠️ 未指定样本，默认推理前{len(indices)}个样本\n")

    # 4. 进行推理
    print("="*70)
    print("推理结果")
    print("="*70 + "\n")

    results = []
    for idx in indices:
        if idx >= len(dataset):
            print(f"⚠️ 样本索引 {idx} 超出范围 (最大: {len(dataset)-1})")
            continue

        # 获取样本
        sample, label = dataset[idx]
        true_value = label.item()

        # 预测
        prediction = predict_single(model, sample, args.gpu)

        # 输出
        output = format_prediction_output(idx, prediction, true_value)
        print(output)

        results.append({
            'index': idx,
            'prediction': prediction,
            'true_value': true_value,
            'error': prediction - true_value
        })

    # 5. 统计信息
    if len(results) > 1:
        print("="*70)
        print("统计信息")
        print("="*70)

        predictions = np.array([r['prediction'] for r in results])
        true_values = np.array([r['true_value'] for r in results])
        errors = np.array([r['error'] for r in results])

        print(f"样本数量:     {len(results)}")
        print(f"平均预测值:   {predictions.mean():.4f} ± {predictions.std():.4f}")
        print(f"平均真实值:   {true_values.mean():.4f} ± {true_values.std():.4f}")
        print(f"平均误差:     {errors.mean():.4f}")
        print(f"平均绝对误差: {np.abs(errors).mean():.4f}")
        print(f"RMSE:         {np.sqrt((errors**2).mean()):.4f}")

        # 计算相关系数
        from scipy.stats import pearsonr
        r, p = pearsonr(true_values, predictions)
        print(f"Pearson R:    {r:.4f} (p={p:.2e})")
        print("="*70 + "\n")

    # 6. 保存结果
    if args.output:
        import pandas as pd
        df = pd.DataFrame(results)
        df.to_csv(args.output, index=False)
        print(f"💾 结果已保存到: {args.output}\n")

    print("✅ 推理完成！\n")


if __name__ == '__main__':
    main()

