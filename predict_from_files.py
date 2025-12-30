#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从原始PDB/SDF文件直接预测蛋白质-配体结合亲和力

支持的文件格式:
- 蛋白质: PDB, PDBQT
- 配体: SDF, MOL2, PDBQT, PDB

使用方法:
    # 单个复合物
    python predict_from_files.py \
        --checkpoint model_best.pth.tar \
        --protein protein.pdbqt \
        --ligand ligand.sdf

    # 批量预测
    python predict_from_files.py \
        --checkpoint model_best.pth.tar \
        --input-list complexes.txt \
        --output results.csv
"""

import argparse
import torch
import numpy as np
import os
import sys

# 添加路径以导入HTMD
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../training_with_htmd'))

try:
    import htmd.ui as ht
    import htmd.molecule.voxeldescriptors as vd
except ImportError:
    print("❌ 错误: 无法导入HTMD库")
    print("解决方案:")
    print("  1. 安装moleculekit: pip install moleculekit")
    print("  2. 或使用预处理好的data.h5文件进行推理")
    sys.exit(1)

from model import cnnscore, vggnet


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='从PDB/SDF文件预测蛋白质-配体结合亲和力',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单个复合物
  python predict_from_files.py \\
      --checkpoint model_best.pth.tar \\
      --protein examples/1a0q_protein.pdbqt \\
      --ligand examples/1a0q_ligand.sdf

  # 批量预测（从列表文件）
  python predict_from_files.py \\
      --checkpoint model_best.pth.tar \\
      --input-list complexes.txt \\
      --output results.csv

  列表文件格式（complexes.txt）：
  protein1.pdbqt,ligand1.sdf
  protein2.pdbqt,ligand2.mol2
  protein3.pdb,ligand3.pdbqt
        """
    )

    # 必需参数
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint路径')

    # 单个复合物模式
    parser.add_argument('--protein', type=str,
                        help='蛋白质文件路径 (PDB/PDBQT格式)')
    parser.add_argument('--ligand', type=str,
                        help='配体文件路径 (SDF/MOL2/PDBQT格式)')

    # 批量模式
    parser.add_argument('--input-list', type=str,
                        help='包含多个复合物的列表文件 (CSV格式: protein,ligand)')

    # 可选参数
    parser.add_argument('--model', type=str, default='cnnscore',
                        choices=['cnnscore', 'vggnet'],
                        help='模型架构')
    parser.add_argument('--output', type=str,
                        help='输出结果文件路径 (CSV格式)')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU编号')
    parser.add_argument('--convert-to-pdbqt', action='store_true',
                        help='自动将PDB文件转换为PDBQT（需要OpenBabel）')

    return parser.parse_args()


def extract_features_from_files(protein_file, ligand_file):
    """
    从蛋白质和配体文件提取voxel特征

    Args:
        protein_file: 蛋白质文件路径 (PDBQT格式)
        ligand_file: 配体文件路径 (PDBQT格式)

    Returns:
        features: numpy数组，形状为 (24, 24, 24, 16)
    """
    def get_prop(mol, left_most_point):
        """计算分子的体素特征"""
        n = [24, 24, 24]  # 体素网格大小

        # 获取通道（原子类型属性）
        channels = vd._getAtomtypePropertiesPDBQT(mol)
        sigmas = vd._getRadii(mol)
        channels = sigmas[:, np.newaxis] * channels.astype(float)

        # 计算网格中心
        centers = vd._getGridCenters(llc=left_most_point, N=n, resolution=1)
        centers = centers.reshape(np.prod(n), 3)

        # 提取特征
        features = vd._getOccupancyC(mol.coords[:, :, mol.frame], centers, channels)
        return features.reshape(*n, -1)

    # 读取分子
    print(f"  读取蛋白质: {os.path.basename(protein_file)}")
    protein_mol = ht.Molecule(protein_file)

    print(f"  读取配体: {os.path.basename(ligand_file)}")
    ligand_mol = ht.Molecule(ligand_file)

    # 计算网格起点（配体中心 - 12埃）
    ligand_center = np.mean(ligand_mol.coords.reshape(-1, 3), axis=0)
    left_most_point = list(ligand_center - 12.0)

    print(f"  配体中心: ({ligand_center[0]:.2f}, {ligand_center[1]:.2f}, {ligand_center[2]:.2f})")
    print(f"  提取特征...")

    # 提取蛋白质和配体特征
    protein_features = get_prop(protein_mol, left_most_point)
    ligand_features = get_prop(ligand_mol, left_most_point)

    # 合并特征（8通道蛋白质 + 8通道配体 = 16通道）
    features = np.concatenate((protein_features, ligand_features), axis=3)

    print(f"  特征形状: {features.shape}")

    return features


def convert_to_pdbqt(input_file, output_file=None):
    """
    将PDB/SDF等格式转换为PDBQT格式
    需要OpenBabel
    """
    if output_file is None:
        output_file = input_file.rsplit('.', 1)[0] + '.pdbqt'

    try:
        import subprocess
        cmd = f"obabel {input_file} -O {output_file} -xr"
        subprocess.run(cmd, shell=True, check=True, capture_output=True)
        return output_file
    except Exception as e:
        raise RuntimeError(f"转换失败: {e}\n请确保已安装OpenBabel: conda install -c conda-forge openbabel")


def preprocess_files(protein_file, ligand_file, convert=False):
    """
    预处理输入文件，确保是PDBQT格式
    """
    processed_protein = protein_file
    processed_ligand = ligand_file

    # 检查文件是否存在
    if not os.path.exists(protein_file):
        raise FileNotFoundError(f"蛋白质文件不存在: {protein_file}")
    if not os.path.exists(ligand_file):
        raise FileNotFoundError(f"配体文件不存在: {ligand_file}")

    # 转换蛋白质文件
    if not protein_file.endswith('.pdbqt'):
        if convert:
            print(f"  转换蛋白质为PDBQT格式...")
            processed_protein = convert_to_pdbqt(protein_file)
        else:
            print(f"  ⚠️ 警告: 蛋白质文件不是PDBQT格式，可能导致错误")
            print(f"     使用 --convert-to-pdbqt 自动转换")

    # 转换配体文件
    if not ligand_file.endswith('.pdbqt'):
        if convert:
            print(f"  转换配体为PDBQT格式...")
            processed_ligand = convert_to_pdbqt(ligand_file)
        else:
            print(f"  ⚠️ 警告: 配体文件不是PDBQT格式，可能导致错误")
            print(f"     使用 --convert-to-pdbqt 自动转换")

    return processed_protein, processed_ligand


def load_model(checkpoint_path, model_name='cnnscore', gpu=0):
    """加载训练好的模型"""
    print(f"加载模型: {checkpoint_path}")

    if model_name == 'cnnscore':
        model = cnnscore()
    else:
        model = vggnet()

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"找不到checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{gpu}')

    # 处理 DataParallel 保存的模型（键名有 'module.' 前缀）
    state_dict = checkpoint['state_dict']
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)

    print(f"✅ 模型加载成功 (训练epoch: {checkpoint['epoch']})\n")

    model = model.cuda(gpu)
    model.eval()

    return model


def predict_complex(model, features, gpu=0):
    """
    预测单个复合物的结合亲和力

    Args:
        model: 训练好的模型
        features: 特征数组 (24, 24, 24, 16)
        gpu: GPU编号

    Returns:
        prediction: 预测的pKd值
    """
    # 转换为PyTorch格式: (H,W,D,C) -> (C,H,W,D)
    features = np.transpose(features, (3, 0, 1, 2))
    features = torch.from_numpy(features).float()

    # 添加batch维度
    features = features.unsqueeze(0)  # (1, C, H, W, D)
    features = features.cuda(gpu)

    with torch.no_grad():
        output, _ = model(features)
        prediction = output.cpu().numpy()[0, 0]

    return prediction


def calculate_deltaG(pkd):
    """
    计算结合自由能 ΔG (kcal/mol)

    公式: ΔG = -RT ln(10) × pKd ≈ -1.364 × pKd
    其中 R = 0.001987 kcal/(mol·K), T = 298.15 K

    Args:
        pkd: 预测的pKd值

    Returns:
        deltaG: 结合自由能 (kcal/mol)
    """
    return -1.364 * pkd


def calculate_ki(pkd):
    """
    计算抑制常数 Ki (nM)

    公式: Ki = 10^(9 - pKd)

    Args:
        pkd: 预测的pKd值

    Returns:
        ki: 抑制常数 (nM)
    """
    return 10**(9 - pkd)


def predict_single_complex(model, protein_file, ligand_file, gpu=0, convert=False):
    """预测单个复合物"""
    print("\n" + "="*70)
    print("预测复合物")
    print("="*70)
    print(f"蛋白质: {protein_file}")
    print(f"配体:   {ligand_file}")
    print("-"*70)

    try:
        # 预处理文件
        processed_protein, processed_ligand = preprocess_files(
            protein_file, ligand_file, convert
        )

        # 提取特征
        features = extract_features_from_files(processed_protein, processed_ligand)

        # 预测
        print(f"  预测结合亲和力...")
        pkd = predict_complex(model, features, gpu)

        # 计算相关指标
        deltaG = calculate_deltaG(pkd)
        ki = calculate_ki(pkd)

        print("-"*70)
        print(f"✅ 预测结果:")
        print(f"   pKd:        {pkd:.4f}")
        print(f"   ΔG:         {deltaG:.4f} kcal/mol")
        print(f"   Ki:         {ki:.2f} nM")
        print("="*70 + "\n")

        return {
            'protein': protein_file,
            'ligand': ligand_file,
            'pKd': pkd,
            'DeltaG_kcal_mol': deltaG,
            'Ki_nM': ki,
            'prediction': pkd,  # 保持向后兼容
            'status': 'success'
        }

    except Exception as e:
        print(f"❌ 预测失败: {e}")
        print("="*70 + "\n")
        return {
            'protein': protein_file,
            'ligand': ligand_file,
            'pKd': None,
            'DeltaG_kcal_mol': None,
            'Ki_nM': None,
            'prediction': None,  # 保持向后兼容
            'status': 'failed',
            'error': str(e)
        }


def predict_from_list(model, list_file, gpu=0, convert=False):
    """从列表文件批量预测"""
    print("\n" + "="*70)
    print("批量预测模式")
    print("="*70)
    print(f"列表文件: {list_file}\n")

    # 读取列表文件
    complexes = []
    with open(list_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) != 2:
                print(f"⚠️ 跳过无效行: {line}")
                continue
            complexes.append((parts[0].strip(), parts[1].strip()))

    print(f"找到 {len(complexes)} 个复合物\n")

    # 批量预测
    results = []
    for i, (protein_file, ligand_file) in enumerate(complexes, 1):
        print(f"[{i}/{len(complexes)}]", end=' ')
        result = predict_single_complex(model, protein_file, ligand_file, gpu, convert)
        results.append(result)

    return results


def save_results(results, output_file):
    """保存预测结果到CSV文件"""
    import pandas as pd

    df = pd.DataFrame(results)

    # 重新排列列的顺序，使输出更清晰
    column_order = ['protein', 'ligand', 'pKd', 'DeltaG_kcal_mol', 'Ki_nM', 'status']
    if 'error' in df.columns:
        column_order.append('error')
    if 'prediction' in df.columns:
        column_order.append('prediction')

    # 只包含存在的列
    existing_columns = [col for col in column_order if col in df.columns]
    df = df[existing_columns]

    df.to_csv(output_file, index=False)
    print(f"\n💾 结果已保存到: {output_file}")

    # 打印统计
    success_count = sum(1 for r in results if r['status'] == 'success')
    print(f"\n统计:")
    print(f"  总数: {len(results)}")
    print(f"  成功: {success_count}")
    print(f"  失败: {len(results) - success_count}")

    if success_count > 0:
        # pKd 统计
        pkd_values = [r['pKd'] for r in results if r['status'] == 'success' and r['pKd'] is not None]
        if pkd_values:
            print(f"\n预测pKd统计:")
            print(f"  平均值: {np.mean(pkd_values):.4f}")
            print(f"  标准差: {np.std(pkd_values):.4f}")
            print(f"  范围: [{np.min(pkd_values):.4f}, {np.max(pkd_values):.4f}]")

        # ΔG 统计
        deltaG_values = [r['DeltaG_kcal_mol'] for r in results if r['status'] == 'success' and r['DeltaG_kcal_mol'] is not None]
        if deltaG_values:
            print(f"\nΔG (kcal/mol) 统计:")
            print(f"  平均值: {np.mean(deltaG_values):.4f}")
            print(f"  标准差: {np.std(deltaG_values):.4f}")
            print(f"  范围: [{np.min(deltaG_values):.4f}, {np.max(deltaG_values):.4f}]")

            # 结合强度分类
            strong = sum(1 for dg in deltaG_values if dg < -10)
            moderate = sum(1 for dg in deltaG_values if -10 <= dg < -8)
            weak = sum(1 for dg in deltaG_values if dg >= -8)

            print(f"\n结合强度分类:")
            print(f"  强结合 (ΔG < -10):     {strong:3d} 个 ({100*strong/len(deltaG_values):5.1f}%)")
            print(f"  中等结合 (-10 ≤ ΔG < -8): {moderate:3d} 个 ({100*moderate/len(deltaG_values):5.1f}%)")
            print(f"  弱结合 (ΔG ≥ -8):     {weak:3d} 个 ({100*weak/len(deltaG_values):5.1f}%)")

        # Ki 统计
        ki_values = [r['Ki_nM'] for r in results if r['status'] == 'success' and r['Ki_nM'] is not None]
        if ki_values:
            print(f"\nKi (nM) 统计:")
            print(f"  平均值: {np.mean(ki_values):.2f}")
            print(f"  中位数: {np.median(ki_values):.2f}")
            print(f"  范围: [{np.min(ki_values):.2f}, {np.max(ki_values):.2f}]")


def main():
    """主函数"""
    args = parse_args()

    print("="*70)
    print("KDEEP - 从原始文件预测结合亲和力")
    print("="*70)

    # 检查输入参数
    if args.protein and args.ligand:
        mode = 'single'
    elif args.input_list:
        mode = 'batch'
    else:
        print("❌ 错误: 请指定 --protein 和 --ligand，或 --input-list")
        print("使用 --help 查看帮助")
        sys.exit(1)

    # 加载模型
    model = load_model(args.checkpoint, args.model, args.gpu)

    # 预测
    if mode == 'single':
        # 单个复合物
        result = predict_single_complex(
            model, args.protein, args.ligand, args.gpu, args.convert_to_pdbqt
        )

        # 保存结果
        if args.output:
            save_results([result], args.output)

    else:
        # 批量预测
        results = predict_from_list(
            model, args.input_list, args.gpu, args.convert_to_pdbqt
        )

        # 保存结果
        if args.output:
            save_results(results, args.output)
        else:
            # 默认输出文件
            output_file = 'prediction_results.csv'
            save_results(results, output_file)

    print("\n✅ 预测完成！\n")


if __name__ == '__main__':
    main()


