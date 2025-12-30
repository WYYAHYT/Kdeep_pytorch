#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从CSV文件批量预测蛋白质-配体结合亲和力

功能：
1. 读取protein_ligand.csv文件
2. 从SMILES生成配体3D结构
3. 使用KDeep模型预测pKd值
4. 将结果保存为SDF文件，组织到results文件夹

使用方法：
    python batch_predict_from_csv.py \\
        --checkpoint checkpoints/model_best.pth.tar \\
        --input protein_ligand.csv \\
        --output-dir results
"""

import argparse
import pandas as pd
import torch
import numpy as np
import os
import sys
from pathlib import Path
from tqdm import tqdm

# 添加路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../training_with_htmd'))

try:
    import htmd.ui as ht
    import htmd.molecule.voxeldescriptors as vd
except ImportError:
    print("❌ 错误: 无法导入HTMD库")
    print("解决方案: pip install moleculekit")
    sys.exit(1)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
except ImportError:
    print("❌ 错误: 无法导入RDKit库")
    print("解决方案: conda install -c conda-forge rdkit")
    sys.exit(1)

# 导入模型
from model import CNNScore


def smiles_to_3d(smiles, output_path=None):
    """
    将SMILES字符串转换为3D结构

    Args:
        smiles: SMILES字符串
        output_path: 可选，输出SDF文件路径

    Returns:
        RDKit分子对象，如果失败返回None
    """
    try:
        # 从SMILES创建分子
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"❌ 无法解析SMILES: {smiles}")
            return None

        # 添加氢原子
        mol = Chem.AddHs(mol)

        # 生成3D坐标
        result = AllChem.EmbedMolecule(mol, randomSeed=42)
        if result != 0:
            print(f"⚠️  3D嵌入失败，尝试使用备用方法...")
            result = AllChem.EmbedMolecule(mol, randomSeed=42, useRandomCoords=True)
            if result != 0:
                print(f"❌ 无法生成3D坐标: {smiles}")
                return None

        # 优化几何结构
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
        except:
            print(f"⚠️  MMFF优化失败，尝试UFF...")
            try:
                AllChem.UFFOptimizeMolecule(mol, maxIters=200)
            except:
                print(f"⚠️  UFF优化也失败，使用未优化的结构")

        # 保存到文件（如果指定）
        if output_path:
            writer = Chem.SDWriter(output_path)
            writer.write(mol)
            writer.close()

        return mol

    except Exception as e:
        print(f"❌ SMILES转换失败: {smiles}")
        print(f"   错误: {str(e)}")
        return None


def prepare_protein_ligand(protein_path, ligand_mol, temp_dir):
    """
    准备蛋白质和配体，提取体素特征

    Args:
        protein_path: 蛋白质文件路径（PDB或PDBQT）
        ligand_mol: RDKit分子对象
        temp_dir: 临时文件目录

    Returns:
        体素特征数组，如果失败返回None
    """
    try:
        # 创建临时目录
        os.makedirs(temp_dir, exist_ok=True)

        # 保存配体到临时PDB文件（HTMD支持PDB格式）
        temp_ligand = os.path.join(temp_dir, 'temp_ligand.pdb')
        Chem.MolToPDBFile(ligand_mol, temp_ligand)

        # 加载蛋白质
        protein_mol = ht.Molecule(protein_path)

        # 加载配体（PDB格式）
        ligand_mol = ht.Molecule(temp_ligand)

        # 计算配体中心，然后计算左下角起点（中心 - 12埃）
        ligand_center = np.mean(ligand_mol.coords.reshape(-1, 3), axis=0)
        left_most_point = ligand_center - 12.0

        # 体素网格参数
        n = [24, 24, 24]  # 网格尺寸
        resolution = 1.0   # 体素分辨率

        # 定义提取特征的函数
        def get_features(mol, llc):
            """提取分子的体素特征"""
            # 获取原子类型属性
            channels = vd._getAtomtypePropertiesPDBQT(mol)
            sigmas = vd._getRadii(mol)
            channels = sigmas[:, np.newaxis] * channels.astype(float)

            # 生成网格中心点
            centers = vd._getGridCenters(llc=llc, N=n, resolution=resolution)
            centers = centers.reshape(np.prod(n), 3)

            # 提取占位特征
            features = vd._getOccupancyC(mol.coords[:, :, mol.frame], centers, channels)
            return features.reshape(*n, -1)

        # 提取蛋白质和配体特征
        protein_features = get_features(protein_mol, left_most_point)
        ligand_features = get_features(ligand_mol, left_most_point)

        # 合并特征 (24, 24, 24, 16)
        combined_features = np.concatenate((protein_features, ligand_features), axis=3)

        # 转换为 (C, H, W, D) 格式: (16, 24, 24, 24)
        combined_features = np.transpose(combined_features, (3, 0, 1, 2))

        # 清理临时文件
        if os.path.exists(temp_ligand):
            os.remove(temp_ligand)

        return combined_features

    except Exception as e:
        print(f"❌ 特征提取失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    if not os.path.exists(checkpoint_path):
        print(f"❌ 模型文件不存在: {checkpoint_path}")
        sys.exit(1)

    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 创建模型
    model = CNNScore()

    # 加载权重
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # 处理 DataParallel 保存的模型（键名有 'module.' 前缀）
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)

    model.to(device)
    model.eval()

    return model


def predict_affinity(model, features, device):
    """使用模型预测结合亲和力"""
    try:
        # 转换为PyTorch张量
        features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(device)

        # 预测
        with torch.no_grad():
            output, _ = model(features_tensor)
            pkd = output.cpu().numpy()[0, 0]

        return float(pkd)

    except Exception as e:
        print(f"❌ 预测失败: {str(e)}")
        return None


def save_result_sdf(ligand_mol, pkd, output_path, complex_name):
    """
    将预测结果保存为SDF文件，包含完整的分子属性

    Args:
        ligand_mol: RDKit分子对象
        pkd: 预测的pKd值
        output_path: 输出文件路径
        complex_name: 复合物名称
    """
    try:
        # 创建输出目录
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # ===== 1. 预测值相关属性 =====
        ligand_mol.SetProp('Predicted_pKd', f'{pkd:.4f}')
        ligand_mol.SetProp('KDEEP_pKd', f'{pkd:.3f}')  # 保持兼容性

        # 计算 Ki (nM) - Ki = 10^(9 - pKd)
        ki_nm = 10**(9 - pkd)
        ligand_mol.SetProp('Predicted_Ki_nM', f'{ki_nm:.2f}')

        # 计算 ΔG (kcal/mol) - ΔG ≈ -1.364 × pKd
        # 公式来源: ΔG = RT ln(Kd) = -RT ln(Ka)
        # 其中 RT ln(10) ≈ 1.364 kcal/mol (T=298K)
        delta_g = -1.364 * pkd
        ligand_mol.SetProp('Predicted_DeltaG_kcal_mol', f'{delta_g:.4f}')

        # ===== 2. 复合物信息 =====
        ligand_mol.SetProp('Complex_Name', complex_name)
        ligand_mol.SetProp('complex_name', complex_name)  # 保持兼容性

        # ===== 3. 配体名称 =====
        if ligand_mol.HasProp('_Name'):
            ligand_mol.SetProp('Ligand_Name', ligand_mol.GetProp('_Name'))
        else:
            ligand_mol.SetProp('Ligand_Name', os.path.basename(output_path).replace('.sdf', ''))

        # ===== 4. 分子描述符 (Lipinski's Rule of Five 相关) =====
        # 分子量
        mw = Descriptors.MolWt(ligand_mol)
        ligand_mol.SetProp('Molecular_Weight', f'{mw:.2f}')

        # LogP (脂水分配系数)
        logp = Descriptors.MolLogP(ligand_mol)
        ligand_mol.SetProp('LogP', f'{logp:.2f}')

        # 氢键供体数量
        hbd = Descriptors.NumHDonors(ligand_mol)
        ligand_mol.SetProp('HBD', str(hbd))
        ligand_mol.SetProp('NumHDonors', str(hbd))

        # 氢键受体数量
        hba = Descriptors.NumHAcceptors(ligand_mol)
        ligand_mol.SetProp('HBA', str(hba))
        ligand_mol.SetProp('NumHAcceptors', str(hba))

        # 拓扑极性表面积
        tpsa = Descriptors.TPSA(ligand_mol)
        ligand_mol.SetProp('TPSA', f'{tpsa:.2f}')

        # 可旋转键数量
        rot_bonds = Descriptors.NumRotatableBonds(ligand_mol)
        ligand_mol.SetProp('RotatableBonds', str(rot_bonds))
        ligand_mol.SetProp('NumRotatableBonds', str(rot_bonds))

        # ===== 5. 其他有用的分子性质 =====
        # 重原子数
        heavy_atoms = ligand_mol.GetNumHeavyAtoms()
        ligand_mol.SetProp('NumHeavyAtoms', str(heavy_atoms))

        # 芳香环数量
        aromatic_rings = Descriptors.NumAromaticRings(ligand_mol)
        ligand_mol.SetProp('NumAromaticRings', str(aromatic_rings))

        # Lipinski's Rule of Five 违反数
        lipinski_violations = 0
        if mw > 500: lipinski_violations += 1
        if logp > 5: lipinski_violations += 1
        if hbd > 5: lipinski_violations += 1
        if hba > 10: lipinski_violations += 1
        ligand_mol.SetProp('Lipinski_Violations', str(lipinski_violations))

        # 写入SDF文件
        writer = Chem.SDWriter(output_path)
        writer.write(ligand_mol)
        writer.close()

        return True

    except Exception as e:
        print(f"❌ 保存SDF失败: {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(description='从CSV批量预测蛋白质-配体结合亲和力')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint文件路径')
    parser.add_argument('--input', type=str, default='protein_ligand.csv',
                       help='输入CSV文件路径（默认: protein_ligand.csv）')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='输出目录（默认: results）')
    parser.add_argument('--temp-dir', type=str, default='temp',
                       help='临时文件目录（默认: temp）')
    parser.add_argument('--gpu', type=int, default=0,
                       help='使用的GPU编号（默认: 0，-1表示使用CPU）')
    parser.add_argument('--batch-name', type=str, default='batch',
                       help='批次名称，用于组织输出文件（默认: batch）')

    args = parser.parse_args()

    # 设置设备
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        print(f"✓ 使用GPU: {args.gpu}")
    else:
        device = torch.device('cpu')
        print("✓ 使用CPU")

    # 读取CSV文件
    print(f"\n📖 读取CSV文件: {args.input}")
    if not os.path.exists(args.input):
        print(f"❌ CSV文件不存在: {args.input}")
        sys.exit(1)

    df = pd.read_csv(args.input)
    print(f"✓ 读取了 {len(df)} 个蛋白质-配体对")

    # 检查必需的列
    required_columns = ['complex_name', 'protein_path', 'ligand_description']
    for col in required_columns:
        if col not in df.columns:
            print(f"❌ CSV文件缺少必需的列: {col}")
            sys.exit(1)

    # 加载模型
    print(f"\n🔧 加载模型: {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    print("✓ 模型加载成功")

    # 创建输出目录
    output_base = os.path.join(args.output_dir, args.batch_name)
    os.makedirs(output_base, exist_ok=True)
    os.makedirs(args.temp_dir, exist_ok=True)

    # 批量处理
    print(f"\n🚀 开始批量预测...")
    results = []
    failed = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理进度"):
        complex_name = row['complex_name']
        protein_path = row['protein_path']
        smiles = row['ligand_description']

        try:
            # 1. 从SMILES生成3D结构
            ligand_mol = smiles_to_3d(smiles)
            if ligand_mol is None:
                failed.append({
                    'complex_name': complex_name,
                    'reason': 'SMILES转3D失败'
                })
                continue

            # 2. 提取特征
            features = prepare_protein_ligand(protein_path, ligand_mol, args.temp_dir)
            if features is None:
                failed.append({
                    'complex_name': complex_name,
                    'reason': '特征提取失败'
                })
                continue

            # 3. 预测
            pkd = predict_affinity(model, features, device)
            if pkd is None:
                failed.append({
                    'complex_name': complex_name,
                    'reason': '预测失败'
                })
                continue

            # 4. 保存结果
            complex_dir = os.path.join(output_base, complex_name)
            output_path = os.path.join(complex_dir, f'predicted_pkd_{pkd:.2f}.sdf')

            success = save_result_sdf(ligand_mol, pkd, output_path, complex_name)
            if not success:
                failed.append({
                    'complex_name': complex_name,
                    'reason': '保存SDF失败'
                })
                continue

            # 记录结果
            results.append({
                'complex_name': complex_name,
                'protein_path': protein_path,
                'smiles': smiles,
                'predicted_pKd': pkd,
                'output_file': output_path
            })

        except Exception as e:
            failed.append({
                'complex_name': complex_name,
                'reason': str(e)
            })

    # 保存结果摘要
    if results:
        results_df = pd.DataFrame(results)
        summary_path = os.path.join(args.output_dir, f'{args.batch_name}_results.csv')
        results_df.to_csv(summary_path, index=False)
        print(f"\n✓ 结果摘要已保存: {summary_path}")

    # 保存失败记录
    if failed:
        failed_df = pd.DataFrame(failed)
        failed_path = os.path.join(args.output_dir, f'{args.batch_name}_failed.csv')
        failed_df.to_csv(failed_path, index=False)
        print(f"⚠️  失败记录已保存: {failed_path}")

    # 打印统计
    print(f"\n" + "="*60)
    print(f"📊 批量预测完成")
    print(f"="*60)
    print(f"总数: {len(df)}")
    print(f"成功: {len(results)}")
    print(f"失败: {len(failed)}")
    print(f"成功率: {len(results)/len(df)*100:.1f}%")
    print(f"\n输出目录: {output_base}")

    # 清理临时目录
    if os.path.exists(args.temp_dir):
        import shutil
        shutil.rmtree(args.temp_dir)


if __name__ == '__main__':
    main()

