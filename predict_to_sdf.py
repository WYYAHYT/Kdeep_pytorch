#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
预测结合亲和力并将结果写入SDF文件

功能：
1. 从蛋白质和配体文件预测结合亲和力
2. 将预测的pKd值写入配体SDF文件作为属性
3. 输出新的SDF文件，可用于可视化和分析

使用方法：
    # 单个配体
    python predict_to_sdf.py \
        --checkpoint model_best.pth.tar \
        --protein protein.pdbqt \
        --ligand ligand.sdf \
        --output predicted_ligand.sdf

    # 批量处理（一个蛋白质，多个配体）
    python predict_to_sdf.py \
        --checkpoint model_best.pth.tar \
        --protein protein.pdbqt \
        --ligand-dir ligands/ \
        --output-dir predicted_ligands/
"""

import argparse
import torch
import numpy as np
import os
import sys
from pathlib import Path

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

from model import cnnscore, vggnet


def parse_args():
    parser = argparse.ArgumentParser(
        description='预测结合亲和力并输出SDF文件',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint路径')
    parser.add_argument('--protein', type=str, required=True,
                        help='蛋白质文件路径 (PDBQT)')

    # 单个配体模式
    parser.add_argument('--ligand', type=str,
                        help='配体SDF文件路径')
    parser.add_argument('--output', type=str,
                        help='输出SDF文件路径')

    # 批量模式
    parser.add_argument('--ligand-dir', type=str,
                        help='包含多个配体SDF的目录')
    parser.add_argument('--output-dir', type=str,
                        help='输出SDF文件的目录')

    parser.add_argument('--model', type=str, default='cnnscore',
                        choices=['cnnscore', 'vggnet'],
                        help='模型架构')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU编号')
    parser.add_argument('--convert-ligand', action='store_true',
                        help='将配体转换为PDBQT格式进行预测')

    return parser.parse_args()


def extract_features(protein_file, ligand_file):
    """提取voxel特征"""
    def get_prop(mol, left_most_point):
        n = [24, 24, 24]
        channels = vd._getAtomtypePropertiesPDBQT(mol)
        sigmas = vd._getRadii(mol)
        channels = sigmas[:, np.newaxis] * channels.astype(float)
        centers = vd._getGridCenters(llc=left_most_point, N=n, resolution=1)
        centers = centers.reshape(np.prod(n), 3)
        features = vd._getOccupancyC(mol.coords[:, :, mol.frame], centers, channels)
        return features.reshape(*n, -1)

    protein_mol = ht.Molecule(protein_file)
    ligand_mol = ht.Molecule(ligand_file)

    ligand_center = np.mean(ligand_mol.coords.reshape(-1, 3), axis=0)
    left_most_point = list(ligand_center - 12.0)

    protein_features = get_prop(protein_mol, left_most_point)
    ligand_features = get_prop(ligand_mol, left_most_point)

    return np.concatenate((protein_features, ligand_features), axis=3)


def load_model(checkpoint_path, model_name='cnnscore', gpu=0):
    """加载模型"""
    if model_name == 'cnnscore':
        model = cnnscore()
    else:
        model = vggnet()

    checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{gpu}')

    # 处理 DataParallel 保存的模型（键名有 'module.' 前缀）
    state_dict = checkpoint['state_dict']
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model = model.cuda(gpu)
    model.eval()

    return model


def predict(model, features, gpu=0):
    """预测结合亲和力"""
    features = np.transpose(features, (3, 0, 1, 2))
    features = torch.from_numpy(features).float().unsqueeze(0).cuda(gpu)

    with torch.no_grad():
        output, _ = model(features)
        prediction = output.cpu().numpy()[0, 0]

    return prediction


def convert_to_pdbqt(sdf_file, pdbqt_file=None):
    """将SDF转换为PDBQT"""
    if pdbqt_file is None:
        pdbqt_file = sdf_file.rsplit('.', 1)[0] + '_temp.pdbqt'

    try:
        import subprocess
        cmd = f"obabel {sdf_file} -O {pdbqt_file} -xr"
        subprocess.run(cmd, shell=True, check=True, capture_output=True)
        return pdbqt_file
    except Exception as e:
        raise RuntimeError(f"转换失败: {e}\n请确保已安装OpenBabel")


def read_sdf_with_rdkit(sdf_file):
    """使用RDKit读取SDF文件"""
    supplier = Chem.SDMolSupplier(sdf_file, removeHs=False)
    mols = [mol for mol in supplier if mol is not None]
    return mols


def write_sdf_with_prediction(mol, output_file, prediction_pkd, additional_props=None):
    """
    将分子和预测结果写入SDF文件

    Args:
        mol: RDKit分子对象
        output_file: 输出SDF文件路径
        prediction_pkd: 预测的pKd值
        additional_props: 其他要添加的属性字典
    """
    # 设置预测的pKd值为属性
    mol.SetProp('Predicted_pKd', f'{prediction_pkd:.4f}')

    # 计算并添加其他常用属性
    mol.SetProp('Predicted_Ki_nM', f'{10**(9-prediction_pkd):.2f}')  # 转换为nM
    mol.SetProp('Predicted_DeltaG_kcal_mol', f'{1.364 * prediction_pkd:.4f}')  # 近似ΔG

    # 添加分子性质
    if mol.HasProp('_Name'):
        mol.SetProp('Ligand_Name', mol.GetProp('_Name'))
    else:
        mol.SetProp('Ligand_Name', os.path.basename(output_file).replace('.sdf', ''))

    # 计算分子描述符
    mol.SetProp('Molecular_Weight', f'{Descriptors.MolWt(mol):.2f}')
    mol.SetProp('LogP', f'{Descriptors.MolLogP(mol):.2f}')
    mol.SetProp('HBD', str(Descriptors.NumHDonors(mol)))
    mol.SetProp('HBA', str(Descriptors.NumHAcceptors(mol)))
    mol.SetProp('TPSA', f'{Descriptors.TPSA(mol):.2f}')
    mol.SetProp('RotatableBonds', str(Descriptors.NumRotatableBonds(mol)))

    # 添加额外属性
    if additional_props:
        for key, value in additional_props.items():
            mol.SetProp(key, str(value))

    # 写入SDF文件
    writer = Chem.SDWriter(output_file)
    writer.write(mol)
    writer.close()

    print(f"✅ 已保存SDF文件: {output_file}")
    print(f"   预测pKd: {prediction_pkd:.4f}")
    print(f"   预测Ki: {10**(9-prediction_pkd):.2f} nM")


def process_single_ligand(model, protein_file, ligand_sdf, output_sdf, gpu=0, convert=False):
    """处理单个配体"""
    print("\n" + "="*70)
    print(f"处理配体: {os.path.basename(ligand_sdf)}")
    print("="*70)

    try:
        # 读取SDF文件
        print("  读取SDF文件...")
        mols = read_sdf_with_rdkit(ligand_sdf)

        if not mols:
            raise ValueError("无法从SDF文件读取分子")

        mol = mols[0]  # 取第一个分子
        print(f"  分子名称: {mol.GetProp('_Name') if mol.HasProp('_Name') else 'Unknown'}")
        print(f"  原子数: {mol.GetNumAtoms()}")

        # 转换为PDBQT进行预测
        if convert or not ligand_sdf.endswith('.pdbqt'):
            print("  转换为PDBQT格式...")
            ligand_pdbqt = convert_to_pdbqt(ligand_sdf)
        else:
            ligand_pdbqt = ligand_sdf

        # 提取特征
        print("  提取特征...")
        features = extract_features(protein_file, ligand_pdbqt)

        # 预测
        print("  预测结合亲和力...")
        prediction = predict(model, features, gpu)

        # 写入SDF
        print("  写入SDF文件...")
        write_sdf_with_prediction(mol, output_sdf, prediction)

        # 清理临时文件
        if convert and ligand_pdbqt != ligand_sdf:
            if os.path.exists(ligand_pdbqt):
                os.remove(ligand_pdbqt)

        print("="*70)
        return True, prediction

    except Exception as e:
        print(f"❌ 处理失败: {e}")
        print("="*70)
        return False, None


def process_ligand_directory(model, protein_file, ligand_dir, output_dir, gpu=0, convert=False):
    """批量处理配体目录"""
    print("\n" + "="*70)
    print("批量处理模式")
    print("="*70)
    print(f"蛋白质: {protein_file}")
    print(f"配体目录: {ligand_dir}")
    print(f"输出目录: {output_dir}")
    print("="*70)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 查找所有SDF文件
    ligand_files = list(Path(ligand_dir).glob('*.sdf'))
    ligand_files += list(Path(ligand_dir).glob('*.SDF'))

    print(f"\n找到 {len(ligand_files)} 个SDF文件\n")

    if not ligand_files:
        print("❌ 错误: 目录中没有SDF文件")
        return []

    # 批量处理
    results = []
    for i, ligand_file in enumerate(ligand_files, 1):
        ligand_file = str(ligand_file)
        output_file = os.path.join(output_dir, os.path.basename(ligand_file))

        print(f"\n[{i}/{len(ligand_files)}]", end=' ')
        success, prediction = process_single_ligand(
            model, protein_file, ligand_file, output_file, gpu, convert
        )

        results.append({
            'ligand': ligand_file,
            'output': output_file,
            'prediction': prediction,
            'status': 'success' if success else 'failed'
        })

    return results


def print_summary(results):
    """打印处理摘要"""
    print("\n" + "="*70)
    print("处理摘要")
    print("="*70)

    success_results = [r for r in results if r['status'] == 'success']

    print(f"总数: {len(results)}")
    print(f"成功: {len(success_results)}")
    print(f"失败: {len(results) - len(success_results)}")

    if success_results:
        predictions = [r['prediction'] for r in success_results]
        print(f"\n预测pKd统计:")
        print(f"  平均值: {np.mean(predictions):.4f}")
        print(f"  中位数: {np.median(predictions):.4f}")
        print(f"  标准差: {np.std(predictions):.4f}")
        print(f"  范围: [{np.min(predictions):.4f}, {np.max(predictions):.4f}]")

        # 显示Top 5
        sorted_results = sorted(success_results, key=lambda x: x['prediction'], reverse=True)
        print(f"\nTop 5 配体:")
        for i, r in enumerate(sorted_results[:5], 1):
            ligand_name = os.path.basename(r['ligand'])
            print(f"  {i}. {ligand_name}: pKd = {r['prediction']:.4f}")

    print("="*70)


def main():
    args = parse_args()

    print("="*70)
    print("KDEEP - 预测并生成SDF文件")
    print("="*70)

    # 检查输入参数
    if args.ligand and args.output:
        mode = 'single'
    elif args.ligand_dir and args.output_dir:
        mode = 'batch'
    else:
        print("❌ 错误:")
        print("  单个模式: 需要 --ligand 和 --output")
        print("  批量模式: 需要 --ligand-dir 和 --output-dir")
        sys.exit(1)

    # 检查蛋白质文件
    if not os.path.exists(args.protein):
        print(f"❌ 错误: 蛋白质文件不存在: {args.protein}")
        sys.exit(1)

    # 加载模型
    print(f"\n加载模型: {args.checkpoint}")
    model = load_model(args.checkpoint, args.model, args.gpu)
    print("✅ 模型加载成功\n")

    # 处理
    if mode == 'single':
        # 单个配体
        success, prediction = process_single_ligand(
            model, args.protein, args.ligand, args.output,
            args.gpu, args.convert_ligand
        )

        if success:
            print(f"\n✅ 成功！输出文件: {args.output}")
            print(f"\n可以使用以下软件查看:")
            print(f"  - PyMOL: pymol {args.output}")
            print(f"  - Chimera: chimera {args.output}")
            print(f"  - RDKit: 使用Python读取")

    else:
        # 批量处理
        results = process_ligand_directory(
            model, args.protein, args.ligand_dir, args.output_dir,
            args.gpu, args.convert_ligand
        )

        # 打印摘要
        print_summary(results)

        print(f"\n✅ 批量处理完成！")
        print(f"输出目录: {args.output_dir}")
        print(f"\n所有配体的SDF文件已包含预测的pKd值")

    print("\n" + "="*70)
    print("完成")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()


