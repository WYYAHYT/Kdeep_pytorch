import glob
import sys
from pathlib import Path

try:
    from rdkit import Chem
except ImportError:
    print("❌ 错误: 无法导入RDKit")
    print("解决方案: conda install -c conda-forge rdkit")
    sys.exit(1)

try:
    import pandas as pd
except ImportError:
    print("❌ 错误: 无法导入pandas")
    print("解决方案: pip install pandas")
    sys.exit(1)


def read_sdf_properties(sdf_file):
    """从SDF文件读取所有属性"""
    try:
        supplier = Chem.SDMolSupplier(str(sdf_file))
        mol = supplier[0]
        if mol is None:
            return None

        # 提取所有相关属性
        props = {
            'SDF_File': str(sdf_file),
            'Complex': mol.GetProp('Complex_Name') if mol.HasProp('Complex_Name') else mol.GetProp('complex_name'),
        }

        # 预测值
        if mol.HasProp('Predicted_pKd'):
            props['pKd'] = float(mol.GetProp('Predicted_pKd'))
        elif mol.HasProp('KDEEP_pKd'):
            props['pKd'] = float(mol.GetProp('KDEEP_pKd'))

        if mol.HasProp('Predicted_Ki_nM'):
            props['Ki_nM'] = float(mol.GetProp('Predicted_Ki_nM'))

        if mol.HasProp('Predicted_DeltaG_kcal_mol'):
            props['DeltaG_kcal_mol'] = float(mol.GetProp('Predicted_DeltaG_kcal_mol'))

        # 分子描述符
        if mol.HasProp('Molecular_Weight'):
            props['MW'] = float(mol.GetProp('Molecular_Weight'))

        if mol.HasProp('LogP'):
            props['LogP'] = float(mol.GetProp('LogP'))

        if mol.HasProp('TPSA'):
            props['TPSA'] = float(mol.GetProp('TPSA'))

        if mol.HasProp('HBD'):
            props['HBD'] = int(mol.GetProp('HBD'))

        if mol.HasProp('HBA'):
            props['HBA'] = int(mol.GetProp('HBA'))

        if mol.HasProp('RotatableBonds'):
            props['RotatableBonds'] = int(mol.GetProp('RotatableBonds'))

        if mol.HasProp('NumHeavyAtoms'):
            props['NumHeavyAtoms'] = int(mol.GetProp('NumHeavyAtoms'))

        if mol.HasProp('NumAromaticRings'):
            props['NumAromaticRings'] = int(mol.GetProp('NumAromaticRings'))

        if mol.HasProp('Lipinski_Violations'):
            props['Lipinski_Violations'] = int(mol.GetProp('Lipinski_Violations'))

        return props

    except Exception as e:
        print(f"⚠️  跳过文件 {sdf_file}: {e}")
        return None


def analyze_results(results_dir='results/batch', output_csv='analysis_results.csv'):
    """分析批量预测结果"""

    print("=" * 70)
    print("📊 批量预测结果分析")
    print("=" * 70)
    print()

    # 查找所有SDF文件
    sdf_pattern = f"{results_dir}/*/*.sdf"
    sdf_files = glob.glob(sdf_pattern)

    if not sdf_files:
        print(f"❌ 错误: 在 {results_dir} 目录下未找到SDF文件")
        print(f"请确保已运行批量预测并生成了结果文件")
        return

    print(f"📁 找到 {len(sdf_files)} 个SDF文件")
    print(f"📂 搜索路径: {sdf_pattern}")
    print()

    # 读取所有属性
    results = []
    for sdf_file in sdf_files:
        props = read_sdf_properties(sdf_file)
        if props:
            results.append(props)

    if not results:
        print("❌ 错误: 无法从SDF文件中读取属性")
        return

    df = pd.DataFrame(results)

    print(f"✅ 成功读取 {len(df)} 个化合物的数据")
    print()

    # ===== 基本统计 =====
    print("=" * 70)
    print("📈 结合亲和力统计")
    print("=" * 70)

    if 'pKd' in df.columns:
        print(f"\npKd:")
        print(f"  平均值:  {df['pKd'].mean():.3f}")
        print(f"  中位数:  {df['pKd'].median():.3f}")
        print(f"  范围:    {df['pKd'].min():.3f} ~ {df['pKd'].max():.3f}")
        print(f"  标准差:  {df['pKd'].std():.3f}")

    if 'Ki_nM' in df.columns:
        print(f"\nKi (nM):")
        print(f"  中位数:  {df['Ki_nM'].median():.2f}")
        print(f"  范围:    {df['Ki_nM'].min():.2f} ~ {df['Ki_nM'].max():.2f}")

    if 'DeltaG_kcal_mol' in df.columns:
        print(f"\nΔG (kcal/mol):")
        print(f"  平均值:  {df['DeltaG_kcal_mol'].mean():.3f}")
        print(f"  中位数:  {df['DeltaG_kcal_mol'].median():.3f}")
        print(f"  范围:    {df['DeltaG_kcal_mol'].min():.3f} ~ {df['DeltaG_kcal_mol'].max():.3f}")
        print(f"  标准差:  {df['DeltaG_kcal_mol'].std():.3f}")

        # 亲和力分级
        strong = len(df[df['DeltaG_kcal_mol'] < -10])
        moderate = len(df[(df['DeltaG_kcal_mol'] >= -10) & (df['DeltaG_kcal_mol'] < -8)])
        weak = len(df[df['DeltaG_kcal_mol'] >= -8])

        print(f"\n亲和力分级:")
        print(f"  强 (ΔG < -10):         {strong:3d} 个 ({100*strong/len(df):5.1f}%)")
        print(f"  中等 (-10 ≤ ΔG < -8):  {moderate:3d} 个 ({100*moderate/len(df):5.1f}%)")
        print(f"  弱 (ΔG ≥ -8):          {weak:3d} 个 ({100*weak/len(df):5.1f}%)")

    # ===== 分子性质统计 =====
    print()
    print("=" * 70)
    print("💊 分子性质统计")
    print("=" * 70)

    if 'MW' in df.columns:
        print(f"\n分子量 (Da):")
        print(f"  平均值:  {df['MW'].mean():.2f}")
        print(f"  范围:    {df['MW'].min():.2f} ~ {df['MW'].max():.2f}")

    if 'LogP' in df.columns:
        print(f"\nLogP:")
        print(f"  平均值:  {df['LogP'].mean():.2f}")
        print(f"  范围:    {df['LogP'].min():.2f} ~ {df['LogP'].max():.2f}")

    if 'TPSA' in df.columns:
        print(f"\nTPSA (Ų):")
        print(f"  平均值:  {df['TPSA'].mean():.2f}")
        print(f"  范围:    {df['TPSA'].min():.2f} ~ {df['TPSA'].max():.2f}")

    if 'Lipinski_Violations' in df.columns:
        print(f"\nLipinski's Rule of Five:")
        for i in range(5):
            count = len(df[df['Lipinski_Violations'] == i])
            print(f"  {i} 个违反:  {count:3d} 个 ({100*count/len(df):5.1f}%)")

        good_drugs = len(df[df['Lipinski_Violations'] <= 1])
        print(f"\n  ✅ 符合规则 (≤1违反): {good_drugs} 个 ({100*good_drugs/len(df):.1f}%)")

    # ===== Top化合物 =====
    print()
    print("=" * 70)
    print("🏆 Top 10 最强结合化合物 (按ΔG排序)")
    print("=" * 70)
    print()

    if 'DeltaG_kcal_mol' in df.columns:
        top_cols = ['Complex', 'pKd', 'DeltaG_kcal_mol']
        if 'Lipinski_Violations' in df.columns:
            top_cols.append('Lipinski_Violations')
        if 'MW' in df.columns:
            top_cols.append('MW')

        top10 = df.nsmallest(10, 'DeltaG_kcal_mol')[top_cols]
        print(top10.to_string(index=False))

    # ===== 符合Lipinski规则的强结合化合物 =====
    if 'Lipinski_Violations' in df.columns and 'DeltaG_kcal_mol' in df.columns:
        print()
        print("=" * 70)
        print("💎 Top 10 符合Lipinski规则的强结合化合物 (违反≤1)")
        print("=" * 70)
        print()

        lipinski_good = df[df['Lipinski_Violations'] <= 1]
        if len(lipinski_good) > 0:
            drug_cols = ['Complex', 'pKd', 'DeltaG_kcal_mol', 'MW', 'LogP', 'Lipinski_Violations']
            drug_cols = [c for c in drug_cols if c in lipinski_good.columns]

            top10_drugs = lipinski_good.nsmallest(min(10, len(lipinski_good)), 'DeltaG_kcal_mol')[drug_cols]
            print(top10_drugs.to_string(index=False))
        else:
            print("  ⚠️  没有完全符合Lipinski规则的化合物")

    # ===== 保存结果 =====
    print()
    print("=" * 70)
    print("💾 保存结果")
    print("=" * 70)
    print()

    df.to_csv(output_csv, index=False)
    print(f"✅ 完整结果已保存到: {output_csv}")
    print(f"   包含 {len(df)} 行 × {len(df.columns)} 列")
    print()

    # 保存Top10
    if 'DeltaG_kcal_mol' in df.columns:
        top10_file = output_csv.replace('.csv', '_top10.csv')
        top10.to_csv(top10_file, index=False)
        print(f"✅ Top 10 化合物已保存到: {top10_file}")

    # 保存药物类似性好的化合物
    if 'Lipinski_Violations' in df.columns:
        drug_like = df[df['Lipinski_Violations'] <= 1]
        if len(drug_like) > 0:
            drug_file = output_csv.replace('.csv', '_druglike.csv')
            drug_like.to_csv(drug_file, index=False)
            print(f"✅ 药物类似化合物已保存到: {drug_file} ({len(drug_like)} 个)")

    print()
    print("=" * 70)
    print("✅ 分析完成！")
    print("=" * 70)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='分析批量预测结果')
    parser.add_argument('--input-dir', type=str, default='results/batch',
                      help='批量预测结果目录 (默认: results/batch)')
    parser.add_argument('--output', type=str, default='analysis_results.csv',
                      help='输出CSV文件名 (默认: analysis_results.csv)')

    args = parser.parse_args()

    analyze_results(args.input_dir, args.output)

