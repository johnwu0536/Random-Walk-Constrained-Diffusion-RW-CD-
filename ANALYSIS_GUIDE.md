# RW-CD 结果分析指南

## 📊 分析脚本功能

`analyze_results.py` 提供了全面的聚合物构象分析和可视化功能，包括：

### 1. 统计指标
- **回旋半径 (Radius of Gyration, Rg)**: 衡量聚合物链的紧密程度
- **端到端距离 (End-to-End Distance, Ree)**: 线性聚合物首尾节点间的距离
- **键长分布 (Bond Lengths)**: 相邻节点间的距离分布
- **键角分布 (Bond Angles)**: 相邻键之间的角度分布
- **链内距离标度 (Intrachain Distance Scaling)**: 距离随轮廓分离的变化规律

### 2. 可视化图表
- 分布对比直方图（生成 vs 参考）
- 3D构象可视化
- 链内距离标度曲线
- 综合汇总图表

### 3. 统计检验
- Kolmogorov-Smirnov (KS) 检验
- 均值和标准差比较

---

## 🚀 快速开始

### 基本用法

```bash
# 分析生成的样本（与参考数据对比）
python analyze_results.py \
    --generated samples/generated.npz \
    --reference data/polymer_linear.npz \
    --output_dir analysis_results
```

### 仅分析生成样本（无参考）

```bash
python analyze_results.py \
    --generated samples/generated.npz \
    --output_dir analysis_results
```

---

## 📁 输出文件

运行后会在输出目录生成以下文件：

| 文件名 | 内容 | 用途 |
|--------|------|------|
| `summary_figure.png` | 综合汇总图 | 论文/报告主图 |
| `rg_distribution.png` | Rg分布对比 | 详细分析 |
| `ree_distribution.png` | Ree分布对比 | 详细分析 |
| `bond_distribution.png` | 键长分布对比 | 物理有效性验证 |
| `angle_distribution.png` | 键角分布对比 | 物理有效性验证 |
| `conformations_3d.png` | 3D构象示例 | 可视化展示 |
| `intrachain_scaling.png` | 链内距离标度 | 标度行为分析 |

---

## 📈 解读结果

### 1. 回旋半径 (Rg)

**物理意义**: 聚合物链的平均尺寸

**典型值**:
- 线性聚合物（N=50, b=0.28nm）: Rg ≈ 0.6-0.8 nm
- 环状聚合物: Rg < 线性聚合物（相同N）
- 支化聚合物: Rg > 线性聚合物（相同N）

**评估标准**:
- ✅ 生成值与参考值接近（KS p-value > 0.05）
- ✅ 标准差合理（不应过小或过大）

### 2. 端到端距离 (Ree)

**物理意义**: 聚合物链的伸展程度

**关系**: Ree² ≈ 6 × Rg²（理想链）

**评估标准**:
- ✅ Ree/Rg 比值合理（约2.45）
- ✅ 分布形状与参考一致

### 3. 键长 (Bond Length)

**目标值**: 0.28 nm

**评估标准**:
- ✅ 均值接近0.28 nm（误差<1%）
- ✅ 标准差小（<0.01 nm）
- ❌ 如果偏差大，说明物理约束不足

### 4. 键角 (Bond Angle)

**典型值**: 
- 自由旋转链: 约90°
- 受限旋转链: 取决于弯曲刚度

**评估标准**:
- ✅ 分布形状与参考一致
- ✅ 无异常峰值

### 5. 链内距离标度

**理论**: ⟨R(s)⟩ ∝ s^ν

**标度指数 ν**:
- 理想链（自由旋转）: ν = 0.5
- 自避行走: ν ≈ 0.588
- 刚性链: ν → 1.0

**评估标准**:
- ✅ 标度指数与参考接近
- ✅ 曲线形状一致

---

## 🔍 常见问题诊断

### 问题1: Rg偏小
**可能原因**:
- 采样温度过低
- 排除体积约束过强
- 训练数据偏向紧密构象

**解决方案**:
- 检查训练数据分布
- 调整物理约束权重
- 增加采样温度（如果模型支持）

### 问题2: 键长偏差大
**可能原因**:
- 物理正则化权重过小
- 训练不充分
- 模型容量不足

**解决方案**:
```bash
# 增加物理正则化
python train.py --physics_reg_weight 0.05

# 使用物理引导采样
python sample.py --use_guidance --guidance_scale 0.5
```

### 问题3: 分布与参考不匹配
**可能原因**:
- 训练数据与参考数据不一致
- 模型欠拟合
- 采样步数不足

**解决方案**:
```bash
# 增加训练轮数
python train.py --num_epochs 100

# 增加采样步数
python sample.py --num_sampling_steps 50
```

### 问题4: KS检验p值很小
**解释**: p < 0.05 表示生成分布与参考分布有显著差异

**评估**:
- 如果均值和标准差接近，可能是分布形状略有差异（可接受）
- 如果均值差异大，需要改进模型

---

## 📊 完整分析流程示例

### 步骤1: 训练模型并生成样本

```bash
# 训练
python train.py \
    --data_path data/polymer_linear.npz \
    --num_epochs 50 \
    --batch_size 256

# 生成样本
python sample.py \
    --checkpoint_path checkpoints/final_model.pt \
    --num_samples 1000 \
    --data_path data/polymer_linear.npz \
    --output_path samples/generated.npz
```

### 步骤2: 运行分析

```bash
python analyze_results.py \
    --generated samples/generated.npz \
    --reference data/polymer_linear.npz \
    --output_dir analysis_results
```

### 步骤3: 查看结果

```bash
# 查看生成的图表
ls -lh analysis_results/

# 主要关注
# 1. summary_figure.png - 综合评估
# 2. rg_distribution.png - Rg分布
# 3. bond_distribution.png - 键长验证
```

### 步骤4: 解读指标

查看终端输出的统计信息：

```
=== Evaluation Report ===

Radius of Gyration:
  Generated mean: 0.604 ± 0.136
  Reference mean: 0.608 ± 0.138
  KS statistic: 0.023 (p-value: 0.456)  ← p>0.05，分布一致✅

End-to-End Distance:
  Generated mean: 1.372 ± 0.560
  Reference mean: 1.385 ± 0.571
  KS statistic: 0.019 (p-value: 0.567)  ← p>0.05，分布一致✅

Bond Lengths:
  Mean: 0.280 ± 0.000 (target: 0.280)  ← 接近目标值✅
  RMSE: 0.000  ← 误差很小✅
```

---

## 🎯 论文/报告使用建议

### 主图选择
- **Figure 1**: `summary_figure.png` - 展示全面评估
- **Figure 2**: `intrachain_scaling.png` - 展示标度行为
- **Figure 3**: `conformations_3d.png` - 展示生成质量

### 统计表格
使用分析脚本输出的统计数据制作表格：

| Metric | Generated | Reference | KS p-value |
|--------|-----------|-----------|------------|
| Rg (nm) | 0.604 ± 0.136 | 0.608 ± 0.138 | 0.456 |
| Ree (nm) | 1.372 ± 0.560 | 1.385 ± 0.571 | 0.567 |
| Bond (nm) | 0.280 ± 0.000 | 0.280 ± 0.001 | 0.892 |

### 文字描述模板

> "生成的聚合物构象系综在统计上与参考MD数据高度一致。回旋半径分布的KS检验显示p值为0.456（p>0.05），表明两个分布无显著差异。生成样本的平均Rg为0.604±0.136 nm，与参考值0.608±0.138 nm非常接近。键长分布紧密集中在目标值0.28 nm附近，RMSE仅为0.000 nm，证明了物理约束的有效性。"

---

## 🔧 自定义分析

### 添加新指标

编辑 `analyze_results.py`，添加自定义计算函数：

```python
def compute_custom_metric(coords):
    """计算自定义指标"""
    # 你的计算逻辑
    return metric_values

# 在main()中调用
custom_gen = compute_custom_metric(generated)
custom_ref = compute_custom_metric(reference)

# 绘图
plot_distribution_comparison(
    custom_gen, custom_ref,
    'Custom Metric',
    'Custom Metric Distribution',
    os.path.join(args.output_dir, 'custom_metric.png')
)
```

### 批量分析多个模型

```bash
# 创建批量分析脚本
for model in model1 model2 model3; do
    python analyze_results.py \
        --generated samples/${model}_generated.npz \
        --reference data/polymer_linear.npz \
        --output_dir analysis_results/${model}
done
```

---

## 📚 参考文献

1. **Radius of Gyration**: Rubinstein & Colby, "Polymer Physics" (2003)
2. **Flory Exponent**: Flory, "Statistical Mechanics of Chain Molecules" (1969)
3. **KS Test**: Kolmogorov-Smirnov test for distribution comparison

---

## 💡 提示

1. **样本数量**: 建议至少生成1000个样本以获得稳定的统计结果
2. **参考数据**: 确保参考数据与生成数据使用相同的拓扑和参数
3. **图表质量**: 所有图表以300 DPI保存，适合论文发表
4. **计算效率**: 分析1000个样本通常需要<1分钟

---

## 🆘 获取帮助

```bash
# 查看完整参数说明
python analyze_results.py --help

# 查看示例
python analyze_results.py --help
```

如有问题，请检查：
1. 数据文件格式是否正确（.npz格式，包含'coordinates'字段）
2. 坐标形状是否为 (n_samples, n_nodes, 3)
3. 是否安装了所需的Python包（matplotlib, numpy, scipy, seaborn）
