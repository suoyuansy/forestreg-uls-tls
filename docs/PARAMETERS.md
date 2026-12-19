# 参数与复现实验

## 1. 数据和运行入口

先按 [README 环境配置](../README.md#setup) 创建环境。运行根目录 main.py 默认处理 S14，演示结果在 runs/demo。使用 VS Code 的批量运行配置时，输入输出统一使用 runs/batch。下表列出手动调用各子命令的默认值。

| 参数 | 默认值 | 说明 |
|---|---|---|
| --data | 仓库同级 ForestReg | demo、cloud、register、view 使用，保留难度和样地目录 |
| --prepare | 未开启 | cloud 可紧接样地编号，空列表表示全部已就绪样地 |
| --plots | 所有完整样地 | register、view 可传一个或多个编号，例如 S14 S03 |
| --method | canopy | register 的初值算法，可选 fpfh 复现首版 |
| --out | 仓库内 runs | register 输出目录。不同实验使用不同目录 |
| --runs | runs | view、evaluate、export 读取预测的位置 |
| --truth | 无默认值 | 仅 evaluate 可用，指定公开参考 CSV |
| --show | 未开启 | view 显示可旋转的三维点云，可在配准前使用 |

从仓库根目录执行。手动指定的相对路径以终端当前目录为准。并行运行同一实验可能覆盖同名输出，建议逐样地串行。第一轮试验可以用以下命令重现，评价命令需要本地参考文件。

```powershell
conda activate forestreg
python main.py cloud --prepare S14 S02 S03 S05 S08 S09
python main.py register --method fpfh --plots S14 S02 S03 S05 S08 S09 --out runs/baseline
python main.py view --runs runs/baseline --plots S14 S02 S03 S05 S08 S09
python main.py evaluate --runs runs/baseline --truth ../ForestReg-evaluation/ground_truth.csv
```

## 2. 实现中的参数

| 源码 | 默认参数 | 影响 |
|---|---|---|
| cloud.read | 500000 点一块，0.2 m 体素 | 块大小影响峰值内存。体素太大可能抹去细树干 |
| canopy.project | 网格 0.5 m，地面开运算 9 × 9，平滑标准差 1.5 格 | 低包络近似地形，局部高差大于 1.2 m 才计入植被 |
| canopy.project | 支持度平滑 2 格，阈值 0.35，背景 4.5 格，残差平滑 0.85 格 | 降低扫描边界和采样疏密的影响 |
| canopy.correlate | 全周 2°，峰值附近各取 ±5 步，步长 0.25° 和 0.05° | 搜索绕竖轴转角和水平平移，FFT 边长上限 4096 |
| canopy.coarse | 目标插值支持度大于 0.4，至少 12 个地面格 | 取重叠格高差中位数 |
| geometry.coarse（首版） | 0.8 m，最多 12000 个点 | 决定特征描述的尺度和计算量 |
| geometry.fpfh | 2.5 / 5 倍体素的邻域 | 较小邻域对密度变化敏感，较大邻域可能跨树 |
| geometry.proposals | 60000 次，边长比 0.88 | 比例阈值过严时难以找到跨视角对应 |
| register.LEVELS | 三层，最大对应距离为体素的两倍 | 太小可能没有内点，太大可能吸附到邻树 |
| register.align | 随机种子 42 | 固定抽样和候选生成次序，跨硬件可能存在浮点差异 |
| view.draw | 种子 19，切片宽度 6 m | 只影响图，不影响配准和评价 |

两套方案的精配准采用相同参数。若修改体素尺寸，需要同步检查 ICP 最细层、绘图标签和距离阈值。变更算法后保留旧 runs 目录，避免把不同版本的预测混在一次评价中。

## 3. 结果如何解释

- init 标明实际入选的初始姿态。canopy-FFT 的 correlation 是归一化相关峰，yaw_deg 为绕竖轴的初始旋转角。height 只调整高度，identity 指输入单位矩阵，FPFH-RANSAC 来自特征候选。
- trace 中 converged 表示小步长收敛，limit 表示已达到迭代上限，degenerate 表示线性系统无法确定全部六个自由度。收敛本身不能证明配准正确。
- quality 中的 coverage 为 TLS 到 ULS 的单向几何覆盖率。不同于数据集作者定义的样地重叠率。
- 对重复树列、近似平坦地面或覆盖范围相差明显的样地，需要检查水平错位。可进一步研究树干中心约束和多个初值的自动比较，避免人工调整矩阵。
