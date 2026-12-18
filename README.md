# ForestReg ULS–TLS

森林场景跨平台激光雷达点云自动配准。输入同一样地的地基扫描 TLS 和无人机扫描 ULS，输出把 TLS 映射到 ULS 的 4 × 4 刚体矩阵。采用分块读取、体素采样、FPFH、RANSAC 和多尺度 ICP。

首轮已完成 6 个样地的输入、配准、可视化与独立评价。其余样地等待数据，尚未提交线上评测。详细运行命令见[参数及复现说明](docs/PARAMETERS.md)。

## 1. 文档入口

| 文档 | 内容 |
|---|---|
| [技术方案与计划](TECHNICAL_PLAN.md) | 原理、参数、实验顺序与验收条件 |
| [项目进度](PROGRESS.md) | 模块状态、实测记录、限制和下一步 |

## 2. 数据目录

从 [ForestReg](https://huggingface.co/datasets/lewisciro66/ForestReg) 下载点云，保留难度分组。默认目录与本仓库并列，可用命令行指定。下载未结束时只处理两份 LAS 均完整的样地。共 17 对，均属于评测集。

```text
ForestReg/LowDifficulty/S14/{TLS_norm.las,ULS_norm.las}
ForestReg/MediumDifficulty/S05/...
ForestReg/HighDifficulty/S02/...
forestreg-uls-tls/
ForestReg-evaluation/ground_truth.csv  # 仅独立评价时需要
```

## 3. 环境

在仓库根目录运行。Windows 64 位，CPU 路径，无 CUDA 依赖。

```powershell
conda env create -f environment.yml
conda activate forestreg
```

## 4. 数据与引用

数据由 Liu 等发布，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库不分发点云、参考矩阵或可直接提交的答案。不得用人工对应点或真值构造预测。

W. Liu et al., [Benchmarking ULS-TLS Point Cloud Registration Algorithms in Forest Environments](https://doi.org/10.1109/TGRS.2025.3569061), IEEE TGRS, 63, 2025. [在线评测](https://huggingface.co/spaces/lewisciro66/ForestReg-Eval)。

## 5. 检查输入与测试

```powershell
python -m forestreg.cloud
python -m forestreg.cloud --prepare S14
python -m forestreg.cloud --data ../ForestReg --prepare
python -m unittest discover -s tests
```

不带 --prepare 只读文件头。带该选项且未指定编号时，逐对处理当前已完整下载的文件。缓存保存在 cache/。

## 6. 配准

```powershell
python -m forestreg.register --plots S14
python -m forestreg.register --data ../ForestReg --out runs
```

不指定样地时处理启动时已齐全的所有样地。每个 runs/Sxx.json 单独保存输入、初始、精配准矩阵，以及匹配数量、初值来源、逐级迭代状态、覆盖率、内点 RMSE 与耗时。重跑同编号会更新该文件，比较不同实验时用不同 --out。

## 7. 点云查看

![S14 输入、初值和精配准结果](docs/assets/S14.png)

S14 的橙色是 TLS，青色是 ULS。第一列可以看见两条错开的地面，第三列两条地面基本重合。白色仅表示投影重合，仍须检查三维误差。图像由 ForestReg 点云降采样、投影和着色生成，来源及授权见第 4 节。

```powershell
python -m forestreg.view --plots S14
python -m forestreg.view --plots S14 --show
python -m forestreg.view
```

默认在 runs 中为已配准样地输出 PNG。加 --show 打开三维窗口，鼠标拖动旋转，数字 1、2、3 切换输入、粗配准和 ICP，T 和 U 分别切换地基、机载点云的显示。配准前可用 --show 查看原始输入的降采样版本。

## 8. 独立评价与提交

```powershell
python -m forestreg.evaluate --runs runs --truth ../ForestReg-evaluation/ground_truth.csv
python -m forestreg.export --runs runs
```

第一条可选，仅读取已生成的 JSON 和参考表，输出本地 evaluation.csv。没有参考表仍可运行配准、查看和导出。第二条仅在 17 个预测完整且合法时生成 submission.csv。上传前还应查看 init、退化标志和剖面，合法矩阵不保证精度。

