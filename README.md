# ForestReg ULS–TLS

给定同一森林样地的地基点云 TLS 和无人机点云 ULS，自动求出 **TLS → ULS** 的 4 × 4 刚体变换矩阵，平移单位为米。首版使用分块读取、体素降采样、FPFH 特征匹配、RANSAC 和多尺度点到平面 ICP。

**从 [main.py](main.py) 开始。** 在 VS Code 中直接运行该文件会用 S14 做一次配准并出图。演示不读取真值，不会覆盖批量实验，也不会上传结果。

| 需要做什么 | 入口 |
|---|---|
| 从零安装并运行 | [环境配置](#setup) · [VS Code 设置](#vscode) · [准备数据](#data) |
| 跑一个样地 | [S14 演示](#demo) |
| 批量实验、评价和导出 | [完整命令](#workflow) · [输出目录](#files) |
| 查看算法原理与实验记录 | [技术方案](TECHNICAL_PLAN.md) · [参数说明](docs/PARAMETERS.md) · [进度表](PROGRESS.md) |

<a id="setup"></a>
## 1. 创建 Conda 环境

已验证的平台为 Windows 64 位、Python 3.10、CPU。16 GB 内存建议串行处理样地。无需 CUDA 或 Open3D。首次配置需要 [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) 和 [VS Code](https://code.visualstudio.com/)。

### 1.1 进入仓库根目录

已有项目时，打开 **Miniconda Prompt 或 Anaconda Prompt**，用自己的路径替换下面的示例。确认目录内同时有 main.py、requirements.txt 和 environment.yml。

```bat
cd /d "D:\LiDAR\forestreg-uls-tls"
dir main.py requirements.txt environment.yml
```

若尚未取得项目，在希望存放代码和数据的父目录执行以下命令。

```bat
git clone https://github.com/suoyuansy/forestreg-uls-tls.git
cd forestreg-uls-tls
```

### 1.2 安装依赖

**以下三种方法任选一种。** 在仓库根目录执行，环境只需创建一次。

**方法 A，分步安装。** 适合首次配置，能分别检查 Python 和第三方库的安装情况。

```bat
conda create -n forestreg python=3.10 pip -y
conda activate forestreg
pip install -r requirements.txt
```

**方法 B，使用环境文件。** 依赖版本与方法 A 相同。

```bat
conda env create -f environment.yml
conda activate forestreg
```

**方法 C，使用已有的本地离线包。** 仅适用于仓库根目录已有 .wheelhouse 文件夹、且 Conda 已缓存 Python 3.10 与 pip 的 Windows 电脑。GitHub 不包含这些二进制安装包。缓存缺失时选择方法 A。

```bat
conda create --offline -n forestreg python=3.10 pip -y
conda activate forestreg
pip install --no-index --find-links .wheelhouse -r requirements.txt
```

### 1.3 验证安装

```bat
conda info --envs
python -c "import sys; print(sys.executable)"
pip --version
pip check
python main.py test
```

检查 Python 和 pip 的路径都在同一个 forestreg 环境中。测试使用合成数据，无需先下载 55 GB 点云。当前版本预期 11 项测试通过。使用的核心依赖如下。

| 库 | 版本 | 用途 |
|---|---|---|
| NumPy | 2.2.6 | 坐标、体素统计、特征直方图与矩阵运算 |
| SciPy | 1.15.3 | 最近邻查询、旋转与数值计算 |
| laspy | 2.5.4 | 文件头、分块读取及坐标还原 |
| Matplotlib | 3.10.9 | 对照图与三维交互 |

<a id="vscode"></a>
## 2. 在 VS Code 中选择解释器

1. 在上一步的终端执行 `code .`，或在 VS Code 选择“文件 → 打开文件夹”，打开含 main.py 的 **forestreg-uls-tls** 文件夹。不要只打开内部的 forestreg 子目录。
2. 安装 Microsoft 的 Python 和 Python Debugger 扩展。按 Ctrl+Shift+P，执行 **Python: Select Interpreter**，选择名称为 forestreg 的 Python 3.10。若列表里没有，选择输入解释器路径，粘贴 1.3 打印的 python.exe 完整路径。
3. 关闭旧终端并新建一个集成终端。执行下面两条命令，核对所用解释器和入口。若路径仍指向 base，执行 `conda activate forestreg` 后再检查。PowerShell 如果尚未启用 Conda，可在 Miniconda Prompt 执行 `conda init powershell`，再重启 VS Code。
4. 运行时使用右上角的 **Run Python File in Terminal**，或按 Ctrl+Shift+D 使用[预设运行配置](.vscode/launch.json)。设置解释器的详细操作见 [VS Code 官方说明](https://code.visualstudio.com/docs/python/environments)。

```powershell
python -c "import sys; print(sys.executable)"
python main.py --help
```

下次打开项目只需确认解释器。所有命令在仓库根目录执行，程序统一由 main.py 启动，内部模块无需单独运行。

<a id="data"></a>
## 3. 放置点云和可选真值

在 [ForestReg 文件列表](https://huggingface.co/datasets/lewisciro66/ForestReg/tree/main) 下载数据。第一次只需进入 LowDifficulty/S14，下载 TLS_norm.las 和 ULS_norm.las，合计约 747 MB。完整评测使用 S01–S17 共 34 份 LAS，约 55.38 GB。已经下载的文件可以沿用。

```text
工作目录/
├── forestreg-uls-tls/             ← VS Code 打开这里
│   ├── main.py
│   ├── environment.yml
│   ├── requirements.txt
│   ├── forestreg/                 算法与各阶段命令
│   ├── tests/
│   └── docs/
├── ForestReg/                     默认点云目录
│   ├── LowDifficulty/
│   │   └── S14/
│   │       ├── TLS_norm.las
│   │       └── ULS_norm.las
│   ├── MediumDifficulty/
│   └── HighDifficulty/
└── ForestReg-evaluation/
    └── ground_truth.csv           仅独立评价需要
```

参考表可以从[数据仓库](https://huggingface.co/datasets/lewisciro66/ForestReg/blob/main/ground_truth.csv)单独下载。配准、绘图和导出不需要它。禁止使用真值或人工选择的对应点构造预测。

```powershell
python main.py cloud
```

输出列出完整样地编号、两侧点数与坐标范围。只到齐一份的样地会跳过，已命名为 LAS 但长度不足的文件会报错。此检查不代替下载哈希校验。若数据在其他位置，在 demo、cloud、register、view 命令中加 `--data "D:\LiDAR\ForestReg"`，路径应指向三个难度目录的共同父目录。

<a id="demo"></a>
## 4. 第一次运行 S14

打开根目录 main.py 并点击运行，等价于下列第一条命令。第二条命令在已有的演示结果上打开三维窗口，无需重新配准。

```powershell
python main.py
python main.py view --plots S14 --runs runs/demo --show
```

演示依次读取 S14、生成或复用体素缓存、粗配准、ICP 精配准，保存 [JSON 与 PNG](#files)。想一次运行并显示三维窗口，可执行 `python main.py demo --show`。运行其他步骤时，可按 F5 选择相应预设。批量预设统一使用 runs/batch。

![S14 的输入、粗配准、ICP 后对照](docs/assets/S14.png)

橙色为 TLS，青色为 ULS。上排俯视，下排为虚线之间 6 m 宽的局部剖面。S14 第一列地面分成两层，精配准后基本重合。白色只说明投影位置重合。图片由 ForestReg 点云降采样、投影和着色生成，来源见文末。

| 三维窗口操作 | 功能 |
|---|---|
| 鼠标拖动 | 旋转观察 |
| 1 / 2 / 3 | 输入、粗配准、ICP 精配准 |
| T / U | 分别切换 TLS、ULS 的显示 |

<a id="workflow"></a>
## 5. 完整实验流程

### 5.1 分块读取与缓存

```powershell
python main.py cloud --prepare S14
python main.py cloud --prepare
```

第一条处理指定样地，第二条处理当前全部完整样地。每次读取 50 万个点，在 0.2 m 体素内累加坐标及点数，跨块合并后取质心。预缓存可跳过，配准时会自动补齐。直接查看配准前的输入可执行 `python main.py view --plots S14 --runs runs/batch --show`，打开后按 1。

### 5.2 计算 TLS → ULS 变换

只选择下方一种范围运行。第一条可复现首批 6 组，第二条处理启动时所有完整样地。不同实验用不同目录，避免混用预测。

```powershell
python main.py register --plots S14 S02 S03 S05 S08 S09 --out runs/baseline
python main.py register --out runs/batch
```

FPFH 描述局部表面，RANSAC 通过匹配点提出刚体候选。程序还会比较单位矩阵和高度分位数对齐，按双向几何距离选初值。ICP 在 0.8、0.4、0.2 m 三层上迭代减小点到平面误差。实际初值来源记在 init，不能假定所有样地都采用 RANSAC 候选。

后续命令按批量目录 runs/batch 演示。若运行的是首批实验，把后续 --runs 的参数换成 runs/baseline。重跑会更新同名文件。下载期间新到齐的数据，可用 `python main.py register --plots S11 S12 --out runs/batch` 这样的命令补跑对应编号。

### 5.3 输出图像并检查

```powershell
python main.py view --runs runs/batch
python main.py view --runs runs/batch --plots S14 --show
```

第一条为已配准样地绘制 PNG，第二条查看 S14 的三维结果。观察地面和多棵树干是否同时对齐。覆盖率与内点 RMSE 采用 0.4 m 匹配距离，低残差仍可能对应错位的相邻树列。

### 5.4 独立评价，可选

```powershell
python main.py evaluate --runs runs/batch --truth ../ForestReg-evaluation/ground_truth.csv
```

评价进程读取已保存的预测和完整参考表，输出 evaluation.csv，按 raw、coarse、final 比较三阶段。RE ≤ 5° 且 TE ≤ 1 m 才算成功。wNTE 越低越好。样地尚未全部到齐时，仅统计已有预测，不能当作正式成绩。若只评价演示，将 --runs 参数换为 runs/demo。

### 5.5 导出并提交

```powershell
python main.py export --runs runs/batch
```

只有 S01–S17 的 17 个合法预测全部到齐，才会生成 runs/batch/submission.csv。每行由 id 和按行展开的 16 个矩阵元素构成。缺失样地时按提示补跑，无需补占位矩阵。人工核对后，在 [ForestReg-Eval](https://huggingface.co/spaces/lewisciro66/ForestReg-Eval) 上传 CSV 并保存评测截图。课程文档简述方法、指标和失败案例，附上截图和数据引用。

<a id="files"></a>
## 6. 输出文件与排查

| 路径或现象 | 用途或处理 |
|---|---|
| cache/*.npy | 分块降采样缓存，源文件或采样尺度变化会产生新缓存 |
| runs/demo/S14.json 和 S14.png | 直接运行 main.py 的预测和对照图 |
| runs/batch/Sxx.json | 批量预测的矩阵、初值来源、各级迭代状态及耗时 |
| runs/batch/Sxx.png | 批量对照图 |
| runs/batch/evaluation.csv | 仅本地独立评价生成 |
| runs/batch/submission.csv | 满足完整性检查后导出的提交文件 |
| ModuleNotFoundError | 检查 VS Code 解释器与终端 python、pip 是否属于同一环境 |
| No complete TLS/ULS pairs 或 Missing pair | 检查 --data、难度子目录、文件名，以及两份数据是否下载完毕 |
| Missing plots | 确认 register 的 --out 与 export 的 --runs 相同，再补齐缺失样地 |
| 只有 PNG 没有三维窗口 | 在本地桌面终端加 --show，确认没有将 MPLBACKEND 固定为 Agg |

## 7. 数据与引用

原始数据由 Liu 等发布，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仓库不分发原始点云、真值或可直接提交的答案。

W. Liu et al., [Benchmarking ULS-TLS Point Cloud Registration Algorithms in Forest Environments](https://doi.org/10.1109/TGRS.2025.3569061), IEEE Transactions on Geoscience and Remote Sensing, vol. 63, 2025.
