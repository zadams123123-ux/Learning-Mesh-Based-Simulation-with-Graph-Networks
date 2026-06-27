# Learning Mesh-Based Simulation with Graph Networks

这是 Google DeepMind [MeshGraphNets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets) 的 Windows/GPU 复现与扩展版本，围绕两个案例展开：

- `flag_simple`：用图神经网络连续预测三角网格旗帜的运动。
- `deforming_plate`：预测薄板与刚性障碍物交互过程中的网格位置和应力。

项目保留了论文的 Encode-Process-Decode 主体结构，并补充了 TensorFlow 2.10 兼容、Windows 数据下载、GPU 训练、断点续训、rollout 评估，以及“真实值 / 预测值 / 误差热力图”三联动画。

> 一句话概括：把 CAE 网格看成图，让模型学习一个数据驱动的时间推进器。模型不是只猜一张图，而是把自己的上一帧预测继续喂回去，一步一步滚出整段仿真。

![不同训练步数下的 rollout MSE 曲线](figures/rollout_mse_curve_log.png)

## 项目来源

- 原论文：Tobias Pfaff et al., *Learning Mesh-Based Simulation with Graph Networks*, ICLR 2021
- 原始代码：[google-deepmind/deepmind-research/meshgraphnets](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets)
- 原始数据：[dm-meshgraphnets](https://storage.googleapis.com/dm-meshgraphnets/index.html)
- 本仓库：[`zadams123123-ux/Learning-Mesh-Based-Simulation-with-Graph-Networks`](https://github.com/zadams123123-ux/Learning-Mesh-Based-Simulation-with-Graph-Networks)

本仓库不是 DeepMind 官方维护版本。原项目许可证见 [LICENSE](LICENSE)。

## 模型是怎样工作的

有限元或布料仿真网格天然可以表示成图：

- 网格节点是图节点。
- 三角形或四面体单元提供图的连接关系。
- 节点特征包含位置、速度、节点类型等状态。
- 边特征包含相对位置、边长和参考网格几何。

核心网络采用 Encode-Process-Decode 架构：

```text
原始网格状态
  -> MLP Encoder：把节点和边编码成隐向量
  -> GraphNet Processor：进行 15 轮局部消息传递
  -> MLP Decoder：解码每个节点的物理增量
  -> 时间积分：得到下一帧状态
```

这里的 Encoder 和 Decoder 都是 MLP；Processor 才是处理网格拓扑关系的图网络。它没有使用 CNN，因为输入不是规则像素阵列，而是不规则网格。

### flag_simple 输出

旗帜模型预测普通布料节点的三维加速度，再由当前和上一帧位置积分出下一帧节点位置。固定或边界节点仍采用数据中的约束位置。

### deforming_plate 输出

变形板扩展模型同时输出：

- 三维位置增量/加速度，用于推进节点位置。
- 标量应力增量，用于推进节点应力。

因此评估时会看到两类指标：

- `mse_pos_*`：节点位置均方误差。
- `mse_stress_*`：节点应力均方误差。

两者单位和数量级不同，不能直接横向比较大小。

## 训练、评估与可视化

### 训练模式

训练模式读取 `train.tfrecord`，用真实前后帧构造监督信号，计算 loss，并通过反向传播更新模型参数。Checkpoint 会定期保存到 `checkpoint_dir`。

```text
train = 看真实答案 -> 计算 loss -> 更新参数 -> 保存模型
```

### 评估模式

评估模式读取已经训练好的 checkpoint，从真实初始状态开始连续 rollout。参数不会更新，程序只计算误差并保存预测轨迹。

```text
eval = 载入模型 -> 连续预测 -> 和真实轨迹比较 -> 保存 rollout
```

`mse_1_steps`、`mse_10_steps`、`mse_200_steps` 表示从当前时刻向前滚动相应步数后的均方误差。预测越长，前一步误差越容易被带到下一步，因此长时 MSE 通常更大。

### 三联图

可视化脚本同时显示：

1. 数据集中的真实轨迹。
2. 模型 rollout 的预测轨迹。
3. 每个节点的预测误差热度。

热力图颜色条表示每个节点预测位置与真实位置的欧氏距离，单位与数据集 `world_pos` 一致。

## 目录结构

```text
.
|-- meshgraphnets/                 核心模型、训练、评估和绘图代码
|-- sonnet/                        本项目所需的轻量 Sonnet v1 兼容层
|-- figures/                       README 使用的小型结果图
|-- download_flag_simple.ps1       Windows 旗帜数据下载脚本
|-- download_deforming_plate.ps1   Windows 变形板数据下载脚本
|-- download_flag_simple.sh        Linux/macOS 旗帜数据下载脚本
|-- environment.yml                推荐 Conda 环境
|-- requirements.txt               Python 依赖版本
|-- GPU环境使用说明.md             Windows GPU 配置与检查说明
|-- LICENSE                        Apache License 2.0
|-- data/                          数据集和 checkpoint，本地生成，不上传 Git
`-- outputs/                       rollout 和动画，本地生成，不上传 Git
```

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `meshgraphnets/common.py` | 图数据结构、节点类型、三角形/四面体网格到图边的转换。 |
| `meshgraphnets/core_model.py` | MLP Encoder、GraphNetBlock Processor 和 MLP Decoder。 |
| `meshgraphnets/dataset.py` | 读取 `meta.json` 和 TFRecord，把整条轨迹拆成训练帧并添加目标与噪声。 |
| `meshgraphnets/normalization.py` | 在线累计均值和方差，对输入和输出做标准化。 |
| `meshgraphnets/cloth_model.py` | 构造旗帜图、计算加速度训练损失、积分得到下一帧位置。 |
| `meshgraphnets/cloth_eval.py` | 执行旗帜 rollout 并计算不同预测长度的 MSE。 |
| `meshgraphnets/run_model.py` | `flag_simple` 的训练和评估入口。 |
| `meshgraphnets/plot_cloth.py` | 绘制旗帜真实值、预测值和位置误差三联动画。 |
| `meshgraphnets/deforming_plate_model.py` | 构造变形板图，联合预测节点运动和应力。 |
| `meshgraphnets/deforming_plate_eval.py` | 执行变形板 rollout，分别计算位置和应力 MSE。 |
| `meshgraphnets/run_deforming_plate.py` | `deforming_plate` 的训练和评估入口，支持 `--seed`。 |
| `meshgraphnets/plot_deforming_plate.py` | 绘制位置误差、应力误差或预测应力三联动画。 |
| `sonnet/__init__.py` | 实现本项目需要的 `AbstractModule`、`LayerNorm`、`Sequential` 和 `nets.MLP`。 |

## 环境要求

当前已验证的 Windows GPU 环境：

- Windows 11
- Python 3.9.25
- TensorFlow 2.10.1
- NumPy 1.23.5
- Matplotlib 3.9.4
- CUDA Toolkit 11.3.1
- cuDNN 8.2.1
- NVIDIA RTX 3060 Laptop GPU

> TensorFlow 2.10 是最后一个原生支持 Windows NVIDIA GPU 的 TensorFlow 版本。更新版本通常需要 WSL2。版本搭配很有年代感，但它确实能干活。

创建基础 Conda 环境：

```bat
conda env create -f environment.yml
conda activate meshgraphnets-gpu-tf210
```

若机器尚未配置 CUDA/cuDNN，请参考 [GPU环境使用说明.md](GPU环境使用说明.md)。CPU 也能运行，但大型数据集和长训练会明显更慢。

验证环境和 GPU：

```bat
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

预期至少看到：

```text
2.10.1
[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

不要同时激活 `.venv` 和 Conda 环境。命令行前面只保留 `(meshgraphnets-gpu-tf210)` 即可，两套环境叠罗汉不会让 GPU 变成两张。

## 下载数据集

数据集体积较大，不包含在 Git 仓库中。Windows PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File .\download_flag_simple.ps1 .\data
powershell -ExecutionPolicy Bypass -File .\download_deforming_plate.ps1 .\data
```

下载后应得到：

```text
data/
|-- flag_simple/
|   |-- meta.json
|   |-- train.tfrecord
|   |-- valid.tfrecord
|   `-- test.tfrecord
`-- deforming_plate/
    |-- meta.json
    |-- train.tfrecord
    |-- valid.tfrecord
    `-- test.tfrecord
```

`meta.json` 描述字段类型、形状和轨迹长度；三个 TFRecord 的数据结构相同，只是分别用于训练、验证和测试。每条记录是一整段 CAE/物理仿真轨迹，不需要人工逐节点标注。

## flag_simple 操作

### 训练

```bat
python -m meshgraphnets.run_model --mode=train ^
  --checkpoint_dir=.\data\chk_flag ^
  --dataset_dir=.\data\flag_simple ^
  --num_training_steps=10000
```

`--num_training_steps` 表示目标总步数。如果同一个 checkpoint 目录已经训练到 10,000 步，再把目标设为 50,000，程序会从已有 checkpoint 继续训练到 50,000，而不是额外训练 50,000。

### 评估并生成 rollout

```bat
python -m meshgraphnets.run_model --mode=eval ^
  --checkpoint_dir=.\data\chk_flag ^
  --dataset_dir=.\data\flag_simple ^
  --rollout_path=.\outputs\flag_simple\rollouts\flag_10000.pkl ^
  --num_rollouts=1
```

### 查看或保存三联图

只查看：

```bat
python -m meshgraphnets.plot_cloth --rollout_path=.\outputs\flag_simple\rollouts\flag_10000.pkl
```

保存 GIF：

```bat
python -m meshgraphnets.plot_cloth ^
  --rollout_path=.\outputs\flag_simple\rollouts\flag_10000.pkl ^
  --save_path=.\outputs\flag_simple\triple_plots\flag_10000_compare.gif
```

## deforming_plate 操作

### 训练或断点续训

```bat
python -m meshgraphnets.run_deforming_plate --mode=train ^
  --checkpoint_dir=.\data\chk_deforming_plate ^
  --dataset_dir=.\data\deforming_plate ^
  --num_training_steps=100000 ^
  --seed=0
```

要续训必须继续使用同一个 `checkpoint_dir`。换一个新目录，模型就会从 Step 0 重新开始，训练日志会非常诚实地揭穿这件事。

### 评估并生成 rollout

```bat
python -m meshgraphnets.run_deforming_plate --mode=eval ^
  --checkpoint_dir=.\data\chk_deforming_plate ^
  --dataset_dir=.\data\deforming_plate ^
  --rollout_path=.\outputs\deforming_plate\rollouts\plate_100000.pkl ^
  --num_rollouts=1 ^
  --seed=0
```

### 保存三联图

位置误差：

```bat
python -m meshgraphnets.plot_deforming_plate ^
  --rollout_path=.\outputs\deforming_plate\rollouts\plate_100000.pkl ^
  --save_path=.\outputs\deforming_plate\triple_plots\plate_100000_position_error.gif ^
  --color_by=position_error
```

应力误差：

```bat
python -m meshgraphnets.plot_deforming_plate ^
  --rollout_path=.\outputs\deforming_plate\rollouts\plate_100000.pkl ^
  --save_path=.\outputs\deforming_plate\triple_plots\plate_100000_stress_error.gif ^
  --color_by=stress_error
```

预测应力：

```bat
python -m meshgraphnets.plot_deforming_plate ^
  --rollout_path=.\outputs\deforming_plate\rollouts\plate_100000.pkl ^
  --save_path=.\outputs\deforming_plate\triple_plots\plate_100000_pred_stress.gif ^
  --color_by=pred_stress
```

## Checkpoint 与输出文件

TensorFlow checkpoint 通常由多个同名前缀文件组成：

```text
model.ckpt-100000.data-00000-of-00001
model.ckpt-100000.index
model.ckpt-100000.meta
checkpoint
```

它们共同构成一个模型存档，不能只拿其中一个文件。`events.out.tfevents.*` 是 TensorBoard 日志；rollout `.pkl` 保存真实轨迹、预测轨迹和网格连接；GIF/HTML 是可视化结果。

本仓库通过 `.gitignore` 排除了 `data/`、`outputs/`、checkpoint、TFRecord 和 rollout。它们仍可保留在本地，只是不进入 Git 历史。这样源码仓库不会长成 25 GB 的“健身版 README”。

## 常见问题

### 为什么训练步数更多，某一次 loss 反而更大？

终端每 1000 步打印的通常是当前随机样本/批次 loss，不是整个验证集平均值。不同轨迹和帧的难度不同，所以单点 loss 会波动。比较模型效果应使用相同测试 split、相同 rollout 数量和同一套 MSE 指标。

### 为什么长时 rollout 误差越来越大？

训练主要监督一步预测，而 rollout 会把模型输出重新作为下一步输入。小误差会在闭环预测中逐步累积，甚至让网格发散。增加训练步数通常有帮助，但模型选择仍应以验证集长时 MSE 为准；训练更久不保证每个指标都单调变好。

### 为什么 deforming_plate 图里有圆柱和带孔/缺口的板？

圆柱属于刚性边界/障碍物，是场景几何的一部分；板的孔洞或缺口来自数据集原始网格，并非绘图脚本把板“啃掉了”。

### 为什么第 0 步也会保存 checkpoint？

TensorFlow 的训练会话启动后会保存初始参数和归一化器状态，用于恢复与记录。后续 checkpoint 才包含训练更新后的参数。

### 数据集或模型是否上传到了 GitHub？

没有。GitHub 单文件和仓库体积都不适合存放数 GB 的 TFRecord、checkpoint 或 rollout。请用下载脚本获取数据，并在本地保留训练结果；需要分发模型时可使用 GitHub Release、对象存储或支持大文件的模型仓库。

## 引用

使用本项目时，请同时引用原论文：

```bibtex
@inproceedings{pfaff2021learning,
  title={Learning Mesh-Based Simulation with Graph Networks},
  author={Pfaff, Tobias and Fortunato, Meire and Sanchez-Gonzalez, Alvaro and Battaglia, Peter W.},
  booktitle={International Conference on Learning Representations},
  year={2021}
}
```

