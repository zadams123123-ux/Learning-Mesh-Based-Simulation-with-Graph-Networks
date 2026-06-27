# MeshGraphNets GPU 环境使用说明

## 当前可用环境

CPU 环境仍然保留：

```bat
conda activate meshgraphnets-py37
```

GPU 推荐环境是：

```bat
conda activate meshgraphnets-gpu-tf210
```

这个环境使用：

- Python 3.9
- TensorFlow 2.10.1
- CUDA Toolkit 11.3.1
- cuDNN 8.2.1
- NumPy 1.23.5
- Matplotlib 3.9.4

旧的 `meshgraphnets-gpu-py37` 也存在，但不推荐使用。它是 TensorFlow 1.15 + CUDA 10，能识别 RTX 3060，但实际 GPU 矩阵运算会出现 cuBLAS 错误，属于“看见了显卡，但不会正确使唤显卡”。

## 验证 GPU 是否可用

进入项目目录后运行：

```bat
conda activate meshgraphnets-gpu-tf210
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

如果输出里能看到类似：

```text
2.10.1
[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

说明 TensorFlow 已经能用 RTX 3060。

也可以用：

```bat
nvidia-smi
```

训练过程中如果看到 `python.exe` 出现在进程列表里，就说明训练程序正在占用 GPU。

## GPU 训练命令

不要复用 CPU 的 checkpoint 目录。建议 GPU 单独用一个目录，例如 `data\chk_gpu`：

```bat
conda activate meshgraphnets-gpu-tf210
python -m meshgraphnets.run_model --mode=train --checkpoint_dir=.\data\chk_gpu --dataset_dir=.\data\flag_simple --num_training_steps=10000
```

如果只是测试是否能跑，可以先小步数：

```bat
python -m meshgraphnets.run_model --mode=train --checkpoint_dir=.\data\chk_gpu_test --dataset_dir=.\data\flag_simple --num_training_steps=100
```

## GPU 评估 rollout

训练完成后，用同一个 GPU checkpoint 目录做 rollout：

```bat
python -m meshgraphnets.run_model --mode=eval --checkpoint_dir=.\data\chk_gpu --dataset_dir=.\data\flag_simple --rollout_path=.\data\rollout_flag_gpu.pkl --num_rollouts=1
```

注意：`rollout_path` 只是保存预测轨迹结果的文件，不是模型本体。模型本体在 `checkpoint_dir` 里。

## 保存三联图动画

```bat
python -m meshgraphnets.plot_cloth --rollout_path=.\data\rollout_flag_gpu.pkl --save_path=.\data\rollout_flag_gpu_compare.gif
```

如果只想弹窗看图：

```bat
python -m meshgraphnets.plot_cloth --rollout_path=.\data\rollout_flag_gpu.pkl
```

## 数据集是否需要重新下载

不需要。

CPU 和 GPU 环境用的是同一份数据：

```text
data\flag_simple
```

换 GPU 环境只是换运行程序的 Python/TensorFlow，不改变数据集。

## 本次配置留下的文件

为了绕开网络中断，CUDA 和 cuDNN 的 conda 包被手动下载到了：

```text
_conda_pkgs
```

这个目录大约 1GB 左右。保留它的好处是以后重装 GPU 环境不用重新下载这两个大包；如果后面想清理，需要先确认后再删除。
