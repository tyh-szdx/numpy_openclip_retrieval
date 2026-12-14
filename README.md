# NumPy OpenCLIP ViT-B-32

基于 NumPy 的 OpenCLIP 图文双向检索系统

![Python](https://img.shields.io/badge/Python-3.14.1-blue)
![NumPy](https://img.shields.io/badge/NumPy-2.4.4-blue)
![Pillow](https://img.shields.io/badge/Pillow-12.2.0-green)
![Validation](https://img.shields.io/badge/Validation-PASS-brightgreen)

## 1. 项目简介

本项目为 Python 课程大项目（Project 2），目标是使用 NumPy 实现实际 OpenCLIP ViT-B-32 模型的图像与文本 Transformer 前向推理，并实现图像与文本之间的双向检索。

项目基于提供的代码框架及模型参数完成，不涉及模型重新训练。核心神经网络计算均采用 NumPy 实现，不依赖 PyTorch、TensorFlow 或 OpenCLIP 框架进行推理。

主要功能包括：

- 图像预处理与视觉特征提取；
- 文本分词与文本特征提取；
- Transformer 前向推理；
- 多头自注意力机制；
- 图文特征投影与 L2 归一化；
- 图文相似度计算；
- 对称 CLIP Loss 计算；
- 文本到图像检索（Text-to-Image）；
- 图像到文本检索（Image-to-Text）；
- 数值精度验证与检索性能评估。

## 2. 模型架构

系统采用 OpenCLIP ViT-B-32 双编码器架构，将图像与文本映射至统一的 512 维特征空间。

```mermaid
flowchart TD
    A[输入图像] --> B[图像预处理]
    B --> C[Vision Transformer]
    C --> D[图像特征投影]
    D --> E[L2 归一化]
    F[输入文本] --> G[文本分词]
    G --> H[Text Transformer]
    H --> I[文本特征投影]
    I --> J[L2 归一化]
    E --> K[图文相似度矩阵]
    J --> K
    K --> L[文本检索图像]
    K --> M[图像检索文本]
```

### 2.1 图像编码器

| 参数 | 数值 |
| --- | --- |
| 输入图像尺寸 | 224 × 224 |
| 输入通道数 | 3 |
| Patch 尺寸 | 32 × 32 |
| Patch 数量 | 49 |
| Token 序列长度 | 50 |
| 隐藏层维度 | 768 |
| Transformer 层数 | 12 |
| 注意力头数 | 12 |
| 输出特征维度 | 512 |

主要维度变化：

```text
[B, 3, 224, 224]
        ↓
[B, 49, 768]
        ↓
[B, 50, 768]
        ↓
[B, 768]
        ↓
[B, 512]
```

### 2.2 文本编码器

| 参数 | 数值 |
| --- | --- |
| 最大文本序列长度 | 77 |
| 隐藏层维度 | 512 |
| Transformer 层数 | 12 |
| 注意力头数 | 8 |
| 输出特征维度 | 512 |

主要维度变化：

```text
[B, 77]
    ↓
[B, 77, 512]
    ↓
[B, 77, 512]
    ↓
[B, 512]
```

文本编码器使用因果注意力掩码，并通过文本结束位置对应的特征完成输出投影。

### 2.3 Transformer

模型采用 Pre-Norm Transformer 结构。

多头自注意力的基本计算公式为：

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}
\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Transformer Block 的残差计算过程为：

$$
X'=X+\operatorname{MHA}(\operatorname{LN}(X))
$$

$$
Y=X'+\operatorname{MLP}(\operatorname{LN}(X'))
$$

其中，LN 表示 Layer Normalization，MHA 表示 Multi-Head Attention，MLP 表示前馈神经网络。

### 2.4 特征归一化与相似度

图像和文本编码器输出的特征均进行 L2 归一化：

$$
\hat{z}=\frac{z}{\|z\|_2}
$$

归一化后的图文特征通过矩阵乘法计算余弦相似度：

$$
S=\hat{Z}_I\hat{Z}_T^T
$$

对于文本到图像检索，按照对应文本的图像相似度进行排序；对于图像到文本检索，按照对应图像的文本相似度进行排序。

CLIP Loss 使用经过模型温度参数缩放的相似度 logits，分别计算两个检索方向的交叉熵损失并取平均值。

## 3. 项目结构

以下为完整本地项目结构。

```text
numpy-openclip-retrieval/
├── clip.py
├── image_encoder.py
├── text_encoder.py
├── preprocess_image.py
├── preprocess_text.py
├── test.py
├── requirements.txt
├── README.md
├── .gitignore
├── openclip.npz
├── data.csv
│
├── demo_data/
│   ├── cases.json
│   ├── reference.npz
│   ├── rebuild.py
│   ├── README.md
│   └── images/
│
├── docs/
│   ├── environment.md
│   └── reproduction.md
│
├── scripts/
│   ├── numerical_validation.py
│   └── retrieval_evaluation.py
│
├── results/
│   ├── logs/
│   ├── numerical/
│   ├── retrieval/
│   ├── official/
│   ├── figures/
│   └── tables/
│
└── report/
```

### 核心文件说明

| 文件 | 功能 |
| --- | --- |
| preprocess_image.py | 图像读取、尺寸调整及归一化 |
| preprocess_text.py | 文本清洗、分词及 Token 序列构建 |
| image_encoder.py | Vision Transformer 图像编码 |
| text_encoder.py | Text Transformer 文本编码 |
| clip.py | 双编码器集成、相似度及损失计算 |
| test.py | 官方样例验证与双向检索 |
| numerical_validation.py | 数值误差、向量范数及 Token 验证 |
| retrieval_evaluation.py | 双向检索指标与性能评估 |

## 4. 运行环境

以下为本项目实际测试环境。

| 环境或依赖 | 实测版本 |
| --- | --- |
| 操作系统 | Windows 11 |
| 系统架构 | AMD64 |
| Python | 3.14.1 |
| pip | 26.3 |
| NumPy | 2.4.4 |
| Pillow | 12.2.0 |
| imageio | 2.37.3 |

其中 NumPy 和 Pillow 为当前核心源码直接使用的第三方依赖。imageio 为本地环境中已安装的库，不属于当前核心推理流程的必要依赖。

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

## 5. 数据与模型准备

项目使用提供的 OpenCLIP 模型参数和官方演示数据。

### 5.1 Git LFS 模型权重获取

本项目使用 Git LFS 管理大型模型参数文件 `openclip.npz`。

该文件实际大小约为 613 MB。由于文件较大，GitHub 使用 Git LFS 存储其实际内容，普通 Git 仓库中保存的是对应的 LFS 指针信息。

首次获取项目时，需要确保本机已安装 Git LFS。

**步骤一：安装 Git LFS**

请先安装 Git LFS 客户端：

https://git-lfs.com/

安装完成后，在 PowerShell 中执行：

```powershell
git lfs install
```

**步骤二：克隆项目**

```powershell
git clone https://github.com/tyh-szdx/numpy_openclip_retrieval.git

cd numpy_openclip_retrieval
```

**步骤三：下载模型权重**

```powershell
git lfs pull
```

**步骤四：检查模型文件**

```powershell
Get-Item .\openclip.npz | Select-Object Name, Length

git lfs ls-files

git lfs fsck
```

确认 `openclip.npz` 已下载为完整模型文件。

注意：

- `openclip.npz` 实际大小约为 613 MB；
- 如果文件只有约 134 字节，说明当前获取的可能只是 Git LFS 指针，而非实际模型权重；
- 遇到这种情况，应检查 Git LFS 安装及下载状态，并重新执行 `git lfs pull`；
- `git lfs fsck` 用于检查本地 Git LFS 对象完整性。

**如果已经克隆过项目：**

不需要重新克隆，只需要在项目根目录执行：

```powershell
git lfs install
git lfs pull
```

### 5.2 官方演示数据

运行前，需要确认项目中存在以下文件：

```text
openclip.npz
data.csv
demo_data/
├── cases.json
├── reference.npz
├── rebuild.py
├── README.md
└── images/
```

其中：

- `openclip.npz`：教师提供的模型参数及相关资源；
- `data.csv`：新闻相关元数据及图片哈希清单；
- `cases.json`：官方测试样例及图文配对信息；
- `reference.npz`：教师 FP32 参考结果；
- `images/`：官方演示图像。

官方演示数据包含 10 组图文配对样本。

参考文件中的主要数组形状为：

| 数组 | 形状 |
| --- | --- |
| image_embeddings | (10, 512) |
| text_embeddings | (10, 512) |
| tokens | (10, 77) |

教师提供的 `data.csv` 包含 20,000 条新闻相关元数据记录，包括图像路径、图像 URL、标题、摘要、Caption、主题及哈希校验信息。

该文件是元数据清单，不代表本地已经保存了全部 20,000 张原始图片。

当前项目目录中保留了 10 张官方演示图片、`cases.json` 和教师提供的 `reference.npz`。10 张图片均已依据 `data.csv` 中对应记录的 SHA-256 值完成校验。

完整原始图像库及教师全量检索特征文件目前未提供或未在本地找到，因此本项目的正式数值验证和检索评估仍限定在这 10 组官方演示样本范围内。

如需检查或恢复演示图片，可在项目根目录执行：

```powershell
python demo_data/rebuild.py --help

python demo_data/rebuild.py
```

`demo_data/rebuild.py` 的当前版本只恢复缺失的演示图片，并使用 `data.csv` 中的 SHA-256 值进行完整性校验；它会保留已有的 `demo_data/cases.json` 和 `demo_data/reference.npz`，不会重新生成或覆盖这两个文件。

正常情况下，已有的 10 张图片均通过校验时，脚本不会重新下载图片。

## 6. 快速开始

以下命令均在项目根目录执行。

### 6.1 官方测试

```powershell
python test.py --check
```

该命令验证图像特征、文本特征、Token 序列、CLIP Loss 以及教师提供的双向检索样例。

当前验证集为 10 组官方精选样例（Text-to-Image 5 组、Image-to-Text 5 组），通过结果不代表完整数据集准确率。

### 6.2 文本检索图像

```powershell
python test.py --text "ice cream" --output results/official
```

程序根据输入文本计算与候选图像的相似度，并输出检索结果。

### 6.3 图像检索文本

```powershell
python test.py --image demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg --output results/official
```

程序提取输入图像特征，并从候选文本中检索相似度最高的文本。

### 6.4 数值精度验证

```powershell
python scripts/numerical_validation.py
```

结果保存至：

```text
results/numerical/
```

### 6.5 双向检索评估

```powershell
python scripts/retrieval_evaluation.py
```

结果保存至：

```text
results/retrieval/
```

## 7. 数值精度验证

使用教师提供的 FP32 参考结果，对 NumPy 实现的图像及文本编码器进行数值一致性验证。

实验样本数为 10，图像与文本输出特征维度均为 512。

### 7.1 编码器误差

| 指标 | 图像编码器 | 文本编码器 |
| --- | ---: | ---: |
| 最大绝对误差 MaxAE | 4.125759e-07 | 2.756715e-07 |
| 平均绝对误差 MAE | 5.966783e-08 | 4.442800e-08 |
| 均方根误差 RMSE | 7.792123e-08 | 5.632765e-08 |
| 相对容差 RTOL | 5e-04 | 5e-04 |
| 绝对容差 ATOL | 5e-05 | 5e-05 |
| Allclose | PASS | PASS |

两个编码器的最大绝对误差均处于 10^-7 量级，满足教师参考结果的一致性验证要求。

### 7.2 L2 归一化验证

| 指标 | 图像特征 | 文本特征 |
| --- | ---: | ---: |
| 平均范数 | 1.0000000048 | 0.9999999875 |
| 最小范数 | 0.9999999581 | 0.9999999474 |
| 最大范数 | 1.0000000840 | 1.0000000260 |
| 最大范数偏差 | 8.402716e-08 | 5.260967e-08 |
| 验证结果 | PASS | PASS |

图像与文本特征的 L2 范数均接近 1，表明特征归一化实现正确。

### 7.3 Token 一致性

| 指标 | 实测结果 |
| --- | ---: |
| Token 序列形状 | (10, 77) |
| Token 总数 | 770 |
| 不一致数量 | 0 |
| 一致率 | 100.00% |

### 7.4 参考特征余弦相似度

| 指标 | 图像特征 | 文本特征 |
| --- | ---: | ---: |
| 平均余弦相似度 | 0.999999999998 | 0.999999999999 |
| 最小余弦相似度 | 0.999999999996 | 0.999999999999 |

### 7.5 CLIP Loss

| 指标 | 实测结果 |
| --- | ---: |
| NumPy 实现 Loss | 1.292194224854e-05 |
| 参考特征计算 Loss | 1.292194224854e-05 |
| 验证结果 | PASS |

上述结果表明，在官方演示样本范围内，NumPy 实现与教师参考结果具有较高的数值一致性。

## 8. 双向检索实验

### 8.1 教师官方样例测试

| 检索方向 | 通过数量 | 样例数量 |
| --- | ---: | ---: |
| Text-to-Image | 5 | 5 |
| Image-to-Text | 5 | 5 |
| 合计 | 10 | 10 |

官方预设检索样例全部通过。

### 8.2 双向检索指标

进一步使用 10 组官方图文配对样本构建 10 × 10 相似度矩阵，分别进行两个方向的检索评估。

| 指标 | Text-to-Image | Image-to-Text |
| --- | ---: | ---: |
| 查询数量 | 10 | 10 |
| Recall@1 | 100.00% | 100.00% |
| Recall@5 | 100.00% | 100.00% |
| Recall@10 | 100.00% | 100.00% |
| MRR | 1.000000 | 1.000000 |
| Mean Rank | 1.000000 | 1.000000 |
| Median Rank | 1.000000 | 1.000000 |

上述结果仅代表 10 组官方演示样本及对应候选集合上的检索表现，不代表完整数据集准确率或模型泛化性能。

由于候选集合仅包含 10 个样本，Recall@10 的区分能力有限。

### 8.3 正负样本相似度

| 指标 | 实测结果 |
| --- | ---: |
| 正样本对数量 | 10 |
| 负样本对数量 | 90 |
| 正样本平均相似度 | 0.78218859 |
| 负样本平均相似度 | 0.54751967 |
| 平均相似度差值 | 0.23466893 |

正确配对的图文样本具有更高的平均相似度，说明模型在当前演示样本中具备有效的跨模态特征匹配能力。

### 8.4 检索耗时

基于已计算完成的特征，重复执行相似度矩阵计算及排序操作 100 次。

| 操作 | 平均耗时（ms） | 标准差（ms） |
| --- | ---: | ---: |
| 相似度矩阵计算 | 0.037765 | 0.043187 |
| 文本检索图像排序 | 0.050749 | 0.037873 |
| 图像检索文本排序 | 0.036349 | 0.016278 |

本次检索评估的模型加载及样本编码耗时为 80.5057 秒，总耗时为 80.89 秒。

矩阵计算和排序耗时不包含模型加载、图像预处理及 Transformer 特征提取，不能直接作为端到端检索延迟。

## 9. 实验结果文件

### 数值精度验证

```text
results/numerical/
├── embedding_errors.csv
├── token_validation.csv
├── validation_summary.json
└── vector_norms.csv
```

### 双向检索评估

```text
results/retrieval/
├── pair_similarities.csv
├── retrieval_metrics.csv
├── retrieval_summary.json
├── retrieval_timing.csv
├── sample_rankings.csv
├── similarity_matrix.csv
└── similarity_statistics.csv
```

### 官方测试日志

```text
results/logs/final_test_log.txt
```

### 实验图表

```text
results/figures/
├── clip_architecture.png
├── official_check.png
├── retrieval_examples.png
├── similarity_distribution.png
└── similarity_heatmap.png
```

实验脚本能够自动生成对应的结构化结果文件，便于复现、检查及课程报告分析。

## 10. 项目局限性

1. 本项目主要完成 OpenCLIP 的 NumPy 前向推理，不涉及模型训练或微调。
2. 正式数值验证及检索评估基于教师提供的 10 组官方演示样本。
3. data.csv 中包含 20,000 条元数据记录，但不等同于本地拥有 20,000 张原始图像。
4. 完整原始图像库及教师全量检索特征文件缺失，因此未完成全量数据集检索验证。
5. NumPy CPU 推理速度受硬件配置、线程设置及计算环境影响。
6. 当前检索结果不能直接推断模型在大规模数据集上的泛化性能。

## 11. 参考资料

1. Radford, A., et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.
2. Dosovitskiy, A., et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR, 2021.
3. Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.
4. OpenCLIP: https://github.com/mlfoundations/open_clip
5. NumPy Documentation: https://numpy.org/doc/
6. Pillow Documentation: https://pillow.readthedocs.io/

## 12. 项目总结

本项目使用 NumPy 完成了 OpenCLIP ViT-B-32 图像与文本编码器的前向推理，实现了统一特征空间中的图文双向检索。

在教师提供的官方演示数据上，图像与文本特征均通过 FP32 参考精度验证，Token 序列完全一致，L2 归一化及 CLIP Loss 验证通过，全部官方检索样例通过。

实验结果验证了当前 NumPy 实现的数值正确性及图文双向检索功能。

---

Python Course Project 2 · NumPy OpenCLIP Retrieval