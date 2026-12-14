# 项目复现说明

## 1. 运行环境

本项目已验证的运行环境：

| 项目 | 版本 |
|---|---|
| 操作系统 | Windows 11 |
| CPU 架构 | AMD64 |
| Python | 3.14.1 |
| NumPy | 2.4.4 |
| Pillow | 12.2.0 |

建议使用 Python 3.14.1 或兼容版本。

## 2. Git LFS 模型权重获取

本项目使用 Git LFS 管理大型模型参数文件 `openclip.npz`，实际文件大小约为 613 MB。

首次获取项目时，需要确保本机已经安装 Git LFS。

### 2.1 安装 Git LFS

下载并安装 Git LFS：

https://git-lfs.com/

安装完成后，在 PowerShell 中执行：

```powershell
git lfs install
```

### 2.2 克隆项目

```powershell
git clone https://github.com/tyh-szdx/numpy_openclip_retrieval.git

cd numpy_openclip_retrieval
```

### 2.3 下载模型权重

```powershell
git lfs pull
```

该命令用于下载 Git LFS 管理的实际模型文件。

如果已经克隆过项目，无需重新克隆，只需要在项目根目录执行：

```powershell
git lfs install
git lfs pull
```

### 2.4 检查模型文件

执行：

```powershell
Get-Item .\openclip.npz | Select-Object Name, Length

git lfs ls-files

git lfs fsck
```

检查要求：

- `openclip.npz` 应为实际模型文件，大小约为 613 MB；
- `git lfs ls-files` 应能够显示模型文件；
- `git lfs fsck` 应检查通过。

注意：如果 `openclip.npz` 只有约 134 字节，说明获取的可能只是 Git LFS 指针文件，而不是实际模型权重。此时应检查 Git LFS 安装及下载状态，并重新执行 `git lfs pull`。

## 3. 必需文件

请确认项目根目录及 `demo_data/` 中保留以下文件：

```text
openclip.npz
data.csv
demo_data/
├── cases.json
├── reference.npz
├── rebuild.py
├── README.md
└── images/
    └── 10 张官方演示图片
```

其中：

- `openclip.npz`：教师提供的模型参数及相关资源；
- `data.csv`：20,000 条新闻相关元数据及图片哈希清单；
- `cases.json`：10 组官方演示检索案例；
- `reference.npz`：教师提供的独立 FP32 参考特征和 Token；
- `images/`：10 张官方演示图片。

`data.csv` 中的 20,000 条记录是元数据，不代表本地已经拥有 20,000 张原始图片。

完整原始图像库和教师全量图库特征目前未提供或未在本地找到。

## 4. 演示图片检查与恢复

先查看脚本参数：

```powershell
python demo_data/rebuild.py --help
```

检查并恢复缺失的官方演示图片：

```powershell
python demo_data/rebuild.py
```

当前版本的脚本只恢复缺失图片，并根据 `data.csv` 中的 SHA-256 值校验图片完整性。

已有的 `demo_data/cases.json` 和 `demo_data/reference.npz` 会被保留，不会重新生成或覆盖。

如果已有原始数据集目录，可指定其根目录：

```powershell
python demo_data/rebuild.py --source-root "D:\datasets"
```

指定目录应包含与 CSV 中 `image_path` 相对应的 `raw/images/` 路径结构。若缺失图片无法从本地目录找到，脚本会尝试从 CSV 记录的图片 URL 下载。

恢复完成后，脚本会输出图片校验结果及恢复汇总。

## 5. Python 语法检查

在项目根目录执行：

```powershell
python -m py_compile preprocess_image.py preprocess_text.py image_encoder.py text_encoder.py clip.py test.py demo_data/rebuild.py
```

如果命令没有报错，即表示上述文件通过 Python 语法编译检查。

## 6. 教师参考结果与官方案例验证

执行：

```powershell
python test.py --check
```

当前已验证结果包括：

- 图像和文本嵌入与教师 FP32 参考结果一致；
- Token 序列一致；
- 对称 CLIP Loss 为有限、非负值；
- 5 组 Text-to-Image 官方案例通过；
- 5 组 Image-to-Text 官方案例通过。

当前官方测试共包含 10 组精选案例、每组使用 10 个候选样本。

测试通过说明当前实现与教师参考结果在这组样本上保持一致，不代表完整数据集准确率。

## 7. 文本检索图像

执行：

```powershell
python test.py --text "ice cream" --output results
```

程序根据输入文本计算其与当前演示图库中图像的相似度，并输出检索结果。

## 8. 图像检索文本

在 PowerShell 中执行：

```powershell
$img = (Get-ChildItem .\demo_data\images -Filter *.jpg -File | Select-Object -First 1).FullName

python test.py --image "$img" --output results
```

程序提取输入图像特征，并在当前演示文本候选集合中检索相似度最高的文本。

## 9. 输出文件

检索结果保存在指定输出目录下。使用上述 `--output results` 命令时，预期目录为：

```text
results/
├── text/
│   ├── 01.jpg
│   ├── 01.txt
│   └── results.json
└── image/
    ├── 01.jpg
    ├── 01.txt
    └── results.json
```

实际生成的文件以程序运行结果为准。

数值精度验证结果保存在：

```text
results/numerical/
├── embedding_errors.csv
├── token_validation.csv
├── validation_summary.json
└── vector_norms.csv
```

双向检索评估结果保存在：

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

## 10. 数据集范围与复现限制

当前项目能够独立复现 10 组官方演示数据上的参考验证和双向检索流程。

虽然 `data.csv` 包含 20,000 条元数据记录，但完整原始图像集合及教师全量图库嵌入文件目前未提供或未在本地找到。

因此：

1. 不应将 20,000 条元数据记录描述为已下载的 20,000 张图片；
2. 当前 `--check` 的 10/10 通过结果仅适用于官方精选演示案例；
3. 当前检索结果不能解释为完整数据集准确率；
4. 全量图库检索尚未完成验证，不应将其作为已实现并通过测试的功能报告。

本项目当前验证重点为 NumPy 实现的数值正确性、教师 FP32 参考结果一致性及官方演示数据上的图文双向检索功能。