# 复现说明

## 1. 运行环境

本项目已验证的环境：

- 操作系统：Windows 11
- Python：3.14.1
- NumPy：2.4.4
- Pillow：12.2.0

在项目根目录安装依赖：

```powershell
python -m pip install -r requirements.txt
```

## 2. 必需文件

请确认项目根目录及 `demo_data/` 中保留以下文件：

```text
openclip.npz
data.csv
demo_data/
├── cases.json
├── reference.npz
├── rebuild.py
└── images/
    └── 10 张官方演示图片
```

其中：

- `openclip.npz`：教师提供的模型参数及相关资源；
- `data.csv`：20,000 条新闻相关元数据及图片哈希清单；
- `cases.json`：10 组官方演示检索案例；
- `reference.npz`：教师提供的独立 FP32 参考特征和 Token；
- `images/`：10 张官方演示图片。

`data.csv` 中的 20,000 条记录是元数据，不代表本地已经拥有 20,000 张原始图片。完整原始图像库和教师全量图库特征目前未提供或未在本地找到。

## 3. 演示图片检查与恢复

先查看脚本参数：

```powershell
python demo_data/rebuild.py --help
```

检查并恢复缺失的官方演示图片：

```powershell
python demo_data/rebuild.py
```

当前版本的脚本只恢复缺失图片，并根据 `data.csv` 中的 SHA-256 值校验图片完整性。已有的 `demo_data/cases.json` 和 `demo_data/reference.npz` 会被保留，不会重新生成或覆盖。

如果已有原始数据集目录，可指定其根目录：

```powershell
python demo_data/rebuild.py --source-root "D:\datasets"
```

指定目录应包含与 CSV 中 `image_path` 相对应的 `raw/images/` 路径结构。若缺失图片无法从本地目录找到，脚本会尝试从 CSV 记录的图片 URL 下载。

## 4. Python 语法检查

在项目根目录执行：

```powershell
python -m py_compile preprocess_image.py preprocess_text.py image_encoder.py text_encoder.py clip.py test.py demo_data/rebuild.py
```

命令无报错即表示上述文件通过 Python 语法编译检查。

## 5. 教师参考结果与官方案例验证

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

当前官方测试共包含 10 组精选案例、每组使用 10 个候选样本。该结果用于验证实现和演示检索流程，不是完整数据集准确率。

## 6. 文本检索图像

执行：

```powershell
python test.py --text "ice cream" --output results
```

程序根据输入文本计算其与当前演示图库中图像的相似度，并输出检索结果。

## 7. 图像检索文本

在 PowerShell 中执行：

```powershell
$img = (Get-ChildItem .\demo_data\images -Filter *.jpg -File | Select-Object -First 1).FullName
python test.py --image "$img" --output results
```

程序提取输入图像特征，并在当前演示文本候选集合中检索相似度最高的文本。

## 8. 输出文件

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

## 9. 数据集范围与复现限制

当前项目能够独立复现 10 组官方演示数据上的参考验证和双向检索流程。

虽然 `data.csv` 包含 20,000 条元数据记录，但完整原始图像集合及教师全量图库嵌入文件目前未提供或未在本地找到。因此：

1. 不应将 20,000 条元数据记录描述为已下载的 20,000 张图片；
2. 当前 `--check` 的 10/10 通过结果仅适用于官方精选演示案例；
3. 当前检索结果不能解释为完整数据集准确率；
4. 全量图库检索尚未完成验证，不应将其作为已实现并通过测试的功能报告。
