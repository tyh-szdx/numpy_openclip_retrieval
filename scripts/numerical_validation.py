"""
P2 - NumPy OpenCLIP Numerical Validation

验证内容：
1. Token 编码一致性
2. 图像与文本特征误差
3. L2 向量范数
4. 浮点数容差
5. 余弦相似度
6. 对称 CLIP 损失

不修改原始模型实现，不依赖深度学习框架。
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import sys
import csv
import json
import math
import time
from pathlib import Path

import numpy as np


# ==================== 路径配置 ====================

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from test import Test

REFERENCE = ROOT / "demo_data" / "reference.npz"
OUTPUT = ROOT / "results" / "numerical"

RTOL = 5e-4
ATOL = 5e-5
NORM_ATOL = 1e-5


# ==================== 文件输出 ====================

def save_csv(filename, rows):
    """将实验结果保存为 CSV 文件。"""
    if not rows:
        return

    path = OUTPUT / filename

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# ==================== 特征误差分析 ====================

def calculate_errors(actual, reference):
    """计算预测特征与参考特征之间的误差。"""

    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    if actual.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch: "
            f"{actual.shape} vs {reference.shape}"
        )

    diff = actual - reference
    abs_diff = np.abs(diff)

    tolerance = ATOL + RTOL * np.abs(reference)
    within_tolerance = abs_diff <= tolerance

    return {
        "max_absolute_error": float(np.max(abs_diff)),
        "mean_absolute_error": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "rtol": RTOL,
        "atol": ATOL,
        "element_count": int(actual.size),
        "within_tolerance_count": int(
            np.count_nonzero(within_tolerance)
        ),
        "all_finite": bool(
            np.isfinite(actual).all()
            and np.isfinite(reference).all()
        ),
        "allclose": bool(
            np.allclose(
                actual,
                reference,
                rtol=RTOL,
                atol=ATOL
            )
        )
    }


def cosine_similarity(a, b):
    """计算两个特征向量之间的余弦相似度。"""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return float("nan")

    value = np.dot(a, b) / denominator

    return float(np.clip(value, -1.0, 1.0))


# ==================== 主实验 ====================

def main():

    start = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("NumPy OpenCLIP Numerical Validation")
    print("=" * 65)

    print(f"Project root: {ROOT}")
    print(f"Reference: {REFERENCE}")
    print(f"Output: {OUTPUT}")
    print(f"NumPy version: {np.__version__}")
    print(f"RTOL: {RTOL}")
    print(f"ATOL: {ATOL}")

    if not REFERENCE.is_file():
        raise FileNotFoundError(
            f"Reference file not found: {REFERENCE}"
        )

    # 直接调用原始 Test 类。
    # 禁止使用尚未恢复的完整图库。
    print("\nLoading model and official demo samples...")

    lab = Test(full_gallery=False)

    images = lab.demo_images
    texts = lab.demo_texts
    records = lab.demo["gallery"]

    tokens = lab.model.preprocess_text(
        [row["text"] for row in records]
    )

    with np.load(
        REFERENCE, allow_pickle=False
    ) as reference:

        ref_images = reference["image_embeddings"]
        ref_texts = reference["text_embeddings"]
        ref_tokens = reference["tokens"]

    sample_count = len(records)

    if images.shape != (sample_count, 512):
        raise ValueError(f"Invalid image shape: {images.shape}")

    if texts.shape != (sample_count, 512):
        raise ValueError(f"Invalid text shape: {texts.shape}")

    if tokens.shape != (sample_count, 77):
        raise ValueError(f"Invalid token shape: {tokens.shape}")

    if tokens.shape != ref_tokens.shape:
        raise ValueError("Token reference shape mismatch")

    print(f"Samples: {sample_count}")
    print(f"Image embeddings: {images.shape}")
    print(f"Text embeddings: {texts.shape}")
    print(f"Tokens: {tokens.shape}")

    error_rows = []
    norm_rows = []
    token_rows = []
    summary = {}

    # ==================== 1. 特征误差 ====================

    print("\n[1] Embedding numerical errors")

    for modality, actual, reference in (
        ("image", images, ref_images),
        ("text", texts, ref_texts)
    ):

        metrics = calculate_errors(actual, reference)
        summary[modality] = metrics

        print(f"\n{modality.upper()}")
        print(
            "MaxAE:",
            f"{metrics['max_absolute_error']:.10e}"
        )
        print(
            "MAE:",
            f"{metrics['mean_absolute_error']:.10e}"
        )
        print(
            "RMSE:",
            f"{metrics['rmse']:.10e}"
        )
        print("Allclose:", metrics["allclose"])

        for i in range(sample_count):

            row = {
                "modality": modality,
                "sample_index": i,
                "article_id": records[i]["article_id"]
            }

            row.update(
                calculate_errors(actual[i], reference[i])
            )

            row["cosine_similarity"] = cosine_similarity(
                actual[i], reference[i]
            )

            error_rows.append(row)

    # ==================== 2. 向量范数 ====================

    print("\n[2] L2 normalization validation")

    for modality, actual, reference in (
        ("image", images, ref_images),
        ("text", texts, ref_texts)
    ):

        norms = np.linalg.norm(
            actual.astype(np.float64), axis=1
        )

        ref_norms = np.linalg.norm(
            reference.astype(np.float64), axis=1
        )

        deviations = np.abs(norms - 1.0)

        norm_pass = bool(
            np.isfinite(norms).all()
            and np.all(deviations <= NORM_ATOL)
        )

        summary[f"{modality}_norm"] = {
            "minimum": float(norms.min()),
            "maximum": float(norms.max()),
            "mean": float(norms.mean()),
            "max_deviation": float(deviations.max()),
            "tolerance": NORM_ATOL,
            "passed": norm_pass
        }

        print(f"\n{modality.upper()}")
        print("Mean norm:", f"{norms.mean():.10f}")
        print("Min norm:", f"{norms.min():.10f}")
        print("Max norm:", f"{norms.max():.10f}")
        print(
            "Max deviation:",
            f"{deviations.max():.10e}"
        )
        print("PASS:", norm_pass)

        for i in range(sample_count):

            norm_rows.append({
                "modality": modality,
                "sample_index": i,
                "article_id": records[i]["article_id"],
                "actual_norm": float(norms[i]),
                "reference_norm": float(ref_norms[i]),
                "deviation_from_one": float(deviations[i]),
                "tolerance": NORM_ATOL,
                "passed": bool(
                    deviations[i] <= NORM_ATOL
                )
            })

    # ==================== 3. Token 一致性 ====================

    print("\n[3] Token consistency")

    token_equal = tokens == ref_tokens
    mismatch_count = int(np.count_nonzero(~token_equal))
    token_accuracy = float(np.mean(token_equal))

    summary["tokens"] = {
        "shape": list(tokens.shape),
        "dtype": str(tokens.dtype),
        "reference_dtype": str(ref_tokens.dtype),
        "total_tokens": int(tokens.size),
        "mismatch_count": mismatch_count,
        "consistency_rate": token_accuracy,
        "passed": bool(np.array_equal(tokens, ref_tokens))
    }

    print("Total tokens:", tokens.size)
    print("Mismatched tokens:", mismatch_count)
    print("Consistency:", f"{token_accuracy:.2%}")

    for i in range(sample_count):

        token_rows.append({
            "sample_index": i,
            "article_id": records[i]["article_id"],
            "token_count": int(tokens[i].size),
            "mismatch_count": int(
                np.count_nonzero(~token_equal[i])
            ),
            "consistency_rate": float(
                np.mean(token_equal[i])
            ),
            "passed": bool(np.all(token_equal[i]))
        })

    # ==================== 4. 余弦相似度 ====================

    print("\n[4] Reference cosine similarity")

    for modality in ("image", "text"):

        values = np.array([
            row["cosine_similarity"]
            for row in error_rows
            if row["modality"] == modality
        ])

        summary[f"{modality}_cosine"] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean())
        }

        print(f"{modality.upper()}")
        print("Mean cosine:", f"{values.mean():.12f}")
        print("Min cosine:", f"{values.min():.12f}")

    # ==================== 5. CLIP 损失 ====================

    print("\n[5] Symmetric CLIP loss")

    loss = float(
        lab.model.contrastive_loss(images, texts)
    )

    reference_loss = float(
        lab.model.contrastive_loss(ref_images, ref_texts)
    )

    loss_pass = bool(math.isfinite(loss) and loss >= 0)

    summary["clip_loss"] = {
        "actual": loss,
        "reference_embedding_loss": reference_loss,
        "absolute_difference": abs(loss - reference_loss),
        "finite": math.isfinite(loss),
        "non_negative": loss >= 0,
        "passed": loss_pass
    }

    print("Actual loss:", f"{loss:.12e}")
    print("Reference embedding loss:", f"{reference_loss:.12e}")
    print("PASS:", loss_pass)

    # ==================== 6. 总体验证 ====================

    summary["sample_count"] = sample_count
    summary["image_shape"] = list(images.shape)
    summary["text_shape"] = list(texts.shape)
    summary["numpy_version"] = np.__version__

    summary["overall_passed"] = bool(
        summary["image"]["allclose"]
        and summary["text"]["allclose"]
        and summary["image"]["all_finite"]
        and summary["text"]["all_finite"]
        and summary["image_norm"]["passed"]
        and summary["text_norm"]["passed"]
        and summary["tokens"]["passed"]
        and loss_pass
    )

    summary["elapsed_seconds"] = (
        time.perf_counter() - start
    )

    summary["scope"] = (
        "Official curated demo samples only; "
        "not full-dataset retrieval accuracy."
    )

    # ==================== 7. 导出实验结果 ====================

    print("\n[6] Exporting results")

    save_csv("embedding_errors.csv", error_rows)
    save_csv("vector_norms.csv", norm_rows)
    save_csv("token_validation.csv", token_rows)

    summary_path = OUTPUT / "validation_summary.json"

    with summary_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"Saved: {summary_path}")

    print("\n" + "=" * 65)
    print(
        "OVERALL:",
        "PASS" if summary["overall_passed"] else "FAIL"
    )
    print(
        "Elapsed:",
        f"{summary['elapsed_seconds']:.2f} seconds"
    )
    print("=" * 65)

    if not summary["overall_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()