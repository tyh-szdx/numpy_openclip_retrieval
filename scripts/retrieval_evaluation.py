
"""
NumPy OpenCLIP ViT-B-32
Bidirectional Retrieval Evaluation

功能：
1. 文本检索图像与图像检索文本
2. Recall@K、MRR、Mean Rank、Median Rank
3. 图文余弦相似度矩阵
4. 正负样本相似度分析
5. 检索耗时统计
6. CSV、JSON 实验结果导出

注意：
当前实验基于官方 demo 的配对样本，
结果不能代表完整数据集的检索性能。
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


# ============================================================
# 1. 路径配置
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test import Test

OUTPUT = ROOT / "results" / "retrieval"
OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CSV 文件保存
# ============================================================

def save_csv(filename, headers, rows):
    path = OUTPUT / filename

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    print(f"Saved: {path}")


# ============================================================
# 3. 向量归一化
# ============================================================

def normalize(x):
    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 2:
        raise ValueError("Embeddings must be 2D.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite embeddings detected.")

    norms = np.linalg.norm(
        x, axis=1, keepdims=True
    )

    if np.any(norms <= 1e-12):
        raise ValueError("Zero-norm embedding detected.")

    return x / norms


# ============================================================
# 4. 检索排名计算
# ============================================================

def calculate_ranks(scores):
    n = scores.shape[0]

    if scores.shape != (n, n):
        raise ValueError(
            "Expected a square similarity matrix."
        )

    # 稳定降序排列，相同分数按候选原始顺序处理
    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    # 同一索引的图像与文本视为正确配对
    targets = np.arange(n)[:, None]

    ranks = (
        np.argmax(order == targets, axis=1) + 1
    )

    return ranks, order


# ============================================================
# 5. 检索指标计算
# ============================================================

def calculate_metrics(ranks):
    ranks = np.asarray(ranks)

    return {
        "Recall@1": float(np.mean(ranks <= 1)),
        "Recall@5": float(np.mean(ranks <= 5)),
        "Recall@10": float(np.mean(ranks <= 10)),
        "MRR": float(np.mean(1.0 / ranks)),
        "Mean Rank": float(np.mean(ranks)),
        "Median Rank": float(np.median(ranks)),
        "Best Rank": int(np.min(ranks)),
        "Worst Rank": int(np.max(ranks)),
        "Queries": int(len(ranks))
    }


def print_metrics(name, metrics):
    print(f"\n{name}")
    print("-" * 50)

    for key, value in metrics.items():
        if key.startswith("Recall"):
            print(f"{key}: {value * 100:.2f}%")
        elif isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


# ============================================================
# 6. 相似度统计
# ============================================================

def similarity_statistics(values):
    values = np.asarray(values)

    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values))
    }


# ============================================================
# 7. 检索耗时测试
# ============================================================

def benchmark_retrieval(images, texts, repeats=100):
    matrix_times = []
    t2i_times = []
    i2t_times = []

    # 预热
    for _ in range(5):
        scores = images @ texts.T
        calculate_ranks(scores)
        calculate_ranks(scores.T)

    for _ in range(repeats):

        start = time.perf_counter()
        scores = images @ texts.T
        matrix_times.append(
            (time.perf_counter() - start) * 1000
        )

        start = time.perf_counter()
        calculate_ranks(scores.T)
        t2i_times.append(
            (time.perf_counter() - start) * 1000
        )

        start = time.perf_counter()
        calculate_ranks(scores)
        i2t_times.append(
            (time.perf_counter() - start) * 1000
        )

    return {
        "repeats": repeats,
        "matrix_mean_ms": float(np.mean(matrix_times)),
        "matrix_std_ms": float(np.std(matrix_times)),
        "t2i_ranking_mean_ms": float(np.mean(t2i_times)),
        "t2i_ranking_std_ms": float(np.std(t2i_times)),
        "i2t_ranking_mean_ms": float(np.mean(i2t_times)),
        "i2t_ranking_std_ms": float(np.std(i2t_times))
    }


# ============================================================
# 8. 主实验
# ============================================================

def main():

    total_start = time.perf_counter()

    print("=" * 65)
    print("NumPy OpenCLIP Retrieval Evaluation")
    print("=" * 65)

    print(f"Project root: {ROOT}")
    print(f"Output: {OUTPUT}")
    print(f"NumPy version: {np.__version__}")

    # --------------------------------------------------------
    # 加载模型及官方样本
    # --------------------------------------------------------

    print("\nLoading model and official demo samples...")

    start = time.perf_counter()

    tester = Test(full_gallery=False)

    loading_time = time.perf_counter() - start

    images = normalize(tester.images)
    texts = normalize(tester.texts)

    gallery = tester.gallery

    n = len(gallery)

    if n < 2:
        raise ValueError("At least two samples required.")

    if images.shape != texts.shape:
        raise ValueError("Embedding shape mismatch.")

    if images.shape[0] != n:
        raise ValueError("Gallery size mismatch.")

    article_ids = [
        str(row["article_id"])
        for row in gallery
    ]

    if len(set(article_ids)) != n:
        raise ValueError("Duplicate article IDs detected.")

    print(f"Samples: {n}")
    print(f"Image embeddings: {images.shape}")
    print(f"Text embeddings: {texts.shape}")
    print(f"Loading and encoding: {loading_time:.4f} s")

    # --------------------------------------------------------
    # 图文相似度矩阵
    # 行：图像；列：文本
    # --------------------------------------------------------

    print("\n[1] Similarity matrix")

    scores = images @ texts.T

    print(f"Matrix shape: {scores.shape}")
    print(f"Minimum: {scores.min():.8f}")
    print(f"Maximum: {scores.max():.8f}")

    # --------------------------------------------------------
    # 双向检索
    # --------------------------------------------------------

    print("\n[2] Bidirectional retrieval metrics")

    # 文本检索图像
    t2i_ranks, t2i_order = calculate_ranks(scores.T)

    # 图像检索文本
    i2t_ranks, i2t_order = calculate_ranks(scores)

    t2i_metrics = calculate_metrics(t2i_ranks)
    i2t_metrics = calculate_metrics(i2t_ranks)

    print_metrics("TEXT-TO-IMAGE", t2i_metrics)
    print_metrics("IMAGE-TO-TEXT", i2t_metrics)

    # --------------------------------------------------------
    # 正负样本相似度
    # --------------------------------------------------------

    print("\n[3] Positive and negative similarity")

    positive = np.diag(scores)

    negative = scores[
        ~np.eye(n, dtype=bool)
    ]

    positive_stats = similarity_statistics(positive)
    negative_stats = similarity_statistics(negative)

    gap = (
        positive_stats["mean"]
        - negative_stats["mean"]
    )

    print(f"Positive pairs: {positive.size}")
    print(f"Negative pairs: {negative.size}")
    print(f"Positive mean: {positive.mean():.8f}")
    print(f"Negative mean: {negative.mean():.8f}")
    print(f"Similarity gap: {gap:.8f}")

    # --------------------------------------------------------
    # 单样本排名分析
    # --------------------------------------------------------

    print("\n[4] Per-sample ranking")

    ranking_rows = []

    for direction, matrix, ranks, order in [
        ("T2I", scores.T, t2i_ranks, t2i_order),
        ("I2T", scores, i2t_ranks, i2t_order)
    ]:
        for i in range(n):

            top1 = int(order[i, 0])

            rank = int(ranks[i])

            correct = top1 == i

            print(
                f"{direction}-{i + 1:02d}: "
                f"rank={rank}, "
                f"top1={'PASS' if correct else 'FAIL'}"
            )

            ranking_rows.append([
                direction,
                i + 1,
                article_ids[i],
                rank,
                article_ids[top1],
                float(matrix[i, i]),
                float(matrix[i, top1]),
                correct
            ])

    # --------------------------------------------------------
    # 检索计算耗时
    # --------------------------------------------------------

    print("\n[5] Retrieval benchmark")

    timing = benchmark_retrieval(
        images,
        texts,
        repeats=100
    )

    for key, value in timing.items():
        if isinstance(value, float):
            print(f"{key}: {value:.8f}")
        else:
            print(f"{key}: {value}")

    # --------------------------------------------------------
    # 实验结果导出
    # --------------------------------------------------------

    print("\n[6] Exporting results")

    metric_rows = []

    for name, metrics in [
        ("T2I", t2i_metrics),
        ("I2T", i2t_metrics)
    ]:
        for key, value in metrics.items():
            metric_rows.append([
                name, key, value
            ])

    save_csv(
        "retrieval_metrics.csv",
        ["direction", "metric", "value"],
        metric_rows
    )

    save_csv(
        "similarity_matrix.csv",
        ["image_id"] + article_ids,
        [
            [article_ids[i]] + scores[i].tolist()
            for i in range(n)
        ]
    )

    save_csv(
        "sample_rankings.csv",
        [
            "direction",
            "query_index",
            "expected_article_id",
            "correct_rank",
            "top1_article_id",
            "positive_similarity",
            "top1_similarity",
            "top1_correct"
        ],
        ranking_rows
    )

    similarity_rows = []

    for i in range(n):
        for j in range(n):
            similarity_rows.append([
                article_ids[i],
                article_ids[j],
                "positive" if i == j else "negative",
                float(scores[i, j])
            ])

    save_csv(
        "pair_similarities.csv",
        [
            "image_id",
            "text_id",
            "pair_type",
            "similarity"
        ],
        similarity_rows
    )

    save_csv(
        "similarity_statistics.csv",
        ["pair_type", "metric", "value"],
        [
            [name, key, value]
            for name, stats in [
                ("positive", positive_stats),
                ("negative", negative_stats)
            ]
            for key, value in stats.items()
        ]
    )

    save_csv(
        "retrieval_timing.csv",
        ["metric", "value"],
        list(timing.items())
    )

    elapsed = time.perf_counter() - total_start

    summary = {
        "experiment": "Bidirectional Retrieval Evaluation",
        "dataset": "Official curated demo",
        "sample_count": n,
        "embedding_dimension": int(images.shape[1]),
        "numpy_version": np.__version__,
        "ground_truth": "Same-index paired article",
        "tie_policy": "Stable candidate index order",
        "text_to_image": t2i_metrics,
        "image_to_text": i2t_metrics,
        "positive_similarity": positive_stats,
        "negative_similarity": negative_stats,
        "similarity_gap": gap,
        "loading_and_encoding_seconds": loading_time,
        "retrieval_benchmark": timing,
        "elapsed_seconds": elapsed,
        "limitations": [
            "Curated demo, not full dataset accuracy.",
            "Only same-index pairs are treated as relevant.",
            "Recall@10 is trivial for ten candidates.",
            "Ranking benchmark excludes model encoding."
        ]
    }

    summary_path = OUTPUT / "retrieval_summary.json"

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
    print("EVALUATION COMPLETED")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print("Note: Curated demo results only.")
    print("=" * 65)


if __name__ == "__main__":
    main()
