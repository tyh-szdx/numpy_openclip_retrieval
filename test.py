"""NumPy OpenCLIP ViT-B-32: official demo checks and bidirectional retrieval.

The default gallery contains the ten supplied demonstration pairs.  The
20,000-row data.csv is metadata only; it is not a complete image gallery.
Full-gallery mode is enabled only when its metadata, precomputed embeddings,
and corresponding local images are all present and consistent.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from clip import CLIP


class FullGalleryUnavailable(RuntimeError):
    """Raised when the optional full-gallery resources are not available."""


class Test:
    def __init__(self, full_gallery=False):
        self.root = Path(__file__).resolve().parent

        demo_file = self.root / "demo_data" / "cases.json"
        reference_file = self.root / "demo_data" / "reference.npz"
        images_dir = self.root / "demo_data" / "images"
        weights_file = self.root / "openclip.npz"

        required = [demo_file, reference_file, images_dir, weights_file]
        missing = [path for path in required if not path.exists()]
        if missing:
            details = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError("缺少官方演示所需文件：\n" + details)

        # Check optional full-gallery assets before loading the 613 MB model.
        full_gallery_resources = self._find_full_gallery_resources() if full_gallery else None
        self.model = CLIP()

        with demo_file.open("r", encoding="utf-8") as f:
            self.demo = json.load(f)

        self.demo_gallery = self.demo.get("gallery", [])
        self.demo_cases = self.demo.get("cases", [])
        if len(self.demo_gallery) != 10 or len(self.demo_cases) != 10:
            raise ValueError(
                "官方演示数据结构不符合预期：需要 10 组 gallery 和 10 个 cases，"
                f"实际为 {len(self.demo_gallery)} 组和 {len(self.demo_cases)} 个。"
            )

        # Always calculate the ten demo embeddings with the NumPy implementation.
        demo_image_paths = []
        for item in self.demo_gallery:
            relative = Path(item["image"])
            image_path = (self.root / "demo_data" / relative).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"官方演示图片不存在：{image_path}")
            demo_image_paths.append(image_path)

        self.demo_images = np.concatenate(
            [self.model.encode_image(path) for path in demo_image_paths], axis=0
        )
        self.demo_texts = self.model.encode_text(
            [item["text"] for item in self.demo_gallery]
        )

        # Default mode searches only the ten official demo candidates.
        self.gallery = self.demo_gallery
        self.images = self.demo_images
        self.texts = self.demo_texts
        self.image_root = self.root / "demo_data"
        self.full_gallery = False

        if full_gallery:
            self._load_full_gallery(full_gallery_resources)

    def _find_full_gallery_resources(self):
        """Locate and preflight the optional full-gallery files without loading CLIP."""
        project_root = self.root.parent
        metadata_candidates = [
            project_root / "datasets" / "sources.csv",
            self.root / "datasets" / "sources.csv",
            self.root / "data.csv",
        ]
        metadata_file = next((p for p in metadata_candidates if p.is_file()), None)
        embedding_candidates = [
            project_root / "openclip_teacher" / "runs" / "current" / "gallery.npz",
            self.root / "openclip_teacher" / "runs" / "current" / "gallery.npz",
        ]
        embedding_file = next((p for p in embedding_candidates if p.is_file()), None)
        image_root_candidates = [project_root / "datasets", self.root / "datasets"]
        image_root = next(
            (p for p in image_root_candidates if p.is_dir() and (p / "raw" / "images").is_dir()),
            None,
        )

        missing = []
        if metadata_file is None:
            missing.append("完整图库元数据 CSV（datasets/sources.csv 或项目 data.csv）")
        if embedding_file is None:
            missing.append("教师全量图库特征 openclip_teacher/runs/current/gallery.npz")
        if image_root is None:
            missing.append("完整本地图片目录 datasets/raw/images/")

        if missing:
            details = "\n".join(f"  - {item}" for item in missing)
            raise FullGalleryUnavailable(
                "当前项目不能执行完整图库检索，缺少以下资源：\n"
                f"{details}\n\n"
                "data.csv 中的 20,000 条记录是元数据，不代表本地存在 20,000 张图片，"
                "也不能替代教师预计算的全量图像/文本特征。\n"
                "当前可正常使用 10 组官方演示图库；请不要将其结果表述为全量数据集准确率。"
            )
        return metadata_file, embedding_file, image_root

    def _load_full_gallery(self, resources):
        """Load optional full-gallery resources, failing clearly if inconsistent."""
        metadata_file, embedding_file, image_root = resources
        import csv
        import html

        with metadata_file.open("r", encoding="utf-8-sig", newline="") as f:
            source_rows = list(csv.DictReader(f))

        if not source_rows:
            raise FullGalleryUnavailable(f"完整图库元数据为空：{metadata_file}")

        gallery = []
        for row in source_rows:
            required_fields = ("article_id", "caption", "headline", "image_path", "url")
            absent = [key for key in required_fields if key not in row]
            if absent:
                raise FullGalleryUnavailable(
                    f"元数据缺少字段 {absent}：{metadata_file}"
                )
            caption = " ".join(html.unescape(row["caption"]).split())
            headline = " ".join(html.unescape(row["headline"]).split())
            gallery.append(
                {
                    "article_id": row["article_id"],
                    "image": row["image_path"],
                    "caption": caption,
                    "headline": headline,
                    "text": (caption + " " + headline).strip(),
                    "url": row["url"],
                }
            )

        with np.load(embedding_file, allow_pickle=False) as data:
            for key in ("image_embeddings", "text_embeddings"):
                if key not in data.files:
                    raise FullGalleryUnavailable(
                        f"全量特征文件缺少数组 {key}：{embedding_file}"
                    )
            images = np.asarray(data["image_embeddings"])
            texts = np.asarray(data["text_embeddings"])

        if images.ndim != 2 or texts.ndim != 2:
            raise FullGalleryUnavailable("全量图像/文本特征必须是二维矩阵。")
        if images.shape[1] != 512 or texts.shape[1] != 512:
            raise FullGalleryUnavailable(
                f"全量特征维度应为 512，实际为 {images.shape} 和 {texts.shape}。"
            )
        if images.shape[0] != len(gallery) or texts.shape[0] != len(gallery):
            raise FullGalleryUnavailable(
                "元数据与全量特征数量不一致："
                f"metadata={len(gallery)}, images={images.shape[0]}, texts={texts.shape[0]}。"
            )

        # Check every result image before advertising full-gallery retrieval.
        missing_images = []
        for item in gallery:
            image_path = image_root / item["image"]
            if not image_path.is_file():
                missing_images.append(image_path)
                if len(missing_images) >= 5:
                    break
        if missing_images:
            details = "\n".join(f"  - {p}" for p in missing_images)
            raise FullGalleryUnavailable(
                "完整图库图片文件不齐全，示例缺失路径：\n" + details
            )

        self.gallery = gallery
        self.images = images
        self.texts = texts
        self.image_root = image_root
        self.full_gallery = True
        print(f"已加载完整图库：{len(self.gallery)} 个候选。")

    def text_to_image(self, text, top_k=1):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("文本查询不能为空。")
        query = self.model.encode_text(text.strip())
        scores = self.model.similarity(self.images, query)[:, 0]
        return self.results(scores, top_k)

    def image_to_text(self, image, top_k=1):
        image_path = Path(image).expanduser()
        if not image_path.is_file():
            raise FileNotFoundError(f"输入图片不存在：{image_path}")
        query = self.model.encode_image(image_path)
        scores = self.model.similarity(query, self.texts)[0]
        return self.results(scores, top_k)

    def results(self, scores, top_k):
        if top_k < 1:
            raise ValueError("top_k 必须大于或等于 1。")
        if len(scores) != len(self.gallery):
            raise ValueError(
                f"相似度数量与图库数量不一致：{len(scores)} != {len(self.gallery)}"
            )

        output = []
        for index in self.model.rank(scores)[:top_k]:
            row = self.gallery[int(index)]
            image_path = (self.image_root / row["image"]).resolve()
            output.append(
                {
                    "score": float(scores[int(index)]),
                    "article_id": row["article_id"],
                    "image": str(image_path),
                    "caption": row["caption"],
                    "headline": row["headline"],
                    "url": row.get("url", ""),
                }
            )
        return output

    @staticmethod
    def show(results, kind):
        if not results:
            print("没有检索到结果。")
            return
        result = results[0]
        print(f"相似度：{result['score']:.6f}")
        if kind == "text":
            print("图片路径：", result["image"])
            print("Caption：", result["caption"])
            print("Headline：", result["headline"])
        else:
            print("Caption：", result["caption"])
            print("Headline：", result["headline"])
            print("图片路径：", result["image"])
        if result.get("url"):
            print("原文链接：", result["url"])

    def interact(self, output=None):
        print("直接输入文字，或粘贴图片路径。输入 q 退出。")
        while True:
            try:
                value = input("\n你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出交互模式。")
                break

            if value.lower() in ("q", "quit", "exit"):
                break
            if not value:
                continue

            if value.lower().startswith("text:"):
                kind, value = "text", value[5:].strip()
            elif value.lower().startswith("image:"):
                kind, value = "image", value[6:].strip()
            else:
                value = value.strip('"').strip("'")
                kind = "image" if Path(value).expanduser().is_file() else "text"

            value = value.strip('"').strip("'")
            try:
                results = (
                    self.text_to_image(value)
                    if kind == "text"
                    else self.image_to_text(value)
                )
                self.show(results, kind)
                if output:
                    self.save(results, Path(output) / kind)
            except (OSError, ValueError) as exc:
                print(f"本次查询失败：{exc}")

    @staticmethod
    def save(results, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for rank, result in enumerate(results, 1):
            source = Path(result["image"])
            if source.is_file():
                shutil.copy2(source, directory / f"{rank:02}.jpg")
            text = result["caption"] + "\n" + result["headline"]
            (directory / f"{rank:02}.txt").write_text(text, encoding="utf-8")
        (directory / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"检索结果已保存至：{directory.resolve()}")

    def run(self):
        """Verify the NumPy outputs against the independent ten-pair reference."""
        with np.load(self.root / "demo_data" / "reference.npz", allow_pickle=False) as ref:
            required = ("tokens", "image_embeddings", "text_embeddings")
            missing = [key for key in required if key not in ref.files]
            if missing:
                raise ValueError(f"参考文件缺少数组：{missing}")
            reference_tokens = ref["tokens"]
            reference_images = ref["image_embeddings"]
            reference_texts = ref["text_embeddings"]

        records = self.demo_gallery
        tokens = self.model.preprocess_text([row["text"] for row in records])
        np.testing.assert_array_equal(tokens, reference_tokens)
        np.testing.assert_allclose(
            self.demo_images, reference_images, rtol=5e-4, atol=5e-5
        )
        np.testing.assert_allclose(
            self.demo_texts, reference_texts, rtol=5e-4, atol=5e-5
        )
        print("PASS: image/text embeddings agree with teacher FP32 reference")

        loss = self.model.contrastive_loss(self.demo_images, self.demo_texts)
        if not math.isfinite(float(loss)) or float(loss) < 0:
            raise AssertionError(f"CLIP loss is invalid: {loss}")
        print("PASS: symmetric CLIP loss =", loss)

        # Test curated cases only against their own ten-item candidate gallery,
        # even if this Test instance was created with full-gallery mode.
        for case in self.demo_cases:
            index = int(case["query_index"])
            if not 0 <= index < len(records):
                raise ValueError(f"案例索引越界：{case['case_id']} -> {index}")
            if case["direction"] == "text_to_image":
                scores = self.model.similarity(
                    self.demo_images, self.demo_texts[index:index + 1]
                )[:, 0]
            elif case["direction"] == "image_to_text":
                scores = self.model.similarity(
                    self.demo_images[index:index + 1], self.demo_texts
                )[0]
            else:
                raise ValueError(
                    f"未知检索方向：{case['direction']} ({case['case_id']})"
                )

            order = self.model.rank(scores)
            predicted = records[int(order[0])]["article_id"]
            expected = case["expected_article_id"]
            if predicted != expected:
                raise AssertionError(
                    f"{case['case_id']} FAIL: expected {expected}, got {predicted}"
                )
            print(f"{case['case_id']} PASS {records[int(order[0])]['headline']}")

        print(
            "Passed 10/10 curated examples; 10 candidates; "
            "this is not dataset accuracy."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuned NumPy OpenCLIP image/text retrieval"
    )
    parser.add_argument("--text", help="任意文本查询")
    parser.add_argument("--image", type=Path, help="本地图片查询路径")
    parser.add_argument(
        "--full-gallery",
        action="store_true",
        help="使用完整图库；必须具备完整图片、元数据及教师预计算特征",
    )
    parser.add_argument("--output", type=Path, help="导出检索结果的目录")
    parser.add_argument("--interactive", action="store_true", help="进入交互模式")
    parser.add_argument("--check", action="store_true", help="运行参考验证和十组官方检索案例")
    parser.add_argument("--top-k", type=int, default=1, help="返回前 K 个结果，默认 1")
    args = parser.parse_args()

    if args.text is not None and not args.text.strip():
        parser.error("--text 不能为空。")
    if args.top_k < 1:
        parser.error("--top-k 必须大于或等于 1。")

    interactive = args.interactive or (
        not args.check and args.text is None and args.image is None
    )

    try:
        if interactive:
            print("正在加载模型和图片库……", flush=True)
        lab = Test(full_gallery=args.full_gallery)

        if args.text is not None:
            results = lab.text_to_image(args.text, top_k=args.top_k)
            lab.show(results, "text")
            if args.output:
                lab.save(results, args.output / "text")

        if args.image is not None:
            results = lab.image_to_text(args.image, top_k=args.top_k)
            lab.show(results, "image")
            if args.output:
                lab.save(results, args.output / "image")

        if args.check:
            lab.run()

        if interactive:
            lab.interact(args.output)

    except FullGalleryUnavailable as exc:
        print("\n完整图库检索暂不可用：\n" + str(exc))
        return 2
    except NotImplementedError as exc:
        print("请先补全对应代码步骤，再重新运行：", exc)
        return 2
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        print(f"\n运行失败：{exc}")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
