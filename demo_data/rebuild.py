
"""Safely restore and verify the ten official demo images.

The existing cases.json and reference.npz are preserved.
Only missing images are restored.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_csv():
    path = PROJECT / "data.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset metadata: {path}")

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    indexed = {}
    for row in rows:
        article_id = row["article_id"]
        if article_id in indexed:
            raise ValueError(f"Duplicate article_id: {article_id}")
        indexed[article_id] = row

    return indexed


def validate_reference(path, count):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing independent reference: {path}"
        )

    with np.load(path, allow_pickle=False) as data:
        required = {
            "image_embeddings",
            "text_embeddings",
            "tokens",
        }

        if not required.issubset(data.files):
            raise ValueError(
                f"Reference missing keys: {required - set(data.files)}"
            )

        expected_shapes = {
            "image_embeddings": (count, 512),
            "text_embeddings": (count, 512),
            "tokens": (count, 77),
        }

        for key, shape in expected_shapes.items():
            if data[key].shape != shape:
                raise ValueError(
                    f"{key}: expected {shape}, got {data[key].shape}"
                )

    print("Independent reference: PASS (preserved, not regenerated)")


def verify_image(path, expected_hash):
    if not path.is_file():
        return False

    payload = path.read_bytes()

    if sha256(payload) != expected_hash:
        raise ValueError(
            f"Existing image hash mismatch: {path}\n"
            "File was not overwritten."
        )

    with Image.open(io.BytesIO(payload)) as image:
        image.verify()

    return True


def restore_image(row, target, source_root):
    expected_hash = row["image_sha256"]

    # Prefer an existing original local dataset image.
    if source_root is not None:
        relative = Path(row["image_path"])
        local = source_root / relative

        if local.is_file():
            payload = local.read_bytes()
        else:
            payload = None
    else:
        payload = None

    # Download only if the local original is unavailable.
    if payload is None:
        url = row["image_url"]
        if not url:
            raise ValueError(
                f"No image URL for {row['article_id']}"
            )

        request = Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urlopen(request, timeout=30) as response:
            payload = response.read()

    # Verify original bytes before saving.
    actual_hash = sha256(payload)

    if actual_hash != expected_hash:
        raise ValueError(
            f"SHA256 mismatch for {row['article_id']}\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}\n"
            "Image was not saved."
        )

    # Verify image integrity without re-encoding.
    with Image.open(io.BytesIO(payload)) as image:
        image.verify()

    target.parent.mkdir(parents=True, exist_ok=True)

    # Write atomically; preserve original bytes.
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(f"RESTORED: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Demo output directory",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Optional root of an existing original dataset",
    )
    args = parser.parse_args()

    output_root = args.root.resolve()
    cases_path = ROOT / "cases.json"
    reference_path = ROOT / "reference.npz"

    # Preserve and read the existing official cases.
    if not cases_path.is_file():
        raise FileNotFoundError(cases_path)

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    gallery = cases["gallery"]

    if len(gallery) != 10 or len(cases["cases"]) != 10:
        raise ValueError("Expected exactly 10 official demo pairs.")

    rows = load_csv()

    # Validate the independent reference before restoring anything.
    validate_reference(reference_path, len(gallery))

    restored = 0
    verified = 0

    for item in gallery:
        article_id = item["article_id"]

        if article_id not in rows:
            raise ValueError(
                f"Article not found in data.csv: {article_id}"
            )

        row = rows[article_id]

        # Ensure the CSV and curated case refer to the same article.
        if row["image_sha256"] == "":
            raise ValueError(f"Missing image hash: {article_id}")

        relative = Path(item["image"])

        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe image path: {relative}")

        target = output_root / relative

        if verify_image(target, row["image_sha256"]):
            print(f"VERIFIED: {article_id}")
            verified += 1
            continue

        restore_image(row, target, args.source_root)
        verified += 1
        restored += 1

    # Final validation.
    for item in gallery:
        row = rows[item["article_id"]]
        target = output_root / item["image"]

        if not verify_image(target, row["image_sha256"]):
            raise RuntimeError(f"Final image verification failed: {target}")

    print("\n========== RESTORATION SUMMARY ==========")
    print(f"Official cases: {len(cases['cases'])}")
    print(f"Verified images: {verified}")
    print(f"Newly restored: {restored}")
    print("cases.json: preserved")
    print("reference.npz: preserved")
    print("SHA256 verification: PASS")


if __name__ == "__main__":
    main()
