# Reproduction Guide

## 1. Environment

Recommended Python version: 3.14.1

Install dependencies:

    python -m pip install -r requirements.txt

## 2. Required Files

Place the original model weights in the project root:

    openclip.npz

Preserve the official demonstration files:

    demo_data/cases.json
    demo_data/reference.npz
    demo_data/images/

The images directory must contain the 10 official
demonstration images.

## 3. Syntax Verification

    python -m py_compile preprocess_image.py preprocess_text.py image_encoder.py text_encoder.py clip.py test.py

## 4. Reference Verification

    python test.py --check

Expected results:

- Image and text embeddings agree with the FP32 reference.
- Symmetric CLIP loss is finite and non-negative.
- All 10 curated retrieval examples pass.

## 5. Text-to-Image Retrieval

    python test.py --text "ice cream" --output results

## 6. Image-to-Text Retrieval

In PowerShell:

    $img = (Get-ChildItem .\demo_data\images -Filter *.jpg -File | Select-Object -First 1).FullName
    python test.py --image "$img" --output results

## 7. Output Files

    results/text/01.jpg
    results/text/01.txt
    results/text/results.json

    results/image/01.jpg
    results/image/01.txt
    results/image/results.json

## 8. Dataset Limitations

The original data.csv contains 20,000 metadata records.
The complete original image collection and teacher
gallery embeddings are currently unavailable.

The official demo can be reproduced independently.
Full-gallery retrieval has not yet been verified.
