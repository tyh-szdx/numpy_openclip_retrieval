# Environment Configuration

## Operating Environment

| Component | Version |
|---|---|
| Operating System | Windows 11 (Build 26200) |
| Architecture | AMD64 |
| Python | 3.14.1 |
| pip | 26.3 |
| NumPy | 2.4.4 |
| Pillow | 12.2.0 |
| imageio | 2.37.3 (installed, not required by core code) |

## Installation

python -m pip install -r requirements.txt

## Implementation Constraints

The core OpenCLIP inference pipeline is implemented
using NumPy. Pillow is used for image preprocessing.

PyTorch, TensorFlow, OpenCLIP and SciPy are not
imported by the six core Python modules.

## Verified Results

- Python syntax check: PASS
- Teacher FP32 reference comparison: PASS
- Text-to-image retrieval: 5/5 PASS
- Image-to-text retrieval: 5/5 PASS
- Symmetric CLIP loss: 1.2921942248535493e-05

The retrieval results are based on 10 curated examples
with 10 candidates, not full-dataset accuracy.
