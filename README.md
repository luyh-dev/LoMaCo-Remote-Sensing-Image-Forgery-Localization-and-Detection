<div align="center">

<h1>LoMaCo: Remote Sensing Image Forgery Localization and Detection via Mask-Guided Forensic Consistency Analysis</h1>

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RS-TOR](https://img.shields.io/badge/Hugging%20Face-RS--TOR-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Luy6/RS-TOR)

**[Overview](#overview) · [Dataset Preparation](#dataset-preparation) · [Getting Started](#getting-started) · [Qualitative Results](#qualitative-results)**

</div>

This is the official PyTorch repository for **LoMaCo**. Given a single remote sensing image, LoMaCo predicts a pixel-level forgery mask and an image-level probability of forgery.

## Overview

![LoMaCo architecture showing the Region-Boundary Localizer and the Reference-Guided Detector](figures/lomaco-framework.png)

When a car is removed from a road, the edited patch may look like ordinary pavement. LoMaCo uses other patches of pavement in the same image as references. It asks whether the candidate differs from those patches more than they differ from one another.

- **Region-Boundary Localizer (RB-Loc).** A PVT-v2-B2 encoder extracts features at four resolutions. DCT-based channel attention and spatial attention refine the fused features. A Transformer decoder predicts the edited region, with auxiliary boundary supervision during training.
- **Reference-Guided Detector (RGD).** The detector translates the candidate's soft mask across the image, preserving its shape and orientation. It uses RemoteCLIP features and color statistics to retrieve visually similar regions. A CNN then compares forensic features extracted from the image and its Gaussian residual. The classifier combines these regional comparisons with global features and candidate statistics.

## Dataset Preparation

We use four datasets for forgery localization and detection. Follow the links below to obtain the images and masks.

| Dataset | Description | Source |
|:--|:--|:--|
| Fake-Vaihingen | Aerial images edited with LaMa and RePaint | [FLDCF](https://github.com/littlebeen/Forgery-localization-for-remote-sensing#data-preprocessing) |
| Fake-LoveDA | Urban and rural scenes edited with LaMa and RePaint | [FLDCF](https://github.com/littlebeen/Forgery-localization-for-remote-sensing#data-preprocessing) |
| Fake-HRCUS | Inpainted satellite images, listed as `HRCUS_fake` in the code | [FECDNet](https://github.com/NjustHGWei/FECDNet) |
| **RS-TOR** | **Car and building removal in aerial images** | **[Hugging Face](https://huggingface.co/datasets/Luy6/RS-TOR)** |

### RS-TOR

![RS-TOR examples of car removal and building removal with corresponding crops and edit masks](figures/rstor-examples.png)

*From left to right, each row shows the authentic image, the edited image, the corresponding crops, and the ground-truth edit mask. The authentic image is shown for comparison. LoMaCo only needs the test image at inference time.*

<details>
<summary><b>Download RS-TOR and reproduce the paper splits</b></summary>

Download [RS-TOR.zip](https://huggingface.co/datasets/Luy6/RS-TOR/tree/main) and extract it without moving any files. Each split contains the following directories.

```text
RS-TOR/
├── train/
│   ├── real/
│   ├── real_masks/
│   ├── fake/
│   └── fake_masks/
├── val/
└── test/
```

Each mask has the same filename as its image. White pixels mark the edited region. Authentic images have empty masks.

**Split protocol.** The archive retains the original directory layout. For the paper, we grouped validation and test images by source area. Reading only the archive's `test/` folder gives a different test set. The following code reconstructs the image lists from the extracted archive and leaves the files in place.

```python
from pathlib import Path

root = Path("RS-TOR")
classes = ("real", "fake")

def images(split):
    return sorted(p for c in classes for p in (root / split / c).glob("*.png"))

# Omit training filenames that occur in both class folders.
shared = {p.name for p in (root / "train/real").glob("*.png")} & {
    p.name for p in (root / "train/fake").glob("*.png")
}
train = [p for p in images("train") if p.name not in shared]

pool = images("val") + images("test")
val = [p for p in pool if p.name.startswith(("a08_", "a23_", "a24_", "a29_", "a31_"))]
test = [p for p in pool if p.name.startswith(("a14_", "a22_", "a30_", "a32_", "a33_"))]

assert (len(train), len(val), len(test)) == (870, 198, 202)
```

</details>

## Getting Started

### Installation

Clone the repository and install the dependencies for the example below. We tested it on CPU with Python 3.12.

```bash
git clone https://github.com/everyxing/LoMaCo-Remote-Sensing-Image-Forgery-Localization-and-Detection.git LoMaCo
cd LoMaCo
python -m pip install torch==2.8.0 torchvision==0.23.0 timm==1.0.31 safetensors
```

### Run the encoder and feature fusion

Run this example from the repository root. It uses a random RGB tensor and randomly initialized weights, so you can check the feature shapes without downloading a dataset or checkpoint.

```python
import torch
from src.model.m2sformer_rs import PVTEncoder, M2SSkipConnection

encoder = PVTEncoder(weights=None).eval()
fusion = M2SSkipConnection(
    skip_channels=64, target_resolution=32, scale_branches=1,
    min_channel=64, min_resolution=8, frequency_branches=16,
    frequency_selection="top", reduction=16,
).eval()

with torch.inference_mode():
    features = encoder(torch.rand(1, 3, 256, 256))
    skips = fusion(features)

print([tuple(x.shape) for x in skips])
```

Expected output, in `(batch, channels, height, width)` order

```text
[(1, 64, 64, 64), (1, 64, 32, 32), (1, 64, 16, 16), (1, 64, 8, 8)]
```

### Training and evaluation

We first train RB-Loc with region and boundary losses. We then freeze the localizer and use its predicted soft masks to train the image classifier. During evaluation, the detector uses references retrieved from the test image itself.

The current release provides the following components.

| Component | Source |
|:--|:--|
| PVT-v2 encoder, DCT attention and feature fusion | [m2sformer_rs.py](src/model/m2sformer_rs.py) |
| Candidate extraction and within-image reference retrieval | [reference_detection.py](src/model/fldcf/reference_detection.py) |
| Forensic feature comparison and image classification | [mircd_classifier_v2.py](src/model/fldcf/mircd_classifier_v2.py) |

> [!NOTE]
> The example above runs the encoder and fusion module only. The base localizer in `m2sformer_rs.py` also contains prior and difficulty-guidance branches that LoMaCo omits. End-to-end training and evaluation require additional scripts, configuration files and trained weights that are not included in this release.

## Qualitative Results

**Small-object removal on RS-TOR**

![Four RS-TOR images with their ground-truth masks and predictions from five baselines and LoMaCo](figures/rstor-localization.png)

Each row shows an edited image, its ground-truth mask, and predictions from MVSS-Net, FLDCF, FECDNet, SparseViT, SCUNet, and **LoMaCo**. White pixels indicate the edited region in each mask.

## Acknowledgments

We thank the authors of [PVT](https://github.com/whai362/PVT), [M2SFormer](https://github.com/Inha-CVAI/M2SFormer_ICCV2025), [RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP), [FLDCF](https://github.com/littlebeen/Forgery-localization-for-remote-sensing), and [FECDNet](https://github.com/NjustHGWei/FECDNet) for sharing their code and datasets.
