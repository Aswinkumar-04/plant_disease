# ResMamba: Plant Leaf Disease Classification

A PyTorch hybrid deep learning project (**ResMamba**) that combines a **ResNet-18** convolutional backbone with a **Vision Mamba** (Visual State Space Model) branch for plant leaf disease classification across 15 PlantVillage classes.

## Architecture Overview

Implemented in [resmamba.py](resmamba.py), [resnet_branch.py](resnet_branch.py), and [vision_mamba.py](vision_mamba.py):

```text
Input Image (3 x 224 x 224)
 ├──► ResNetBranch (ResNet-18, fc -> Identity) ──────────► 512-d features ─┐
 │                                                                         ├─► Concat (640-d) ─► Linear(640, 256) + ReLU + Dropout(0.3) ─► Linear(256, 15)
 └──► VisionMamba (16x16 patches, dim=128, depth=2, SSM) ► 128-d features ─┘
```

- **ResNet Branch (`ResNetBranch`)**: Uses torchvision's `resnet18` (`ResNet18_Weights.DEFAULT` when `pretrained=True`) with `fc` replaced by `nn.Identity()` to extract 512-dimensional local spatial features.
- **Vision Mamba Branch (`VisionMamba`)**: Splits `224 x 224` images into `16 x 16` patches (`Conv2d(3, 128, kernel_size=16, stride=16)`), passes the patch sequence through 2 `VisualSSMBlock` layers (`dim=128`, `expand=2`, `state_dim=16`, depthwise `Conv1d`, selective state-space scan, and sigmoid gating), applies `LayerNorm`, and performs mean pooling to produce 128-dimensional global features.
- **Fusion & Classification (`ResMamba`)**: Concatenates both branches (`512 + 128 = 640`), projects through `Linear(640, 256) -> ReLU -> Dropout(0.3)`, and classifies into `num_classes=15`.

## Dataset & Splits

[prepare_dataset.py](prepare_dataset.py) creates stratified per-class 70% / 15% / 15% CSV splits (`seed=42`) from `PlantVillage/PlantVillage` into `data_splits/`:

| Split | File | Images |
| :--- | :--- | ---: |
| Train (70%) | `data_splits/train.csv` | 14,440 |
| Validation (15%) | `data_splits/valid.csv` | 3,089 |
| Test (15%) | `data_splits/test.csv` | 3,109 |
| **Total** | | **20,638** |

### Classes (15)
- `Pepper__bell___Bacterial_spot`
- `Pepper__bell___healthy`
- `Potato___Early_blight`
- `Potato___Late_blight`
- `Potato___healthy`
- `Tomato_Bacterial_spot`
- `Tomato_Early_blight`
- `Tomato_Late_blight`
- `Tomato_Leaf_Mold`
- `Tomato_Septoria_leaf_spot`
- `Tomato_Spider_mites_Two_spotted_spider_mite`
- `Tomato__Target_Spot`
- `Tomato__Tomato_YellowLeaf__Curl_Virus`
- `Tomato__Tomato_mosaic_virus`
- `Tomato_healthy`

> **Note:** Raw image datasets (`PlantVillage/`, `plant_doc/`), model checkpoints (`checkpoints/`, `backup/`), and cache directories (`__pycache__/`) are excluded from version control via `.gitignore`.

## Repository Structure

```text
plant_disease/
├── resmamba.py             # Hybrid ResNet-18 + VisionMamba model
├── resnet_branch.py        # ResNet-18 feature extraction branch
├── vision_mamba.py         # VisionMamba & VisualSSMBlock implementation
├── prepare_dataset.py      # Generates train/valid/test CSV splits (70/15/15)
├── train.py                # Fine-tuning pipeline with WeightedRandomSampler & AdamW
├── evaluate.py             # Evaluates checkpoint on test.csv and saves confusion matrix
├── predict.py              # Single-image CLI inference with top-3 predictions
├── check_environment.py    # Checks PyTorch, torchvision, and CUDA GPU availability
├── test_dataloader.py      # Verifies Dataset & DataLoader pipeline on data_splits/
├── test_resnet_branch.py   # Unit check for ResNetBranch
├── test_vision_mamba.py    # Unit check for VisionMamba
├── test_resmamba.py        # Unit check for ResMamba
├── test_resnet.py          # Standalone ResNet-18 load check
├── test_mamba.py           # Mamba environment check
├── check_dataset.py        # Dataset inspection helper
├── check_folders.py        # Folder inspection helper
├── check_annotations.py    # Annotation inspection helper
├── inspect_plantdoc.py     # PlantDoc inspection helper
├── analyze_labels.py       # Label analysis helper
├── data_splits/            # train.csv, valid.csv, test.csv
└── results/
    └── confusion_matrix.csv
```

## Setup

### Requirements
- Python 3.10+ (tested on Python 3.12 with CUDA)
- `torch` & `torchvision`
- `pillow`
- `numpy`
- `scikit-learn`

Install dependencies:
```bash
pip install torch torchvision pillow numpy scikit-learn
```

Verify PyTorch & GPU availability:
```bash
python check_environment.py
```

## Usage

### 1. Prepare Dataset Splits
Place the PlantVillage dataset under `PlantVillage/PlantVillage/<class_name>/` and run:
```bash
python prepare_dataset.py
```

### 2. Verify DataLoader & Model Architecture
```bash
python test_dataloader.py
python test_resmamba.py
```

### 3. Fine-Tune the Model
`train.py` loads `checkpoints/best_resmamba.pth`, applies data augmentation (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`), addresses class imbalance with `WeightedRandomSampler`, trains with `AdamW` (`lr=1e-5`, `weight_decay=1e-4`) and `ReduceLROnPlateau`, and saves the best checkpoint to `checkpoints/best_resmamba_finetuned.pth`:
```bash
python train.py
```

### 4. Evaluate on the Test Set
`evaluate.py` evaluates `checkpoints/best_resmamba.pth` on `data_splits/test.csv`, prints the test accuracy and per-class classification report, and writes `results/confusion_matrix.csv`:
```bash
python evaluate.py
```

### 5. Run Single-Image Prediction
```bash
python predict.py "path/to/leaf_image.jpg"
```
Outputs whether the leaf is `HEALTHY` or `DISEASED`, confidence score, and the top-3 predicted classes.
