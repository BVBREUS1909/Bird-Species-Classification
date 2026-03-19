# Bird Species Classification

Fine-grained image classification on the CUB-200-2011 dataset using ResNet18 with transfer learning.

## Dataset

Download CUB-200-2011 from: https://www.kaggle.com/datasets/wenewone/cub2002011

After downloading, extract and place the dataset so the directory structure looks like:

```
Bird/
├── data/
│   └── CUB_200_2011/
│       ├── images/
│       │   ├── 001.Black_footed_Albatross/
│       │   ├── 002.Laysan_Albatross/
│       │   └── ...
│       ├── images.txt
│       ├── image_class_labels.txt
│       ├── bounding_boxes.txt
│       ├── classes.txt
│       └── train_test_split.txt
├── dataloader.py
├── model.py
├── train.py
├── train_v2.py
├── evaluate.py
├── eda.py
├── visualization.py
└── requirements.txt
```

## Environment

```bash
pip install -r requirements.txt
```

## Run

```bash
# Step 1: Exploratory Data Analysis
python eda.py

# Step 2: Train baseline model (ResNet18-freeze, v1)
python train.py

# Step 3: Train improved model (ResNet18-layer4, v2)
python train_v2.py

# Step 4: Evaluate best model on test set
python evaluate.py

# Step 5: Visualise and compare training curves
python visualization.py
```

## Pipeline Overview

| Script | Description |
|---|---|
| `eda.py` | Dataset exploration: class distribution, image sizes, anomaly detection |
| `dataloader.py` | Data splitting (70/15/15) and DataLoader construction |
| `model.py` | Model definitions: BaselineCNN and ResNet18 with configurable fine-tuning |
| `train.py` | V1 training: ResNet18 with frozen backbone (only FC layer trained) |
| `train_v2.py` | V2 training: ResNet18 with layer4 + FC unfrozen, label smoothing, cosine LR |
| `evaluate.py` | Test set evaluation: accuracy, precision, recall, F1, AUC-ROC, confusion matrix |
| `visualization.py` | Compare V1 vs V2 training curves and final performance |
