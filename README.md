# 🐆 IR Species Classifier

**Few-Shot Fine-Grained Species Classification in Noisy Infrared Imagery**  
UPES Minor Project 2026 — Yash Yadav · Raghuveer Singh · Vinay Rana · Shaurya Singh  
*Guide: Dr. Surbhi Saraswat, School of Computer Science*

---

## 📁 Project Structure

```
IRSpeciesClassifier/
├── app.py                    ← Streamlit web app (run this)
├── train.py                  ← Training script
├── requirements.txt          ← Python dependencies
├── best_ir_model.pth         ← Trained model weights (you generate this)
├── training_results.png      ← Auto-generated after training
├── modules/
│   ├── __init__.py
│   ├── model_loader.py       ← EfficientNet-B0 architecture + loader
│   ├── preprocess.py         ← IR preprocessing pipeline
│   └── predictor.py          ← Inference logic
└── data/
    ├── train/
    │   ├── jaguar/           ← Put training images here
    │   ├── cheetah/
    │   └── tiger/
    └── test/
        ├── jaguar/           ← Put test images here
        ├── cheetah/
        └── tiger/
```

---

## 🚀 Quick Start

### Step 1 — Clone / download the project

```bash
# If using git:
git clone <your-repo-url>
cd IRSpeciesClassifier

# Or just unzip the folder and cd into it
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note for Windows users:** If `torch` install is slow, install PyTorch manually first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### Step 4 — Add your dataset

Organise your infrared images like this:

```
data/
  train/
    jaguar/    ← all jaguar training images (.jpg / .png)
    cheetah/   ← all cheetah training images
    tiger/     ← all tiger training images
  test/
    jaguar/    ← 10 jaguar test images
    cheetah/   ← 10 cheetah test images
    tiger/     ← 10 tiger test images
```

### Step 5 — Train the model

```bash
python train.py --dataset_path data/train --test_path data/test --epochs 20
```

This will:
- Train EfficientNet-B0 for 20 epochs
- Save the best weights as `best_ir_model.pth`
- Print test accuracy and classification report
- Save `training_results.png` with accuracy/loss curves and confusion matrix

**If you already have trained weights** (`best_ir_model.pth`), skip this step.

### Step 6 — Run the web app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🎯 What the app does

| Tab | Description |
|-----|-------------|
| 🔍 Identify Species | Upload any big cat image → get Jaguar/Cheetah/Tiger prediction with confidence |
| 📊 Analytics | Session-level charts: prediction breakdown, confidence over time |
| ℹ️ About | Project info, team, tech stack |

---

## 🧠 Model Architecture

```
Input: Grayscale IR image (224 × 224 × 1)
         ↓
EfficientNet-B0 backbone (pretrained on ImageNet, adapted for 1-channel input)
         ↓
Fully-connected classifier (→ 3 classes)
         ↓
Softmax → [P(jaguar), P(cheetah), P(tiger)]
```

**Training setup:**
- Optimiser: Adam (lr = 1e-5)
- Loss: CrossEntropyLoss with class weights
- Batch size: 8
- Epochs: 20
- Augmentation: horizontal flip, vertical flip, rotation, Gaussian noise

---

## ⚠️ Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: timm` | `pip install timm` |
| `ModuleNotFoundError: cv2` | `pip install opencv-python-headless` |
| Model weights not found | Run `train.py` first, or place `best_ir_model.pth` in project root |
| CUDA out of memory | Training falls back to CPU automatically |
| App shows warning instead of prediction | Model not loaded — check Step 5 |

---

## 📊 Expected Results

| Model | Training Accuracy | Test Accuracy |
|-------|-------------------|---------------|
| Prototypical Network (Few-Shot) | ~100% | Poor (overfitting) |
| **EfficientNet-B0 (Transfer Learning)** | **~43%** | **~50%** |

Test accuracy of ~50% is realistic given the very small dataset size and domain gap between synthetic and real infrared imagery.
