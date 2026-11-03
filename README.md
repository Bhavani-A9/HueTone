
# HueTone ML Backend — Setup & Training Guide

## Three-Layer ML Pipeline

```
Photo Upload
     │
     ▼
┌─────────────────────────────────────┐
│  LAYER 1 — MediaPipe Face Mesh      │  Detects 468 face landmarks
│  Extracts cheek/forehead skin ROI   │  → Precise skin pixel region
└─────────────────────────────────────┘
     │ skin pixels
     ▼
┌─────────────────────────────────────┐
│  LAYER 3 — U-Net Segmentation       │  Deep learning binary mask
│  Trained on Pratheepan / ECU dataset│  → Refined skin-only pixels
└─────────────────────────────────────┘
     │ refined skin pixels
     ▼
   Mean RGB
     │
     ▼
┌─────────────────────────────────────┐
│  LAYER 2 — sklearn Classifier       │  10-class MST prediction
│  Trained on Monk Skin Tone Scale    │  → Skin tone (MST 1–10)
└─────────────────────────────────────┘
     │
     ▼
Palette Lookup → Color recommendations
```

> Each layer falls back gracefully if the model is not yet trained.
> The app works immediately using YCrCb + rule-based fallbacks.

---

## Quick Start (no trained models)

```bash
pip install flask flask-cors opencv-python numpy Pillow mediapipe
python app.py
```

Layers 2 and 3 will fall back to rule-based logic until models are trained.

---

## Full ML Setup

### Step 1 — Install all dependencies

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install flask flask-cors opencv-python numpy Pillow mediapipe \
            scikit-learn pandas joblib

# PyTorch (CPU)
pip install torch==2.2.0 torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cpu

# PyTorch (GPU/CUDA 12.1)
# pip install torch==2.2.0 torchvision==0.17.0 \
#     --index-url https://download.pytorch.org/whl/cu121
```

---

### Step 2 — Train the skin tone classifier (Layer 2)

#### Option A: Use the real Monk Skin Tone Scale dataset

1. Download from https://skintone.google/get-started
2. Prepare a CSV with columns `r, g, b, mst_class` (class = 1 to 10)
3. Run:

```bash
python train_classifier.py --data path/to/monk_skin_tone.csv
```

#### Option B: Synthetic data (works immediately, lower accuracy)

```bash
python train_classifier.py
```

This generates 3,000 synthetic samples from the 10 MST anchor colours.

**Output:** `models/tone_classifier.pkl`  and  `models/tone_scaler.pkl`

---

### Step 3 — Train the U-Net segmentation model (Layer 3)

#### Download the Pratheepan dataset

```
URL: https://web.fsktm.um.edu.my/~cschan/downloads_skin_dataset.html
```

Organise files like this:

```
data/
  pratheepan/
    images/
      image001.jpg
      image002.jpg
      ...
    masks/
      image001.png    ← binary mask, white=skin black=background
      image002.png
      ...
```

#### Run training

```bash
python train_unet.py \
  --data_dir data/pratheepan \
  --epochs 30 \
  --batch 8 \
  --lr 0.001
```

Training on CPU: ~2–4 hours for 30 epochs
Training on GPU (RTX 3060): ~15–25 minutes

**Output:** `models/unet_skin.pth`

---

### Step 4 — Start the server

```bash
python app.py
```

Check active layers at: http://localhost:5000/model-status

```json
{
  "layer1_mediapipe": { "available": true,  "description": "Face Mesh landmark detection" },
  "layer2_sklearn":   { "available": true,  "description": "Monk Skin Tone Scale 10-class classifier" },
  "layer3_unet":      { "available": true,  "description": "U-Net deep skin segmentation" }
}
```

---

## Datasets Used

| Layer | Dataset | Source | Type |
|-------|---------|--------|------|
| Layer 1 (MediaPipe) | MediaPipe Face Mesh model | Google (bundled) | Pre-trained |
| Layer 2 (sklearn) | Monk Skin Tone Scale | Google Research (2022) | Labelled RGB values, train from scratch |
| Layer 3 (U-Net) | Pratheepan | UM Faculty (2010) | Image + mask pairs, train from scratch |
| Layer 3 (U-Net) alt | ECU Skin Dataset | Edith Cowan Uni | Image + mask pairs, train from scratch |

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| POST | `/analyze` | Main analysis — returns palette + jewelry |
| GET  | `/health` | Quick health check |
| GET  | `/model-status` | Shows which ML layers are active |

---

## File Structure

```
backend_ml/
├── app.py                  ← Flask server + full ML pipeline
├── train_classifier.py     ← Layer 2 training (sklearn + MST dataset)
├── train_unet.py           ← Layer 3 training (U-Net + Pratheepan)
├── requirements.txt
├── models/                 ← Created automatically
│   ├── tone_classifier.pkl ← sklearn model (after training)
│   ├── tone_scaler.pkl     ← sklearn scaler (after training)
│   └── unet_skin.pth       ← U-Net weights (after training)
└── data/                   ← Put your datasets here
    └── pratheepan/
        ├── images/
        └── masks/
```

# HueTone
