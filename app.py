"""
HueTone — ML-Upgraded Backend
==============================
Three-layer ML pipeline:
  Layer 1 → MediaPipe Face Mesh   : precise face landmark detection
  Layer 2 → scikit-learn classifier: Monk Skin Tone Scale (10-class) skin tone
  Layer 3 → U-Net segmentation    : deep-learning skin pixel mask (optional GPU)

Falls back gracefully if models are not yet trained/loaded.
"""

import os, io, base64, logging, colorsys, pickle
from pathlib import Path

import cv2
import numpy as np
import colorsys
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── MediaPipe ──────────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    MP_AVAILABLE = True
    mp_face_mesh = mp.solutions.face_mesh
except ImportError:
    MP_AVAILABLE = False
    logging.warning("mediapipe not installed — falling back to YCrCb skin detection")

# ── scikit-learn ───────────────────────────────────────────────────────────
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    import joblib
    SKL_AVAILABLE = True
except ImportError:
    SKL_AVAILABLE = False
    logging.warning("scikit-learn not installed — falling back to brightness thresholds")

# ── PyTorch U-Net ──────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logging.warning("PyTorch not installed — U-Net segmentation disabled")

# ─────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════
#  LAYER 3 — U-Net skin segmentation model definition
# ══════════════════════════════════════════════════════════════════════════

class DoubleConv(nn.Module):
    """Two consecutive Conv→BN→ReLU blocks (U-Net building block)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    """
    Lightweight U-Net for binary skin segmentation.
    Input : (B, 3, 256, 256) RGB image normalised to [0,1]
    Output: (B, 1, 256, 256) skin probability map
    
    Architecture follows the original Ronneberger et al. 2015 paper,
    scaled down (64 base filters) for CPU inference.
    Designed to be trained on Pratheepan or ECU dataset.
    """
    def __init__(self, base=64):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(3,   base)
        self.enc2 = DoubleConv(base,   base*2)
        self.enc3 = DoubleConv(base*2, base*4)
        self.enc4 = DoubleConv(base*4, base*8)
        self.pool = nn.MaxPool2d(2)
        # Bottleneck
        self.bottleneck = DoubleConv(base*8, base*16)
        # Decoder
        self.up4   = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.dec4  = DoubleConv(base*16, base*8)
        self.up3   = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3  = DoubleConv(base*8, base*4)
        self.up2   = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2  = DoubleConv(base*4, base*2)
        self.up1   = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1  = DoubleConv(base*2, base)
        self.out   = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.out(d1))


# ══════════════════════════════════════════════════════════════════════════
#  MODEL LOADERS
# ══════════════════════════════════════════════════════════════════════════

def load_unet():
    """Load U-Net weights if saved model exists, else return architecture only."""
    if not TORCH_AVAILABLE:
        return None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(base=64).to(device)
    weights_path = MODEL_DIR / "unet_skin.pth"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
        logger.info("U-Net weights loaded from %s", weights_path)
    else:
        logger.warning(
            "U-Net weights not found at %s. "
            "Train the model first (see train_unet.py). "
            "Falling back to YCrCb masking.", weights_path
        )
        return None, device
    return model, device


def load_sklearn_classifier():
    """Load scikit-learn tone classifier + scaler if saved, else return None."""
    if not SKL_AVAILABLE:
        return None, None
    clf_path   = MODEL_DIR / "tone_classifier.pkl"
    scaler_path = MODEL_DIR / "tone_scaler.pkl"
    if clf_path.exists() and scaler_path.exists():
        clf    = joblib.load(clf_path)
        scaler = joblib.load(scaler_path)
        logger.info("scikit-learn classifier loaded")
        return clf, scaler
    else:
        logger.warning(
            "Classifier not found. "
            "Run train_classifier.py with Monk Skin Tone Scale dataset first."
        )
        return None, None


# Initialise models at startup
UNET_MODEL, UNET_DEVICE = load_unet()
SKL_CLASSIFIER, SKL_SCALER = load_sklearn_classifier()


# ══════════════════════════════════════════════════════════════════════════
#  LAYER 1 — MediaPipe Face Mesh  →  extract face ROI landmarks
# ══════════════════════════════════════════════════════════════════════════

# Cheek landmark indices from MediaPipe 468-point face mesh
# Left cheek: 50,101,118,123,147 | Right cheek: 280,330,347,352,376
CHEEK_LANDMARKS = [50, 101, 118, 123, 147, 280, 330, 347, 352, 376]

def extract_face_roi_mediapipe(image_rgb: np.ndarray):
    """
    Use MediaPipe Face Mesh to detect face landmarks and extract
    a reliable skin region (cheeks + forehead) for colour sampling.

    Returns:
        skin_pixels (np.ndarray): Nx3 array of RGB pixel values from skin region
        face_bbox   (tuple|None): (x1,y1,x2,y2) bounding box of detected face
    """
    if not MP_AVAILABLE:
        return None, None

    h, w = image_rgb.shape[:2]
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as face_mesh:
        results = face_mesh.process(image_rgb)

    if not results.multi_face_landmarks:
        logger.info("MediaPipe: no face detected, falling back to YCrCb")
        return None, None

    landmarks = results.multi_face_landmarks[0].landmark

    # ── Build a convex-hull mask from cheek landmarks ──
    cheek_pts = np.array([
        [int(landmarks[i].x * w), int(landmarks[i].y * h)]
        for i in CHEEK_LANDMARKS
    ], dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    hull = cv2.convexHull(cheek_pts)
    cv2.fillConvexPoly(mask, hull, 255)

    # Dilate slightly to capture more skin
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.dilate(mask, kernel, iterations=2)

    skin_pixels = image_rgb[mask > 0]

    # Bounding box of all face landmarks for context
    xs = [int(lm.x * w) for lm in landmarks]
    ys = [int(lm.y * h) for lm in landmarks]
    face_bbox = (min(xs), min(ys), max(xs), max(ys))

    logger.info("MediaPipe: %d skin pixels extracted from face mesh", len(skin_pixels))
    return skin_pixels, face_bbox


# ══════════════════════════════════════════════════════════════════════════
#  LAYER 3 — U-Net skin segmentation  (used when model is loaded)
# ══════════════════════════════════════════════════════════════════════════

UNET_SIZE = 256  # model input resolution

def segment_skin_unet(image_rgb: np.ndarray):
    """
    Run U-Net inference to produce a binary skin mask.
    Trained on Pratheepan dataset (1 = skin, 0 = non-skin).

    Returns:
        skin_pixels (np.ndarray|None): Nx3 RGB skin pixels
    """
    if UNET_MODEL is None:
        return None

    h, w = image_rgb.shape[:2]
    img_resized = cv2.resize(image_rgb, (UNET_SIZE, UNET_SIZE))
    tensor = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0
    tensor = tensor.unsqueeze(0).to(UNET_DEVICE)

    with torch.no_grad():
        prob_map = UNET_MODEL(tensor).squeeze().cpu().numpy()  # (256,256)

    mask_small = (prob_map > 0.5).astype(np.uint8) * 255
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    skin_pixels = image_rgb[mask > 0]
    logger.info("U-Net: %d skin pixels segmented", len(skin_pixels))
    return skin_pixels if len(skin_pixels) > 100 else None


# ══════════════════════════════════════════════════════════════════════════
#  LAYER 2 — scikit-learn Monk Skin Tone classifier
# ══════════════════════════════════════════════════════════════════════════

# Monk Skin Tone Scale (MST) — 10 reference tones
# Hex values from Google's MST Scale paper (2022)
MST_REFERENCES = {
    1:  {'hex': '#f6ede4', 'label': 'MST 1',  'tone': 'fair',   'rgb': (246,237,228)},
    2:  {'hex': '#f3e7db', 'label': 'MST 2',  'tone': 'fair',   'rgb': (243,231,219)},
    3:  {'hex': '#f7ead0', 'label': 'MST 3',  'tone': 'light',  'rgb': (247,234,208)},
    4:  {'hex': '#eadaba', 'label': 'MST 4',  'tone': 'light',  'rgb': (234,218,186)},
    5:  {'hex': '#d7bd96', 'label': 'MST 5',  'tone': 'medium', 'rgb': (215,189,150)},
    6:  {'hex': '#a07850', 'label': 'MST 6',  'tone': 'tan',    'rgb': (160,120, 80)},
    7:  {'hex': '#825c43', 'label': 'MST 7',  'tone': 'tan',    'rgb': (130, 92, 67)},
    8:  {'hex': '#604134', 'label': 'MST 8',  'tone': 'deep',   'rgb': ( 96, 65, 52)},
    9:  {'hex': '#3a312a', 'label': 'MST 9',  'tone': 'dark',   'rgb': ( 58, 49, 42)},
    10: {'hex': '#292420', 'label': 'MST 10', 'tone': 'dark',   'rgb': ( 41, 36, 32)},
}

def features_from_rgb(r, g, b):
    """
    Extract a 9-dimensional feature vector from mean skin RGB.
    Used by both training and inference.
    Features: R, G, B, H, S, V, brightness, redness, (R-B)
    """
    h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    brightness = 0.299*r + 0.587*g + 0.114*b
    redness    = r - b
    return [r, g, b, h*360, s*100, v*100, brightness, redness, r-g]


def classify_tone_sklearn(r, g, b):
    """
    Classify skin tone using the loaded scikit-learn model.
    Falls back to rule-based if model not available.
    """
    if SKL_CLASSIFIER is None or SKL_SCALER is None:
        return classify_tone_rules(r, g, b)

    feats = np.array(features_from_rgb(r, g, b)).reshape(1, -1)
    feats_scaled = SKL_SCALER.transform(feats)
    mst_class = int(SKL_CLASSIFIER.predict(feats_scaled)[0])   # 1–10
    tone = MST_REFERENCES.get(mst_class, {}).get('tone', 'medium')
    logger.info("sklearn classifier: MST %d → %s", mst_class, tone)
    return tone, mst_class


def classify_tone_rules(r, g, b):
    """Fallback rule-based brightness classifier."""
    brightness = 0.299*r + 0.587*g + 0.114*b
    if   brightness > 200: tone = 'fair'
    elif brightness > 170: tone = 'light'
    elif brightness > 140: tone = 'medium'
    elif brightness > 110: tone = 'tan'
    elif brightness >  80: tone = 'deep'
    else:                  tone = 'dark'
    # Find nearest MST index
    dists = {k: abs(0.299*v['rgb'][0]+0.587*v['rgb'][1]+0.114*v['rgb'][2] - brightness)
             for k, v in MST_REFERENCES.items()}
    mst = min(dists, key=dists.get)
    return tone, mst


# ══════════════════════════════════════════════════════════════════════════
#  UNDERTONE DETECTION
# ══════════════════════════════════════════════════════════════════════════



def detect_undertone(r, g, b):

    warm_score = r - b
    cool_score = b - r

    print(f"R={r}, G={g}, B={b}")
    print(f"Warm Score={warm_score}, Cool Score={cool_score}")

    if warm_score > 35:
        return "warm"

    elif cool_score > 20:
        return "cool"

    else:
        return "neutral"

# ══════════════════════════════════════════════════════════════════════════
#  FALLBACK — YCrCb classical skin detection (Layer 0)
# ══════════════════════════════════════════════════════════════════════════

def detect_skin_ycrcb(image_rgb: np.ndarray):
    """Classical YCrCb threshold masking — runs when ML layers are unavailable."""
    img_bgr   = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    img_ycrcb = cv2.cvtColor(img_bgr,   cv2.COLOR_BGR2YCrCb)
    lower = np.array([  0, 133,  77], dtype=np.uint8)
    upper = np.array([235, 173, 127], dtype=np.uint8)
    mask  = cv2.inRange(img_ycrcb, lower, upper)

    h, w = image_rgb.shape[:2]
    center_mask = np.zeros_like(mask)
    center_mask[h//4:3*h//4, w//4:3*w//4] = 255
    mask = cv2.bitwise_and(mask, center_mask)

    pixels = image_rgb[mask > 0]
    return pixels if len(pixels) > 50 else image_rgb[h//4:3*h//4, w//4:3*w//4].reshape(-1,3)


# ══════════════════════════════════════════════════════════════════════════
#  MASTER PIPELINE — combines all three ML layers
# ══════════════════════════════════════════════════════════════════════════

def full_analysis_pipeline(image_rgb: np.ndarray):
    """
    Run the full three-layer ML pipeline:
      1. MediaPipe Face Mesh → landmark-guided skin ROI
      2. U-Net segmentation  → refined skin mask (if model loaded)
      3. sklearn classifier  → MST 10-class skin tone prediction

    Returns dict with tone, undertone, mean RGB, and pipeline metadata.
    """
    metadata = {
        'mediapipe_used': False,
        'unet_used':      False,
        'sklearn_used':   False,
    }

    # ── Step 1: Get skin pixels ──────────────────────────────────────────
    skin_pixels = None

    # Try U-Net first (most accurate segmentation)
    if UNET_MODEL is not None:
        skin_pixels = segment_skin_unet(image_rgb)
        if skin_pixels is not None:
            metadata['unet_used'] = True

    # Then MediaPipe (fast, landmark-guided)
    if skin_pixels is None and MP_AVAILABLE:
        skin_pixels, _ = extract_face_roi_mediapipe(image_rgb)
        if skin_pixels is not None:
            metadata['mediapipe_used'] = True

    # Final fallback: YCrCb
    if skin_pixels is None or len(skin_pixels) < 50:
        skin_pixels = detect_skin_ycrcb(image_rgb)
        logger.info("Using YCrCb fallback for skin detection")

    # ── Step 2: Mean skin colour ─────────────────────────────────────────
    mean = skin_pixels.mean(axis=0)
    r, g, b = int(mean[0]), int(mean[1]), int(mean[2])

    # ── Step 3: Tone classification ──────────────────────────────────────
    if SKL_CLASSIFIER is not None:
        tone, mst_index = classify_tone_sklearn(r, g, b)
        metadata['sklearn_used'] = True
    else:
        tone, mst_index = classify_tone_rules(r, g, b)

    # ── Step 4: Undertone ─────────────────────────────────────────────────
    warm_score = r - b

    print(f"R={r}, G={g}, B={b}")
    print(f"Warm Score={warm_score}")

# Cool
    if warm_score < 15:
        undertone = "cool"

# Neutral
    elif 15 <= warm_score <= 55:
        undertone = "neutral"

# Warm
    else:
        undertone = "warm"

    return {
        'r': r, 'g': g, 'b': b,
        'skin_hex': f'#{r:02x}{g:02x}{b:02x}',
        'tone': tone,
        'mst_index': mst_index,
        'mst_label': MST_REFERENCES.get(mst_index, {}).get('label', ''),
        'undertone': undertone,
        'pipeline': metadata,
    }


# ══════════════════════════════════════════════════════════════════════════
#  COLOR PALETTE LOOKUP TABLE
# ══════════════════════════════════════════════════════════════════════════

COLOR_PALETTES = {
    'fair': {
        'warm': {
            'suitable': [
                {'hex':'#E8A87C','name':'Peach'},{'hex':'#D4956A','name':'Warm Coral'},
                {'hex':'#C8B560','name':'Golden Yellow'},{'hex':'#8B7355','name':'Camel'},
                {'hex':'#D4AF37','name':'Gold'},{'hex':'#B5651D','name':'Sienna'},
                {'hex':'#8FBC8F','name':'Sage Green'},{'hex':'#CD853F','name':'Peru'},
            ],
            'avoid':[
                {'hex':'#FF0000','name':'Bright Red'},{'hex':'#000000','name':'Jet Black'},
                {'hex':'#800080','name':'Harsh Purple'},{'hex':'#FF6600','name':'Neon Orange'},
            ],
            'jewelry':{'recommended':'Gold, Rose Gold, Copper, Bronze',
                       'colors':['#FFD700','#B76E79','#B87333','#CD7F32'],
                       'names':['Gold','Rose Gold','Copper','Bronze'],
                       'avoid':'Silver, Platinum, White Gold'},
        },
        'cool': {
            'suitable': [
                {'hex':'#E8D5E3','name':'Soft Lavender'},{'hex':'#ADD8E6','name':'Ice Blue'},
                {'hex':'#FFB6C1','name':'Blush Pink'},{'hex':'#98A9BC','name':'Steel Blue'},
                {'hex':'#E0B4D4','name':'Dusty Rose'},{'hex':'#7B9E87','name':'Mint Green'},
                {'hex':'#9370DB','name':'Medium Purple'},{'hex':'#4682B4','name':'Cobalt Blue'},
            ],
            'avoid':[
                {'hex':'#FF8C00','name':'Dark Orange'},{'hex':'#8B4513','name':'Saddle Brown'},
                {'hex':'#DAA520','name':'Goldenrod'},{'hex':'#556B2F','name':'Olive Green'},
            ],
            'jewelry':{'recommended':'Silver, Platinum, White Gold, Pearls',
                       'colors':['#C0C0C0','#E5E4E2','#F5F5F0','#FDEEF4'],
                       'names':['Silver','Platinum','White Gold','Pearl'],
                       'avoid':'Yellow Gold, Bronze, Copper'},
        },
        'neutral': {
            'suitable': [
                {'hex':'#E8C9A0','name':'Champagne'},{'hex':'#B8B8FF','name':'Periwinkle'},
                {'hex':'#98D8C8','name':'Seafoam'},{'hex':'#DEB887','name':'Burlywood'},
                {'hex':'#C3B1E1','name':'Mauve'},{'hex':'#F0E68C','name':'Khaki'},
                {'hex':'#B0E0E6','name':'Powder Blue'},{'hex':'#D2B48C','name':'Tan'},
            ],
            'avoid':[
                {'hex':'#FF0000','name':'Harsh Red'},{'hex':'#00FF00','name':'Neon Green'},
                {'hex':'#FFFF00','name':'Bright Yellow'},
            ],
            'jewelry':{'recommended':'Gold, Silver, Rose Gold',
                       'colors':['#FFD700','#C0C0C0','#B76E79'],
                       'names':['Gold','Silver','Rose Gold'],
                       'avoid':'Very bright costume jewelry'},
        },
    },
    'light': {
        'warm': {
            'suitable': [
                {'hex':'#E2725B','name':'Terracotta'},{'hex':'#D4A017','name':'Saffron'},
                {'hex':'#C19A6B','name':'Warm Tan'},{'hex':'#B8860B','name':'Dark Goldenrod'},
                {'hex':'#CD5C5C','name':'Indian Red'},{'hex':'#8B6914','name':'Ochre'},
                {'hex':'#6B8E6B','name':'Forest Green'},{'hex':'#D2691E','name':'Chocolate'},
            ],
            'avoid':[
                {'hex':'#FF69B4','name':'Hot Pink'},{'hex':'#00CED1','name':'Turquoise'},
                {'hex':'#FF4500','name':'Orange Red'},
            ],
            'jewelry':{'recommended':'Gold, Bronze, Amber stones, Coral',
                       'colors':['#FFD700','#CD7F32','#FF7F00','#FF4040'],
                       'names':['Gold','Bronze','Amber','Coral'],
                       'avoid':'Icy silver, Cool-toned metals'},
        },
        'cool': {
            'suitable': [
                {'hex':'#6495ED','name':'Cornflower Blue'},{'hex':'#DA70D6','name':'Orchid'},
                {'hex':'#20B2AA','name':'Light Sea Green'},{'hex':'#DDA0DD','name':'Plum'},
                {'hex':'#87CEEB','name':'Sky Blue'},{'hex':'#9966CC','name':'Amethyst'},
                {'hex':'#40E0D0','name':'Turquoise'},{'hex':'#C71585','name':'Violet Red'},
            ],
            'avoid':[
                {'hex':'#FF8C00','name':'Dark Orange'},{'hex':'#8B4513','name':'Warm Brown'},
                {'hex':'#BDB76B','name':'Warm Khaki'},
            ],
            'jewelry':{'recommended':'Silver, White Gold, Sapphire, Amethyst',
                       'colors':['#C0C0C0','#F5F5F0','#082567','#9966CC'],
                       'names':['Silver','White Gold','Sapphire','Amethyst'],
                       'avoid':'Yellow Gold, Bronze tones'},
        },
        'neutral': {
            'suitable': [
                {'hex':'#708090','name':'Slate Gray'},{'hex':'#8FBC8F','name':'Dark Sea Green'},
                {'hex':'#BC8F8F','name':'Rosy Brown'},{'hex':'#4682B4','name':'Steel Blue'},
                {'hex':'#CD853F','name':'Peru'},{'hex':'#9370DB','name':'Purple'},
                {'hex':'#2E8B57','name':'Sea Green'},{'hex':'#B8860B','name':'Goldenrod'},
            ],
            'avoid':[
                {'hex':'#FFFF00','name':'Bright Yellow'},{'hex':'#00FF7F','name':'Spring Green'},
            ],
            'jewelry':{'recommended':'Gold or Silver equally, Diamonds',
                       'colors':['#FFD700','#C0C0C0','#B9F2FF'],
                       'names':['Gold','Silver','Diamond'],
                       'avoid':'Overly bright costume pieces'},
        },
    },
    'medium': {
        'warm': {
            'suitable': [
                {'hex':'#FF6347','name':'Tomato Red'},{'hex':'#E8961E','name':'Amber Orange'},
                {'hex':'#228B22','name':'Forest Green'},{'hex':'#B8860B','name':'Dark Gold'},
                {'hex':'#8B0000','name':'Deep Red'},{'hex':'#556B2F','name':'Olive'},
                {'hex':'#DAA520','name':'Goldenrod'},{'hex':'#A0522D','name':'Sienna'},
            ],
            'avoid':[
                {'hex':'#FFB6C1','name':'Light Pink'},{'hex':'#E0E0E0','name':'Light Gray'},
                {'hex':'#FFFACD','name':'Lemon Chiffon'},
            ],
            'jewelry':{'recommended':'Gold, Copper, Warm gemstones (Ruby, Citrine)',
                       'colors':['#FFD700','#B87333','#9B111E','#E4AA44'],
                       'names':['Gold','Copper','Ruby','Citrine'],
                       'avoid':'Pale silver, very light metals'},
        },
        'cool': {
            'suitable': [
                {'hex':'#483D8B','name':'Dark Slate Blue'},{'hex':'#008B8B','name':'Dark Cyan'},
                {'hex':'#8B008B','name':'Dark Magenta'},{'hex':'#191970','name':'Midnight Blue'},
                {'hex':'#2F4F4F','name':'Dark Slate Gray'},{'hex':'#800080','name':'Purple'},
                {'hex':'#006400','name':'Dark Green'},{'hex':'#4B0082','name':'Indigo'},
            ],
            'avoid':[
                {'hex':'#FF8C00','name':'Warm Orange'},{'hex':'#F4A460','name':'Sandy Brown'},
                {'hex':'#DAA520','name':'Goldenrod'},
            ],
            'jewelry':{'recommended':'Silver, Emerald, Sapphire, Tanzanite',
                       'colors':['#C0C0C0','#50C878','#082567','#4D3B8C'],
                       'names':['Silver','Emerald','Sapphire','Tanzanite'],
                       'avoid':'Warm-toned gold exclusively'},
        },
        'neutral': {
            'suitable': [
                {'hex':'#008080','name':'Teal'},{'hex':'#808000','name':'Olive'},
                {'hex':'#800000','name':'Maroon'},{'hex':'#000080','name':'Navy'},
                {'hex':'#8B4513','name':'Saddle Brown'},{'hex':'#2E8B57','name':'Sea Green'},
                {'hex':'#6A0DAD','name':'Violet'},{'hex':'#C0392B','name':'Pomegranate'},
            ],
            'avoid':[
                {'hex':'#FFFFE0','name':'Light Yellow'},{'hex':'#F0FFF0','name':'Honeydew'},
            ],
            'jewelry':{'recommended':'Both gold and silver, Mixed metals',
                       'colors':['#FFD700','#C0C0C0','#B76E79','#B87333'],
                       'names':['Gold','Silver','Rose Gold','Copper'],
                       'avoid':'Overly pale or washed-out metals'},
        },
    },
    'tan': {
        'warm': {
            'suitable': [
                {'hex':'#FF4500','name':'Orange Red'},{'hex':'#FF8C00','name':'Dark Orange'},
                {'hex':'#006400','name':'Dark Green'},{'hex':'#8B0000','name':'Dark Red'},
                {'hex':'#FFD700','name':'Gold'},{'hex':'#8B4513','name':'Saddle Brown'},
                {'hex':'#556B2F','name':'Dark Olive Green'},{'hex':'#FF6900','name':'Burnt Orange'},
            ],
            'avoid':[
                {'hex':'#FFB6C1','name':'Light Pink'},{'hex':'#E6E6FA','name':'Lavender'},
                {'hex':'#FAFAD2','name':'Light Goldenrod'},
            ],
            'jewelry':{'recommended':'Bold Gold, Bronze, Warm Earth Tones',
                       'colors':['#FFD700','#CD7F32','#B87333','#8B6914'],
                       'names':['Bold Gold','Bronze','Copper','Antique Gold'],
                       'avoid':'Delicate pastels, Light colored gems'},
        },
        'cool': {
            'suitable': [
                {'hex':'#000080','name':'Navy Blue'},{'hex':'#4B0082','name':'Indigo'},
                {'hex':'#800080','name':'Purple'},{'hex':'#008080','name':'Teal'},
                {'hex':'#191970','name':'Midnight Blue'},{'hex':'#006400','name':'Dark Green'},
                {'hex':'#8B008B','name':'Dark Magenta'},{'hex':'#2F4F4F','name':'Dark Slate'},
            ],
            'avoid':[
                {'hex':'#FF8C00','name':'Orange tones'},{'hex':'#DAA520','name':'Goldenrod'},
                {'hex':'#D2B48C','name':'Tan'},
            ],
            'jewelry':{'recommended':'Silver, Deep gemstones (Amethyst, Sapphire)',
                       'colors':['#C0C0C0','#4D3B8C','#082567','#50C878'],
                       'names':['Silver','Amethyst','Sapphire','Emerald'],
                       'avoid':'Warm browns and ochres'},
        },
        'neutral': {
            'suitable': [
                {'hex':'#800000','name':'Maroon'},{'hex':'#008000','name':'Green'},
                {'hex':'#000080','name':'Navy'},{'hex':'#696969','name':'Dim Gray'},
                {'hex':'#8B4513','name':'Brown'},{'hex':'#2E8B57','name':'Sea Green'},
                {'hex':'#800080','name':'Purple'},{'hex':'#FF6347','name':'Tomato'},
            ],
            'avoid':[
                {'hex':'#FFFFE0','name':'Light Yellow'},{'hex':'#FFF0F5','name':'Lavender Blush'},
            ],
            'jewelry':{'recommended':'Gold, Silver, Bold colorful gems',
                       'colors':['#FFD700','#C0C0C0','#9B111E','#50C878'],
                       'names':['Gold','Silver','Garnet','Emerald'],
                       'avoid':'Muted or pale metals'},
        },
    },
    'deep': {
        'warm': {
            'suitable': [
                {'hex':'#FF0000','name':'Bright Red'},{'hex':'#FFD700','name':'Bright Gold'},
                {'hex':'#FF8C00','name':'Dark Orange'},{'hex':'#FFFFFF','name':'White'},
                {'hex':'#F5F5DC','name':'Cream'},{'hex':'#FFA500','name':'Orange'},
                {'hex':'#7FFF00','name':'Chartreuse'},{'hex':'#FF6347','name':'Tomato'},
            ],
            'avoid':[
                {'hex':'#8B8682','name':'Dark Gray'},{'hex':'#6B6B6B','name':'Medium Gray'},
                {'hex':'#D2B48C','name':'Tan'},
            ],
            'jewelry':{'recommended':'Bold Gold, Coral, Amber, Warm Gems',
                       'colors':['#FFD700','#FF4040','#FF7F00','#B87333'],
                       'names':['Bold Gold','Coral','Amber','Copper'],
                       'avoid':'Pale/icy metals, Pastel gems'},
        },
        'cool': {
            'suitable': [
                {'hex':'#FFFFFF','name':'Pure White'},{'hex':'#00BFFF','name':'Deep Sky Blue'},
                {'hex':'#DA70D6','name':'Orchid'},{'hex':'#00FA9A','name':'Spring Green'},
                {'hex':'#FF00FF','name':'Magenta'},{'hex':'#48D1CC','name':'Turquoise'},
                {'hex':'#87CEFA','name':'Light Sky Blue'},{'hex':'#FF1493','name':'Deep Pink'},
            ],
            'avoid':[
                {'hex':'#A0522D','name':'Sienna'},{'hex':'#8B4513','name':'Saddle Brown'},
                {'hex':'#DAA520','name':'Goldenrod'},
            ],
            'jewelry':{'recommended':'Silver, Platinum, Diamonds, Bold Blues',
                       'colors':['#C0C0C0','#E5E4E2','#B9F2FF','#082567'],
                       'names':['Silver','Platinum','Diamond','Sapphire'],
                       'avoid':'Warm browns and yellows'},
        },
        'neutral': {
            'suitable': [
                {'hex':'#FFFFFF','name':'White'},{'hex':'#FF0000','name':'Red'},
                {'hex':'#0000FF','name':'Blue'},{'hex':'#FFD700','name':'Gold'},
                {'hex':'#00FF00','name':'Lime Green'},{'hex':'#FF69B4','name':'Hot Pink'},
                {'hex':'#7B68EE','name':'Slate Blue'},{'hex':'#FF4500','name':'Orange Red'},
            ],
            'avoid':[
                {'hex':'#808080','name':'Gray'},{'hex':'#A9A9A9','name':'Dark Gray'},
                {'hex':'#D3D3D3','name':'Light Gray'},
            ],
            'jewelry':{'recommended':'Bold metals, Vibrant gemstones',
                       'colors':['#FFD700','#C0C0C0','#FF4040','#50C878'],
                       'names':['Gold','Silver','Ruby','Emerald'],
                       'avoid':'Muted or dull finishes'},
        },
    },
    'dark': {
        'warm': {
            'suitable': [
                {'hex':'#FF0000','name':'Vivid Red'},{'hex':'#FFD700','name':'Bright Gold'},
                {'hex':'#FF8C00','name':'Vivid Orange'},{'hex':'#FFFFFF','name':'White'},
                {'hex':'#FFF8DC','name':'Cornsilk'},{'hex':'#ADFF2F','name':'Green Yellow'},
                {'hex':'#FF6347','name':'Tomato'},{'hex':'#FFA07A','name':'Light Salmon'},
            ],
            'avoid':[
                {'hex':'#2F4F4F','name':'Dark Slate Gray'},{'hex':'#556B2F','name':'Dark Olive'},
                {'hex':'#8B7355','name':'Khaki'},
            ],
            'jewelry':{'recommended':'Statement Gold, Bold Warm Gems',
                       'colors':['#FFD700','#B87333','#FF7F00','#9B111E'],
                       'names':['Statement Gold','Copper','Amber','Garnet'],
                       'avoid':'Dull or muted pieces'},
        },
        'cool': {
            'suitable': [
                {'hex':'#FFFFFF','name':'Pure White'},{'hex':'#00FFFF','name':'Cyan'},
                {'hex':'#FF00FF','name':'Magenta'},{'hex':'#7DF9FF','name':'Electric Blue'},
                {'hex':'#39FF14','name':'Neon Green'},{'hex':'#E75480','name':'Deep Pink'},
                {'hex':'#BF5FFF','name':'Violet'},{'hex':'#00B2EE','name':'Dodger Blue'},
            ],
            'avoid':[
                {'hex':'#8B4513','name':'Brown'},{'hex':'#556B2F','name':'Olive'},
                {'hex':'#8B6914','name':'Dark Gold'},
            ],
            'jewelry':{'recommended':'Bold Silver, Platinum, Vibrant Cool Gems',
                       'colors':['#C0C0C0','#E5E4E2','#BF5FFF','#00B2EE'],
                       'names':['Silver','Platinum','Amethyst','Aquamarine'],
                       'avoid':'Warm brown metals'},
        },
        'neutral': {
            'suitable': [
                {'hex':'#FFFFFF','name':'White'},{'hex':'#FF0000','name':'Red'},
                {'hex':'#FFD700','name':'Gold'},{'hex':'#00FFFF','name':'Cyan'},
                {'hex':'#FF00FF','name':'Fuchsia'},{'hex':'#7FFF00','name':'Chartreuse'},
                {'hex':'#FF8C00','name':'Orange'},{'hex':'#9400D3','name':'Violet'},
            ],
            'avoid':[
                {'hex':'#696969','name':'Dim Gray'},{'hex':'#808080','name':'Gray'},
                {'hex':'#A9A9A9','name':'Dark Gray'},
            ],
            'jewelry':{'recommended':'Any bold metal, Vibrant statement pieces',
                       'colors':['#FFD700','#C0C0C0','#FF4040','#BF5FFF'],
                       'names':['Gold','Silver','Ruby','Amethyst'],
                       'avoid':'Muted or washed out pieces'},
        },
    },
}

GENDER_INFO = {
    'female': {
        'category_labels': ['tops','dresses','jackets','jeans','sarees/ethnic'],
        'jewelry_note': 'Consider necklaces, earrings, bangles, and rings in these tones.'
    },
    'male': {
        'category_labels': ['shirts','trousers','jackets','suits','casual wear'],
        'jewelry_note': 'Consider watches, cufflinks, and bracelets in these metal tones.'
    }
}

TONE_LABELS = {
    'fair':'Fair Skin','light':'Light Skin','medium':'Medium Skin',
    'tan':'Tan Skin','deep':'Deep Skin','dark':'Dark Skin'
}
UNDERTONE_LABELS = {
    'warm':'Warm Undertone','cool':'Cool Undertone','neutral':'Neutral Undertone'
}


# ══════════════════════════════════════════════════════════════════════════
#  IMAGE UTILITIES
# ══════════════════════════════════════════════════════════════════════════

def decode_image(b64_str: str) -> np.ndarray:
    if ',' in b64_str:
        b64_str = b64_str.split(',')[1]
    img_bytes = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    # Resize large images for faster processing
    w, h = img.size
    max_dim = 800
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
    return np.array(img)


# ══════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data   = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        gender    = data.get('gender', 'female').lower()
        image_rgb = decode_image(data['image'])

        # Run full ML pipeline
        result = full_analysis_pipeline(image_rgb)

        tone      = result['tone']
        undertone = result['undertone']

        # Palette lookup
        palette_group = COLOR_PALETTES.get(tone, COLOR_PALETTES['medium'])
        palette       = palette_group.get(undertone, palette_group.get('neutral', {}))

        return jsonify({
            'skin_tone':       tone,
            'skin_tone_label': TONE_LABELS.get(tone, tone.title()),
            'undertone':       undertone,
            'undertone_label': UNDERTONE_LABELS.get(undertone, undertone.title()),
            'skin_hex':        result['skin_hex'],
            'mst_index':       result['mst_index'],
            'mst_label':       result['mst_label'],
            'suitable_colors': palette.get('suitable', []),
            'avoid_colors':    palette.get('avoid', []),
            'jewelry':         palette.get('jewelry', {}),
            'gender_info':     GENDER_INFO.get(gender, GENDER_INFO['female']),
            'gender':          gender,
            'pipeline_used':   result['pipeline'],   # which ML layers fired
        })

    except Exception as e:
        logger.exception("Analysis error")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':    'ok',
        'mediapipe': MP_AVAILABLE,
        'unet':      UNET_MODEL is not None,
        'sklearn':   SKL_CLASSIFIER is not None,
    })


@app.route('/model-status', methods=['GET'])
def model_status():
    """Returns which ML layers are active."""
    return jsonify({
        'layer1_mediapipe': {
            'available': MP_AVAILABLE,
            'description': 'Face Mesh landmark detection'
        },
        'layer2_sklearn': {
            'available': SKL_CLASSIFIER is not None,
            'description': 'Monk Skin Tone Scale 10-class classifier',
            'model_path': str(MODEL_DIR / 'tone_classifier.pkl'),
        },
        'layer3_unet': {
            'available': UNET_MODEL is not None,
            'description': 'U-Net deep skin segmentation',
            'model_path': str(MODEL_DIR / 'unet_skin.pth'),
            'device': str(UNET_DEVICE) if UNET_DEVICE else 'N/A',
        },
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
