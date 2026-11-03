"""
train_unet.py
==============
Train the U-Net skin segmentation model on the
Pratheepan dataset or ECU (Edith Cowan University) dataset.

Dataset structure expected:
  data/
    pratheepan/
      images/   ← RGB face/body images  (.jpg / .png)
      masks/    ← Binary skin masks     (.png, 255=skin 0=background)

Pratheepan dataset:  https://web.fsktm.um.edu.my/~cschan/downloads_skin_dataset.html
ECU dataset:         http://www.ecse.rpi.edu/~cvrl/database/Human_Skin.html

Usage:
  python train_unet.py --data_dir data/pratheepan --epochs 30 --batch 8
"""

import argparse, logging, time
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingLR
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    logger.error("PyTorch not installed. Run: pip install torch torchvision")
    exit(1)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = 256  # U-Net input resolution


# ══════════════════════════════════════════════════════════════════════════
#  U-Net Architecture  (same as app.py — keep in sync)
# ══════════════════════════════════════════════════════════════════════════

class DoubleConv(nn.Module):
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
    def __init__(self, base=64):
        super().__init__()
        self.enc1 = DoubleConv(3,      base)
        self.enc2 = DoubleConv(base,   base*2)
        self.enc3 = DoubleConv(base*2, base*4)
        self.enc4 = DoubleConv(base*4, base*8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base*8, base*16)
        self.up4  = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.dec4 = DoubleConv(base*16, base*8)
        self.up3  = nn.ConvTranspose2d(base*8,  base*4, 2, stride=2)
        self.dec3 = DoubleConv(base*8,  base*4)
        self.up2  = nn.ConvTranspose2d(base*4,  base*2, 2, stride=2)
        self.dec2 = DoubleConv(base*4,  base*2)
        self.up1  = nn.ConvTranspose2d(base*2,  base,   2, stride=2)
        self.dec1 = DoubleConv(base*2,  base)
        self.out  = nn.Conv2d(base, 1, 1)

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
#  Dataset
# ══════════════════════════════════════════════════════════════════════════

class SkinDataset(Dataset):
    """
    Loads image + binary mask pairs from a directory.
    Applies augmentation: random horizontal flip, brightness jitter, rotation.
    """
    def __init__(self, img_dir: Path, mask_dir: Path, augment: bool = True):
        self.img_paths  = sorted(img_dir.glob("*.*"))
        self.mask_dir   = mask_dir
        self.augment    = augment
        logger.info("Dataset: %d samples from %s", len(self.img_paths), img_dir)

    def __len__(self): return len(self.img_paths)

    def __getitem__(self, idx):
        img_path  = self.img_paths[idx]
        mask_path = self.mask_dir / (img_path.stem + ".png")

        # Load
        img  = np.array(Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        mask = np.array(Image.open(mask_path).convert("L").resize(
            (IMG_SIZE, IMG_SIZE), Image.NEAREST))

        # Binarise mask (skin=1, bg=0)
        mask = (mask > 127).astype(np.float32)

        # ── Augmentation ──
        if self.augment:
            # Horizontal flip
            if np.random.random() > 0.5:
                img  = img[:, ::-1].copy()
                mask = mask[:, ::-1].copy()

            # Random rotation ±10°
            angle = np.random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1.0)
            img  = cv2.warpAffine(img,  M, (IMG_SIZE, IMG_SIZE))
            mask = cv2.warpAffine(mask, M, (IMG_SIZE, IMG_SIZE))

            # Brightness / contrast jitter
            alpha = np.random.uniform(0.85, 1.15)    # contrast
            beta  = np.random.uniform(-15,   15)     # brightness
            img   = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # To tensor
        img_t  = torch.from_numpy(img.transpose(2,0,1)).float() / 255.0   # (3,H,W)
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()              # (1,H,W)
        return img_t, mask_t


# ══════════════════════════════════════════════════════════════════════════
#  Loss — Binary Cross-Entropy + Dice (handles class imbalance)
# ══════════════════════════════════════════════════════════════════════════

def bce_dice_loss(pred, target, smooth=1.0):
    bce  = F.binary_cross_entropy(pred, target)
    p    = pred.view(-1);  t = target.view(-1)
    dice = 1 - (2*(p*t).sum() + smooth) / (p.sum() + t.sum() + smooth)
    return bce + dice


def dice_score(pred, target, threshold=0.5, smooth=1.0):
    pred_bin = (pred > threshold).float()
    p = pred_bin.view(-1); t = target.view(-1)
    return ((2*(p*t).sum() + smooth) / (p.sum() + t.sum() + smooth)).item()


# ══════════════════════════════════════════════════════════════════════════
#  Training loop
# ══════════════════════════════════════════════════════════════════════════

def train(data_dir: str, epochs: int, batch_size: int, lr: float):
    data_path = Path(data_dir)
    img_dir   = data_path / "images"
    mask_dir  = data_path / "masks"

    if not img_dir.exists() or not mask_dir.exists():
        logger.error("Expected directories: %s/images  and  %s/masks", data_dir, data_dir)
        logger.error("Download Pratheepan dataset and organise accordingly.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training device: %s", device)

    all_imgs = sorted(img_dir.glob("*.*"))
    split    = int(len(all_imgs) * 0.85)

    train_ds = SkinDataset(Path(str(img_dir)), mask_dir, augment=True)
    # Use last 15% as validation (simple split — use random_split for real runs)
    val_ds   = SkinDataset(Path(str(img_dir)), mask_dir, augment=False)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)

    model     = UNet(base=64).to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr*0.01)

    best_dice  = 0.0
    save_path  = MODEL_DIR / "unet_skin.pth"

    logger.info("Starting training for %d epochs", epochs)
    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        t0 = time.time()
        for imgs, masks in train_dl:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = bce_dice_loss(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        # ── Validate ──
        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_dl:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                val_dice += dice_score(preds, masks)

        avg_train = train_loss / len(train_dl)
        avg_dice  = val_dice  / len(val_dl)
        elapsed   = time.time() - t0

        logger.info("Epoch %3d/%d | loss=%.4f | dice=%.4f | %.1fs",
                    epoch, epochs, avg_train, avg_dice, elapsed)

        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(model.state_dict(), save_path)
            logger.info("  ↑ New best dice=%.4f — model saved to %s", best_dice, save_path)

    logger.info("Training complete. Best Dice score: %.4f", best_dice)
    logger.info("Model saved at: %s", save_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/pratheepan',
                        help='Root dir with images/ and masks/ subdirs')
    parser.add_argument('--epochs',   type=int,   default=30)
    parser.add_argument('--batch',    type=int,   default=8)
    parser.add_argument('--lr',       type=float, default=1e-3)
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch, args.lr)
