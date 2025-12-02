# scripts/ocr_extraction.py
# -*- coding: utf-8 -*-
"""
OCR pipeline (UNet preproc + Tesseract OCR + optional transliteration/translation)
plus an optional Old-Tamil -> Modern-Tamil normalization stage.

Important:
 - If `transformers` (and optionally `datasets`) are installed you can train/use a Transformer normalizer.
 - If not installed, script falls back to a rule-based normalization (ARCHAIC_TO_MODERN).
"""

import os
import glob
import math
import shutil
import argparse
import traceback
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import pytesseract

# Optional libs (graceful)
try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate as indic_transliterate
    HAS_INDIC = True
except Exception:
    HAS_INDIC = False

try:
    # transformers is optional — used for seq2seq normalizer (mt5/mt5-small)
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments
    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False

# Some imports for optional training; guard use at runtime
try:
    from datasets import Dataset as HFDataset
    HAS_DATASETS = True
except Exception:
    HAS_DATASETS = False

# -------------------------
# Basic config
# -------------------------
DEFAULT_DATA_DIR = "models"
DEFAULT_OUT_DIR = "outputs"
DEFAULT_PREPROC_PATH = os.path.join(DEFAULT_DATA_DIR, "preproc_model.pth")
DEFAULT_NORMALIZER_PATH = os.path.join("models", "normalizer_mt5")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_PATCH = 256

# Use cuDNN benchmark if CUDA available and input sizes are stable
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True

# -------------------------
# helper utilities
# -------------------------
def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def list_all_images(root_dir: str) -> List[str]:
    exts = ("**/*.jpg", "**/*.jpeg", "**/*.png", "**/*.tif", "**/*.tiff", "**/*.bmp",
            "**/*.JPG", "**/*.JPEG", "**/*.PNG")
    imgs = []
    for e in exts:
        imgs.extend(glob.glob(os.path.join(root_dir, e), recursive=True))
    imgs = sorted(list({os.path.normpath(p) for p in imgs}))
    return imgs

def autodetect_tesseract() -> str:
    tpath = shutil.which("tesseract")
    candidates = []
    if tpath:
        candidates.append(tpath)
    candidates.extend([
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract"
    ])
    for c in candidates:
        if c and os.path.exists(c):
            pytesseract.pytesseract.tesseract_cmd = c
            return c
    return ""

# -------------------------
# UNet small (same as before)
# -------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNetSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.dconv_down1 = DoubleConv(1, 32)
        self.dconv_down2 = DoubleConv(32, 64)
        self.dconv_down3 = DoubleConv(64, 128)
        self.maxpool = nn.MaxPool2d(2)

        self.dconv_up2 = DoubleConv(32 + 64, 32)
        self.dconv_up3 = DoubleConv(64 + 128, 64)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.mid = DoubleConv(128, 128)
        self.conv_last = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        c1 = self.dconv_down1(x)
        x1 = self.maxpool(c1)
        c2 = self.dconv_down2(x1)
        x2 = self.maxpool(c2)
        c3 = self.dconv_down3(x2)
        m  = self.mid(c3)
        u3 = self.upsample(m)
        u3 = torch.cat([u3, c2], dim=1)
        c_up3 = self.dconv_up3(u3)
        u2 = self.upsample(c_up3)
        u2 = torch.cat([u2, c1], dim=1)
        c_up2 = self.dconv_up2(u2)
        out = self.conv_last(c_up2)
        return out

# -------------------------
# image helpers
# -------------------------
def adaptive_binarize(img_gray: np.ndarray) -> np.ndarray:
    img = cv2.equalizeHist(img_gray)
    bin_img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 35, 10)
    if np.mean(bin_img) < 127:
        bin_img = 255 - bin_img
    return bin_img

def random_augment(img_gray: np.ndarray) -> np.ndarray:
    h, w = img_gray.shape
    out = img_gray.astype(np.float32)
    gamma = np.random.uniform(0.8, 1.4)
    out = ((out / 255.0) ** gamma) * 255.0
    if np.random.rand() < 0.5:
        k = np.random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if np.random.rand() < 0.5:
        noise = np.random.randn(h, w) * np.random.uniform(2, 10)
        out = out + noise
    if np.random.rand() < 0.3:
        angle = np.random.uniform(-2.0, 2.0)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out

class PalmLeafPreprocDataset(Dataset):
    def __init__(self, root_dir: str, patch_size: int = IMG_PATCH, patches_per_image: int = 4, images: Optional[List[str]] = None):
        super().__init__()
        self.root_dir = root_dir
        self.images = images if images is not None else list_all_images(root_dir)
        if len(self.images) == 0:
            raise RuntimeError(f"No images found under: {root_dir}")
        self.patch_size = patch_size
        self.patches_per_image = max(1, patches_per_image)
        self.index_map = [(i, k) for i in range(len(self.images)) for k in range(self.patches_per_image)]

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        img_idx, _ = self.index_map[idx]
        path = self.images[img_idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((self.patch_size, self.patch_size), 255, np.uint8)
        H, W = img.shape
        ph = min(self.patch_size, H)
        pw = min(self.patch_size, W)
        y = 0 if H == ph else np.random.randint(0, H - ph + 1)
        x = 0 if W == pw else np.random.randint(0, W - pw + 1)
        crop = img[y:y+ph, x:x+pw]
        if crop.shape[0] != self.patch_size or crop.shape[1] != self.patch_size:
            crop = cv2.resize(crop, (self.patch_size, self.patch_size), interpolation=cv2.INTER_AREA)
        target = adaptive_binarize(crop)
        noisy  = random_augment(crop)
        noisy_t  = torch.from_numpy(noisy).float().unsqueeze(0) / 255.0
        target_t = torch.from_numpy(target).float().unsqueeze(0) / 255.0
        return noisy_t, target_t

# -------------------------
# training utils for UNet
# -------------------------
@dataclass
class TrainConfig:
    patch_size: int = IMG_PATCH
    patches_per_image: int = 4
    batch_size: int = 16
    epochs: int = 2
    lr: float = 1e-3
    num_workers: int = 4
    save_path: str = DEFAULT_PREPROC_PATH
    use_amp: bool = False
    val_split: float = 0.05
    early_stop_patience: int = 5

def train_preproc_model(data_root: str, cfg: TrainConfig) -> str:
    all_images = list_all_images(data_root)
    if len(all_images) == 0:
        raise RuntimeError(f"No images found under: {data_root}")

    n_val = max(1, int(len(all_images) * cfg.val_split))
    n_train = len(all_images) - n_val
    train_imgs, val_imgs = all_images[:n_train], all_images[n_train:]

    train_ds = PalmLeafPreprocDataset(data_root, patch_size=cfg.patch_size, patches_per_image=cfg.patches_per_image, images=train_imgs)
    val_ds   = PalmLeafPreprocDataset(data_root, patch_size=cfg.patch_size, patches_per_image=1, images=val_imgs)

    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=(DEVICE.type=='cuda'))
    val_dl   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=(DEVICE.type=='cuda'))

    model = UNetSmall().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler() if (cfg.use_amp and DEVICE.type=='cuda') else None

    best_val = float('inf')
    patience = 0

    try:
        for ep in range(1, cfg.epochs + 1):
            model.train()
            total = 0.0
            cnt = 0
            pbar = tqdm(train_dl, desc=f"Train Ep {ep}/{cfg.epochs}", unit="batch")
            for noisy_t, target_t in pbar:
                noisy_t = noisy_t.to(DEVICE, non_blocking=True)
                target_t = target_t.to(DEVICE, non_blocking=True)
                opt.zero_grad()
                if scaler:
                    with torch.cuda.amp.autocast():
                        logits = model(noisy_t)
                        loss = loss_fn(logits, target_t)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    logits = model(noisy_t)
                    loss = loss_fn(logits, target_t)
                    loss.backward()
                    opt.step()
                total += float(loss.item())
                cnt += 1
                pbar.set_postfix({'train_loss': total / cnt})

            # validation
            model.eval()
            val_total = 0.0
            val_cnt = 0
            with torch.no_grad():
                for noisy_t, target_t in val_dl:
                    noisy_t = noisy_t.to(DEVICE, non_blocking=True)
                    target_t = target_t.to(DEVICE, non_blocking=True)
                    if scaler:
                        with torch.cuda.amp.autocast():
                            logits = model(noisy_t)
                    else:
                        logits = model(noisy_t)
                    loss = loss_fn(logits, target_t)
                    val_total += float(loss.item())
                    val_cnt += 1
            val_loss = val_total / max(1, val_cnt)
            tqdm.write(f"Epoch {ep}: train_loss={total/cnt:.6f} val_loss={val_loss:.6f}")

            # checkpoint
            ckpt = {"state_dict": model.state_dict(), "patch_size": cfg.patch_size, "epoch": ep}
            torch.save(ckpt, cfg.save_path)

            # early stopping
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                patience = 0
            else:
                patience += 1
                if patience >= cfg.early_stop_patience:
                    tqdm.write(f"Early stopping (patience {cfg.early_stop_patience}) at epoch {ep}")
                    break

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving checkpoint...")
        ckpt = {"state_dict": model.state_dict(), "patch_size": cfg.patch_size}
        torch.save(ckpt, cfg.save_path)
        return cfg.save_path

    return cfg.save_path

def load_preproc_model(pth: str) -> Optional[UNetSmall]:
    if not os.path.exists(pth):
        return None
    device = DEVICE
    ck = torch.load(pth, map_location=device)
    model = UNetSmall().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model

# -------------------------
# preprocess full image (tiling) - fixed (allocates padded out)
# -------------------------
@torch.no_grad()
def preprocess_full_image_with_model(model: UNetSmall, img_gray: np.ndarray, tile: int = 512) -> np.ndarray:
    device = next(model.parameters()).device
    H, W = img_gray.shape
    pad_h = (tile - (H % tile)) % tile
    pad_w = (tile - (W % tile)) % tile
    pad_img = cv2.copyMakeBorder(img_gray, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    Hpad, Wpad = pad_img.shape[:2]

    # allocate output on padded size so writes never go out of bounds
    out = np.zeros((Hpad, Wpad), np.float32)

    for y in range(0, Hpad, tile):
        for x in range(0, Wpad, tile):
            patch = pad_img[y:y+tile, x:x+tile]
            if patch.shape[0] != tile or patch.shape[1] != tile:
                patch = cv2.resize(patch, (tile, tile), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0) / 255.0  # [1,1,tile,tile]
            t = t.to(device)
            logits = model(t)
            p = torch.sigmoid(logits).squeeze().cpu().numpy()
            out[y:y+tile, x:x+tile] = p

    out = out[:H, :W]
    out_u8 = (out * 255.0).clip(0, 255).astype(np.uint8)
    if np.mean(out_u8) < 127:
        out_u8 = 255 - out_u8
    return out_u8

# -------------------------
# page cleanup helpers
# -------------------------
def crop_black_border(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, th = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if w * h < 0.3 * img.shape[0] * img.shape[1]:
        return img
    return img[y:y+h, x:x+w]

def estimate_deskew_angle(bin_img: np.ndarray) -> float:
    edges = cv2.Canny(bin_img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, math.pi/180, threshold=80, minLineLength=max(10, bin_img.shape[1]//3), maxLineGap=20)
    if lines is None:
        return 0.0
    angles = []
    for l in lines:
        x1,y1,x2,y2 = l[0]
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if -20 < ang < 20:
            angles.append(ang)
    return float(np.median(angles)) if len(angles) else 0.0

def deskew(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.1:
        return img
    h,w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w,h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# -------------------------
# archaic->modern simple mapping (fallback)
# -------------------------
ARCHAIC_TO_MODERN: Dict[str,str] = {
    "ऽ": "", "।": ".", "॥": ".", "–": "-", "—": "-", "•": "·", "…": "...",
    # example Tamil archaic -> modern replacements (add your own)
    "ſ": "ச", "௳": "ம்", "௴": "ம்", "௵": "ம்",
    "ﬀ": "ஃ", "ﬂ": "ஃ", "ﬁ": "ஃ",
}

def normalize_archaic_to_modern(s: str) -> str:
    out = s
    for k,v in ARCHAIC_TO_MODERN.items():
        out = out.replace(k, v)
    out = " ".join(out.split())
    return out.strip()

# -------------------------
# Optional Transformer-based normalizer (Old Tamil -> Modern Tamil)
# -------------------------
# This is gated — only used if transformers are installed and user supplies model or training data.
def train_normalizer_mt5(parallel_tsv: str, out_dir: str, epochs: int = 5, batch_size: int = 8, lr=3e-5):
    """
    Train a small seq2seq normalizer using a parallel TSV file (old \t new).
    Requires `transformers` and `datasets` to be installed.
    Saves model to out_dir.
    """
    if not HAS_TRANSFORMERS or not HAS_DATASETS:
        raise RuntimeError("transformers and datasets libraries are required to train normalizer.")

    # load TSV
    pairs = []
    with open(parallel_tsv, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "\t" not in line: continue
            old, new = line.split("\t", 1)
            pairs.append({"old": old, "new": new})
    if len(pairs) == 0:
        raise RuntimeError("No parallel pairs found in TSV.")

    ds = HFDataset.from_list(pairs)

    model_name = "google/mt5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def preprocess(batch):
        inputs = ["normalize: " + t for t in batch["old"]]
        enc = tokenizer(inputs, truncation=True, padding="longest", max_length=128)
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(batch["new"], truncation=True, padding="longest", max_length=128)
        enc["labels"] = labels["input_ids"]
        return enc

    tokenized = ds.map(preprocess, batched=True, remove_columns=["old", "new"])
    tokenized.set_format(type="np")

    training_args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        save_total_limit=2,
        logging_steps=50,
        learning_rate=lr,
        fp16=torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
    )
    trainer.train()
    trainer.save_model(out_dir)
    return out_dir

def load_normalizer_model(model_path: str):
    if not HAS_TRANSFORMERS:
        return None, None
    if not os.path.exists(model_path):
        return None, None
    tok = AutoTokenizer.from_pretrained(model_path)
    mod = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(DEVICE)
    return tok, mod

def normalize_with_mt5(tokenizer, model, old_text: str) -> str:
    if tokenizer is None or model is None:
        return old_text
    inputs = tokenizer("normalize: " + old_text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=256, num_beams=4)
    outtxt = tokenizer.decode(out[0], skip_special_tokens=True)
    return outtxt

# -------------------------
# OCR + NLP pipeline for a single image (integrates normalizer)
# -------------------------
def process_single_image(img_path: str, preproc_model: Optional[UNetSmall], tesseract_lang: str = "tam+eng",
                         do_transliterate: bool = False, src_script: str = "TAMIL", tgt_script: str = "TAMIL",
                         do_translate: bool = False, translate_model: Optional[Tuple] = None,
                         normalizer_tok: Optional[object] = None, normalizer_mod: Optional[object] = None) -> dict:
    # load color image
    color = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if color is None:
        raise FileNotFoundError(img_path)
    color = crop_black_border(color)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    thr = adaptive_binarize(gray)
    angle = estimate_deskew_angle(thr)
    gray_ds = deskew(gray, angle)
    # final binarize / refinement
    if preproc_model is not None:
        refined = preprocess_full_image_with_model(preproc_model, gray_ds)
    else:
        refined = adaptive_binarize(gray_ds)
    pil = Image.fromarray(refined)

    # OCR via tesseract
    autodetect_tesseract()
    try:
        cfg = "--oem 1 --psm 6"
        raw_text = pytesseract.image_to_string(pil, lang=tesseract_lang, config=cfg)
    except Exception:
        raw_text = pytesseract.image_to_string(pil)
    raw_text = raw_text.strip()

    # simple normalization fallback (mapping)
    normalized = normalize_archaic_to_modern(raw_text)

    # if transformer normalizer available, run it
    if normalizer_tok is not None and normalizer_mod is not None and normalized.strip():
        try:
            normalized = normalize_with_mt5(normalizer_tok, normalizer_mod, normalized)
        except Exception:
            # if any failure, keep fallback normalized text
            pass

    # optional transliteration via indic_transliteration
    transliterated = normalized
    if do_transliterate and HAS_INDIC:
        try:
            src = getattr(sanscript, src_script)
            tgt = getattr(sanscript, tgt_script)
            transliterated = indic_transliterate(normalized, src, tgt)
        except Exception:
            transliterated = normalized

    # optional translation (Tamil->English) via Marian (if provided)
    translated = ""
    if do_translate and translate_model is not None and transliterated.strip():
        try:
            tok, mod = translate_model
            enc = tok(transliterated, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
            with torch.no_grad():
                out = mod.generate(**enc, max_length=256, num_beams=4, early_stopping=True)
            translated = tok.decode(out[0], skip_special_tokens=True)
        except Exception:
            translated = ""

    return {
        "image": img_path,
        "raw_text": raw_text,
        "normalized": normalized,
        "transliterated": transliterated,
        "translated": translated
    }

# -------------------------
# CLI / main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=DEFAULT_DATA_DIR, help="Root folder with images (models/)")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT_DIR, help="Output folder")
    ap.add_argument("--train-preproc", action="store_true", help="Train the UNet preprocessor from all images under --data")
    ap.add_argument("--preproc-model", type=str, default=DEFAULT_PREPROC_PATH, help="Path to save/load preproc model")
    ap.add_argument("--process-all", action="store_true", help="Process all images under --data and write outputs")
    ap.add_argument("--predict", type=str, default=None, help="Process a single image path")
    ap.add_argument("--lang", type=str, default="tam+eng", help="Tesseract language(s) (e.g., tam+eng)")
    ap.add_argument("--transliterate", action="store_true", help="Apply transliteration via indic_transliteration if installed")
    ap.add_argument("--src-script", type=str, default="TAMIL", help="Source script code (sanscript)")
    ap.add_argument("--tgt-script", type=str, default="TAMIL", help="Target script code (sanscript)")
    ap.add_argument("--translate", action="store_true", help="Try Tamil->English translation (download model if needed)")

    # training args for UNet
    ap.add_argument("--epochs", type=int, default=40, help="Training epochs for preproc (if training)")
    ap.add_argument("--batch", type=int, default=16, help="Training batch size")
    ap.add_argument("--patches", type=int, default=4, help="Patches per image during training")
    ap.add_argument("--use-amp", action="store_true", help="Use automatic mixed precision (AMP) if CUDA available")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (0 for Windows safe default)")
    ap.add_argument("--val-split", type=float, default=0.05, help="Fraction of images reserved for validation")
    ap.add_argument("--early-stop", type=int, default=5, help="Early stopping patience (epochs)")

    # normalizer args
    ap.add_argument("--normalize", action="store_true", help="Apply Old->Modern Tamil normalization (rule-based or transformer if available)")
    ap.add_argument("--normalize-train", type=str, default="", help="Path to parallel TSV (old<TAB>new) to train normalizer (transformers required)")
    ap.add_argument("--normalize-model", type=str, default=DEFAULT_NORMALIZER_PATH, help="Folder to load/save normalizer Transformer (if used)")
    ap.add_argument("--normalize-epochs", type=int, default=5, help="Epochs to train normalizer if requested")
    ap.add_argument("--normalize-batch", type=int, default=8, help="Batch size for normalizer training")

    args = ap.parse_args()

    data_dir = args.data
    out_dir = args.out
    ensure_dir(out_dir)

    # autodetect tesseract
    tpath = autodetect_tesseract()
    if not tpath:
        print("Warning: Tesseract binary not found automatically. OCR will fall back to adaptive threshold images only.")
    else:
        print("Tesseract found at:", tpath)

    imgs = list_all_images(data_dir)
    print(f"Found {len(imgs)} images under: {data_dir}")

    # ---- Train UNet preproc if requested ----
    preproc_model = None
    if args.train_preproc:
        if len(imgs) == 0:
            print("No images found to train on. Aborting preproc training.")
        else:
            cfg = TrainConfig(
                patch_size=IMG_PATCH,
                patches_per_image=args.patches,
                batch_size=args.batch,
                epochs=args.epochs,
                lr=1e-3,
                num_workers=args.num_workers,
                save_path=args.preproc_model,
                use_amp=(args.use_amp and DEVICE.type=='cuda'),
                val_split=args.val_split,
                early_stop_patience=args.early_stop
            )
            print("Training preprocessor model (UNet) on images under:", data_dir)
            try:
                pth = train_preproc_model(data_dir, cfg)
                print("Saved preproc model to:", pth)
            except Exception as e:
                print("Preproc training failed:", e)
                traceback.print_exc()

    # Load preproc if exists
    if os.path.exists(args.preproc_model):
        try:
            preproc_model = load_preproc_model(args.preproc_model)
            print("Loaded preproc model:", args.preproc_model)
        except Exception as e:
            print("Failed to load preproc model:", e)
            preproc_model = None
    else:
        print("No preproc model found at:", args.preproc_model)

    # ---- Normalizer: optionally train transformer normalizer if requested ----
    normalizer_tok, normalizer_mod = None, None
    if args.normalize_train:
        if not HAS_TRANSFORMERS or not HAS_DATASETS:
            print("Cannot train normalizer: 'transformers' and 'datasets' libraries required. Skipping training.")
        else:
            print("Training normalizer transformer (this may take long, requires internet for model download)...")
            try:
                train_normalizer_mt5(args.normalize_train, args.normalize_model, epochs=args.normalize_epochs,
                                     batch_size=args.normalize_batch)
                print("Saved normalizer to:", args.normalize_model)
            except Exception as e:
                print("Normalizer training failed:", e)
                traceback.print_exc()

    # If normalization requested, try loading normalizer model (if available)
    if args.normalize:
        normalizer_tok, normalizer_mod = load_normalizer_model(args.normalize_model)
        if normalizer_mod is None:
            if HAS_TRANSFORMERS:
                print(f"No normalizer transformer model found at {args.normalize_model}. Falling back to rule-based mapping.")
            else:
                print("Transformers not installed — using rule-based normalization mapping.")

    # ---- Translation model loader if requested ----
    translate_model = None
    if args.translate:
        if not HAS_TRANSFORMERS:
            print("Transformers not installed — translation will be skipped. Install 'transformers' to enable.")
        else:
            try:
                print("Loading Tamil->English translation model (this may download weights)...")
                from transformers import MarianTokenizer, MarianMTModel
                ta_tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-ta-en")
                ta_mod = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-ta-en").to(DEVICE)
                translate_model = (ta_tok, ta_mod)
            except Exception as e:
                print("Failed to load translation model:", e)
                translate_model = None

    # ---- Process images (predict or process-all) ----
    out_txt = os.path.join(out_dir, "ocr_reconstructed.txt")
    with open(out_txt, "w", encoding="utf-8") as fout:
        to_process = []
        if args.predict:
            if not os.path.exists(args.predict):
                print("Predict image not found:", args.predict)
                return
            to_process = [args.predict]
        elif args.process_all:
            to_process = imgs
        else:
            print("Nothing to do. Use --train-preproc, --process-all or --predict <image>. Exiting.")
            return

        for p in tqdm(to_process, desc="Processing images"):
            try:
                res = process_single_image(p, preproc_model, tesseract_lang=args.lang,
                                           do_transliterate=args.transliterate, src_script=args.src_script,
                                           tgt_script=args.tgt_script, do_translate=(args.translate and translate_model is not None),
                                           translate_model=translate_model,
                                           normalizer_tok=normalizer_tok, normalizer_mod=normalizer_mod)
                fout.write(f"### FILE: {p}\n")
                fout.write("RAW_OCR:\n" + (res["raw_text"] or "<empty>") + "\n")
                fout.write("NORMALIZED:\n" + (res["normalized"] or "<empty>") + "\n")
                if args.transliterate:
                    fout.write("TRANSLITERATED:\n" + (res["transliterated"] or "<empty>") + "\n")
                if args.translate:
                    fout.write("TRANSLATED_TA_EN:\n" + (res["translated"] or "<empty>") + "\n")
                fout.write("\n")
                print("===", p)
                print("RAW:", res["raw_text"][:200])
                print("NORM:", res["normalized"][:200])
                if args.transliterate: print("TRANS:", res["transliterated"][:200])
                if args.translate: print("EN:", res["translated"][:200])
            except Exception as e:
                fout.write(f"### FILE: {p}\nERROR: {e}\n\n")
                print("Error processing", p, ":", e)
                traceback.print_exc()

    print("Done. Results saved to:", out_txt)

if __name__ == "__main__":
    main()
