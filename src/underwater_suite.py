"""Modular underwater enhancement, quality-metric, and segmentation suite.

All metrics operate on RGB images normalized to [0, 1] unless noted otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple
import math

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.metrics import structural_similarity
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

SUIM_CLASSES = [
    ("BW", "Background/Waterbody"),
    ("HD", "Human Divers"),
    ("PF", "Plants/Sea-grass"),
    ("WR", "Wrecks/Ruins"),
    ("RO", "Robots/Instruments"),
    ("RI", "Reefs/Invertebrates"),
    ("FV", "Fish/Vertebrates"),
    ("SR", "Sea-floor/Rocks"),
]


def set_global_seed(seed: int = 17) -> None:
    """Fix numpy and torch RNG seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def discover_pairs(input_dir: Path, reference_dir: Path) -> List[Tuple[Path, Path]]:
    """Return sorted, stem-matched (input, reference) pairs with matching dimensions."""
    if not input_dir.is_dir() or not reference_dir.is_dir():
        raise FileNotFoundError(f"Missing pair directories: {input_dir} or {reference_dir}")

    def _index(folder: Path) -> Dict[str, Path]:
        mapping: Dict[str, Path] = {}
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                if path.stem in mapping:
                    raise ValueError(f"Duplicate stem {path.stem!r} in {folder}")
                mapping[path.stem] = path
        return mapping

    inputs = _index(input_dir)
    refs = _index(reference_dir)
    if set(inputs) != set(refs):
        raise ValueError(
            f"Unmatched stems: missing_refs={len(set(inputs) - set(refs))}, "
            f"missing_inputs={len(set(refs) - set(inputs))}"
        )
    pairs = [(inputs[k], refs[k]) for k in sorted(inputs)]
    for x_path, y_path in pairs:
        with Image.open(x_path) as x_img, Image.open(y_path) as y_img:
            if x_img.size != y_img.size:
                raise ValueError(f"Size mismatch for {x_path.name}: {x_img.size} vs {y_img.size}")
    return pairs


def pil_to_float01(image: Image.Image) -> np.ndarray:
    """Convert PIL image to float32 RGB array in [0, 1]."""
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def float01_to_pil(array: np.ndarray) -> Image.Image:
    """Convert float RGB array in [0, 1] to uint8 PIL Image."""
    clipped = np.clip(array, 0.0, 1.0)
    return Image.fromarray(np.round(clipped * 255.0).astype(np.uint8), mode="RGB")


def enhance_raw_identity(image: Image.Image) -> Image.Image:
    """Unenhanced identity baseline."""
    return image.convert("RGB")


def enhance_contrast_stretch(image: Image.Image) -> Image.Image:
    """Global 1%-99% percentile autocontrast baseline in O(HWC)."""
    return ImageOps.autocontrast(image.convert("RGB"), cutoff=1)


def enhance_gray_world(image: Image.Image) -> Image.Image:
    """Gray-world channel-mean illumination baseline in O(HWC)."""
    arr = pil_to_float01(image)
    means = arr.mean(axis=(0, 1))
    target = float(means.mean())
    gains = target / np.maximum(means, 1e-6)
    return float01_to_pil(arr * gains.reshape(1, 1, 3))


def enhance_clahe_lab(image: Image.Image) -> Image.Image:
    """Contrast-Limited Adaptive Histogram Equalization on CIELab luminance."""
    arr = pil_to_float01(image)
    lab = rgb2lab(arr)
    l_norm = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)
    l_eq = equalize_adapthist(l_norm, clip_limit=0.02)
    lab[..., 0] = l_eq * 100.0
    from skimage.color import lab2rgb

    rgb_out = np.clip(lab2rgb(lab), 0.0, 1.0).astype(np.float32)
    return float01_to_pil(rgb_out)


def compute_full_ref_metrics(pred01: np.ndarray, ref01: np.ndarray, data_range: float = 1.0) -> Dict[str, float]:
    """Compute MSE, MAE, PSNR (fixed data_range=1.0), and SSIM (win_size=7)."""
    pred = np.asarray(pred01, dtype=np.float64)
    ref = np.asarray(ref01, dtype=np.float64)
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {ref.shape}")
    if pred.min() < 0.0 or ref.min() < 0.0 or pred.max() > data_range or ref.max() > data_range:
        raise ValueError("Pixel values out of declared [0, data_range] bounds")
    err = pred - ref
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((data_range ** 2) / mse))
    ssim = float(structural_similarity(ref, pred, data_range=data_range, channel_axis=-1, win_size=7))
    return {"mse": mse, "mae": mae, "psnr_db": psnr, "ssim": ssim}


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    """3x3 Sobel gradient magnitude on 2D array."""
    p = np.pad(gray, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )
    return np.hypot(gx, gy)


def compute_uiqm(img01: np.ndarray) -> Dict[str, float]:
    """Compute UIQM = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM (Panetta et al., 2016)."""
    rgb = np.clip(np.asarray(img01, dtype=np.float64), 0.0, 1.0) * 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b

    def _alpha_trimmed_stats(arr: np.ndarray, alpha: float = 0.1) -> Tuple[float, float]:
        flat = np.sort(arr.ravel())
        k = int(math.floor(alpha * flat.size))
        trimmed = flat[k : flat.size - k] if flat.size - 2 * k > 0 else flat
        mu = float(np.mean(trimmed))
        var = float(np.mean((trimmed - mu) ** 2))
        return mu, var

    mu_rg, var_rg = _alpha_trimmed_stats(rg)
    mu_yb, var_yb = _alpha_trimmed_stats(yb)
    uicm = -0.0268 * math.hypot(mu_rg, mu_yb) + 0.1586 * math.sqrt(var_rg + var_yb)

    # UISM: Sobel edge map * channel intensity, EME over 8x8 blocks
    h, w = r.shape
    blk = 8
    hb, wb = (h // blk) * blk, (w // blk) * blk
    eme_weights = [0.299, 0.587, 0.114]
    uism = 0.0
    for ch, wt in zip((r, g, b), eme_weights):
        edges = _sobel_mag(ch) * (ch / 255.0)
        sub = edges[:hb, :wb].reshape(hb // blk, blk, wb // blk, blk)
        b_max = sub.max(axis=(1, 3))
        b_min = sub.min(axis=(1, 3))
        ratio = np.where(b_min > 1e-6, b_max / np.maximum(b_min, 1e-6), 0.0)
        eme = (2.0 / max(1, (hb // blk) * (wb // blk))) * float(np.sum(np.where(ratio > 1.0, np.log(ratio + 1e-6), 0.0)))
        uism += wt * eme

    # UIConM: logAMEE on luminance over 8x8 blocks
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sub_l = lum[:hb, :wb].reshape(hb // blk, blk, wb // blk, blk)
    l_max = sub_l.max(axis=(1, 3))
    l_min = sub_l.min(axis=(1, 3))
    denom = l_max + l_min
    plip = np.where(denom > 1e-6, (l_max - l_min) / np.maximum(denom, 1e-6), 0.0)
    term = np.where(plip > 1e-6, plip * np.log(np.maximum(plip, 1e-6)), 0.0)
    uiconm = -float(np.mean(term)) if term.size else 0.0

    uiqm = 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm
    return {"uiqm": float(uiqm), "uicm": float(uicm), "uism": float(uism), "uiconm": float(uiconm)}


def compute_uciqe(img01: np.ndarray) -> float:
    """Compute UCIQE = 0.4680*sigma_c + 0.2745*con_l + 0.2576*mu_s (Yang & Sowmya, 2015).

    Uses normalized CIELab units (L in [0, 1], a/b scaled by 128) so all three terms
    sit on comparable [0, 1] ranges matching published 0.3-0.7 UCIQE scores.
    """
    rgb = np.clip(np.asarray(img01, dtype=np.float64), 0.0, 1.0)
    lab = rgb2lab(rgb)
    l_ch = lab[..., 0] / 100.0
    a_ch = lab[..., 1] / 128.0
    b_ch = lab[..., 2] / 128.0
    chroma = np.hypot(a_ch, b_ch)
    sigma_c = float(np.std(chroma))
    p1, p99 = np.percentile(l_ch, [1.0, 99.0])
    con_l = float(p99 - p1)
    sat = chroma / np.maximum(np.sqrt(chroma ** 2 + l_ch ** 2), 1e-6)
    mu_s = float(np.mean(sat))
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


# ---------------------------- PyTorch Models ---------------------------- #


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResidualUNet(nn.Module):
    """Reference spatial U-Net with residual output skip."""

    def __init__(self, width: int = 24):
        super().__init__()
        self.enc1 = ConvBlock(3, width)
        self.enc2 = ConvBlock(width, width * 2)
        self.bottleneck = ConvBlock(width * 2, width * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = ConvBlock(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = ConvBlock(width * 2, width)
        self.output = nn.Conv2d(width, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ph, pw = (-h) % 4, (-w) % 4
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        e1 = self.enc1(xp)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(b), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        out = torch.clamp(xp + self.output(d1), 0.0, 1.0)
        return out[..., :h, :w]


class WaterGatedFusionNet(nn.Module):
    """Lightweight Water-Net-inspired gated fusion across raw, gray-world, and gamma priors."""

    def __init__(self, width: int = 16):
        super().__init__()
        # Takes concatenation of 3 priors (9 channels) and learns spatial fusion weights + refinement
        self.encoder = nn.Sequential(
            nn.Conv2d(9, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            SEBlock(width * 2),
            nn.Conv2d(width * 2, width, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.gate_head = nn.Conv2d(width, 3, 1)
        self.refine_head = nn.Conv2d(width, 3, 3, padding=1)

    @staticmethod
    def _compute_priors(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        means = x.mean(dim=(-2, -1), keepdim=True)
        target = means.mean(dim=1, keepdim=True)
        gains = target / torch.clamp(means, min=1e-4)
        gw = torch.clamp(x * gains, 0.0, 1.0)
        gamma = torch.pow(torch.clamp(x, min=1e-5), 0.6)
        return x, gw, gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p0, p1, p2 = self._compute_priors(x)
        feat = self.encoder(torch.cat((p0, p1, p2), dim=1))
        weights = torch.softmax(self.gate_head(feat), dim=1)
        fused = (
            weights[:, 0:1] * p0
            + weights[:, 1:2] * p1
            + weights[:, 2:3] * p2
        )
        return torch.clamp(fused + 0.25 * torch.tanh(self.refine_head(feat)), 0.0, 1.0)


class PI_ColorUNet(nn.Module):
    """Physics-Informed Multi-Color-Space Attention U-Net.

    Decomposes underwater degradation via learned backscatter B(x) and per-channel
    transmission T(x) before multi-scale channel-attention residual refinement.
    """

    def __init__(self, width: int = 24):
        super().__init__()
        self.enc1 = nn.Sequential(ConvBlock(3, width), SEBlock(width))
        self.enc2 = nn.Sequential(ConvBlock(width, width * 2), SEBlock(width * 2))
        self.bottleneck = nn.Sequential(ConvBlock(width * 2, width * 4), SEBlock(width * 4))
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = nn.Sequential(ConvBlock(width * 4, width * 2), SEBlock(width * 2))
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = nn.Sequential(ConvBlock(width * 2, width), SEBlock(width))
        # Physical parameters: backscatter B in [0, 0.5] and transmission T in [0.2, 1.0]
        self.backscatter_head = nn.Conv2d(width, 3, 1)
        self.transmission_head = nn.Conv2d(width, 3, 1)
        self.residual_head = nn.Conv2d(width, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ph, pw = (-h) % 4, (-w) % 4
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        e1 = self.enc1(xp)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(b), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        backscatter = 0.5 * torch.sigmoid(self.backscatter_head(d1))
        transmission = 0.2 + 0.8 * torch.sigmoid(self.transmission_head(d1))
        j_phys = (xp - backscatter) / transmission
        out = torch.clamp(j_phys + 0.25 * torch.tanh(self.residual_head(d1)), 0.0, 1.0)
        return out[..., :h, :w]


class SUIMSegUNet(nn.Module):
    """Lightweight 8-class semantic segmentation U-Net for downstream SUIM evaluation."""

    def __init__(self, width: int = 24, num_classes: int = 8):
        super().__init__()
        self.enc1 = ConvBlock(3, width)
        self.enc2 = ConvBlock(width, width * 2)
        self.enc3 = ConvBlock(width * 2, width * 4)
        self.bottleneck = ConvBlock(width * 4, width * 4)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(width * 4, width * 4, 2, stride=2)
        self.dec3 = ConvBlock(width * 8, width * 2)
        self.up2 = nn.ConvTranspose2d(width * 2, width * 2, 2, stride=2)
        self.dec2 = ConvBlock(width * 4, width)
        self.up1 = nn.ConvTranspose2d(width, width, 2, stride=2)
        self.dec1 = ConvBlock(width * 2, width)
        self.classifier = nn.Conv2d(width, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        e1 = self.enc1(xp)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat((self.up3(b), e3), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return self.classifier(d1)[..., :h, :w]


def rgb_to_opponent_lab(x: torch.Tensor) -> torch.Tensor:
    """Differentiable perceptual opponent space (L, R-G, Y-B) proxy for multi-space loss."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    yb = 0.5 * (r + g) - b
    return torch.cat((lum, rg, yb), dim=1)


def torch_ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Differentiable 1 - SSIM loss using uniform 7x7 spatial pooling."""
    pad = window_size // 2
    mu1 = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(target, window_size, stride=1, padding=pad)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = torch.clamp(F.avg_pool2d(pred * pred, window_size, stride=1, padding=pad) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.avg_pool2d(target * target, window_size, stride=1, padding=pad) - mu2_sq, min=0.0)
    sigma12 = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return 1.0 - ssim_map.mean()


def composite_color_ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1_RGB + 0.25*L1_OpponentColor + 0.15*(1 - SSIM)."""
    l1_rgb = F.l1_loss(pred, target)
    l1_opp = F.l1_loss(rgb_to_opponent_lab(pred), rgb_to_opponent_lab(target))
    l_ssim = torch_ssim_loss(pred, target, window_size=7)
    return l1_rgb + 0.25 * l1_opp + 0.15 * l_ssim


class PairedEnhancementDataset(Dataset):
    """Dataset yielding (input_tensor, target_tensor) resized to `size` for training/val."""

    def __init__(self, pairs: List[Tuple[Path, Path]], size: Tuple[int, int] = (128, 128)):
        self.pairs = list(pairs)
        self.size = size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_path, y_path = self.pairs[idx]
        with Image.open(x_path) as xi, Image.open(y_path) as yi:
            x_img = xi.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            y_img = yi.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            x_arr = np.asarray(x_img, dtype=np.float32) / 255.0
            y_arr = np.asarray(y_img, dtype=np.float32) / 255.0
        return (
            torch.from_numpy(x_arr.copy()).permute(2, 0, 1),
            torch.from_numpy(y_arr.copy()).permute(2, 0, 1),
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_torch_predictor(model: nn.Module) -> Callable[[Image.Image], Image.Image]:
    """Wrap a trained PyTorch enhancement model for full-resolution inference."""
    model.eval()

    def _predict(image: Image.Image) -> Image.Image:
        arr = pil_to_float01(image)
        tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            out = model(tensor)[0].permute(1, 2, 0).cpu().numpy()
        return float01_to_pil(out)

    return _predict
