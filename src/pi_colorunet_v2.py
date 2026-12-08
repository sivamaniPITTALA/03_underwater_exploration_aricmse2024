"""PI-ColorUNet v2: Wavelength-Decoupled Physics, Latent 2D Haar Wavelet Deconstruction,
and Differentiable SegFormer Task-Gated Restoration."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from transformers import SegformerModel


def haar_dwt2d(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormal 2D Haar DWT decomposing (B, C, H, W) -> (LL, LH, HL, HH) at (H/2, W/2)."""
    x00 = x[..., 0::2, 0::2]
    x01 = x[..., 0::2, 1::2]
    x10 = x[..., 1::2, 0::2]
    x11 = x[..., 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 - x01 + x10 - x11)
    hl = 0.5 * (x00 + x01 - x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return ll, lh, hl, hh


def haar_idwt2d(ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor) -> torch.Tensor:
    """Exact inverse 2D Haar IDWT reconstructing (B, C, H, W) using ONNX opset-14 safe tensor ops."""
    b, c, h2, w2 = ll.shape
    p00 = 0.5 * (ll + lh + hl + hh)
    p01 = 0.5 * (ll - lh + hl - hh)
    p10 = 0.5 * (ll + lh - hl - hh)
    p11 = 0.5 * (ll - lh - hl + hh)
    row0 = torch.stack((p00, p01), dim=-1).reshape(b, c, h2, w2 * 2)
    row1 = torch.stack((p10, p11), dim=-1).reshape(b, c, h2, w2 * 2)
    return torch.stack((row0, row1), dim=3).reshape(b, c, h2 * 2, w2 * 2)


class LinearRadianceEOTF(nn.Module):
    """Differentiable IEC 61966-2-1 sRGB EOTF / power-law de-gamma linearization module."""

    def __init__(self, mode: str = "iec_srgb", eps: float = 1e-4):
        super().__init__()
        if mode not in ("iec_srgb", "gamma22"):
            raise ValueError(f"Unsupported linearization mode: {mode}")
        self.mode = mode
        self.eps = eps

    def to_linear(self, x_srgb: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x_srgb, 0.0, 1.0)
        if self.mode == "gamma22":
            return torch.pow(torch.clamp(x, min=self.eps), 2.2)
        low = x / 12.92
        high = torch.pow(torch.clamp((x + 0.055) / 1.055, min=self.eps), 2.4)
        return torch.where(x <= 0.04045, low, high)

    def to_srgb(self, x_lin: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x_lin, 0.0, 1.0)
        if self.mode == "gamma22":
            return torch.pow(torch.clamp(x, min=self.eps), 1.0 / 2.2)
        low = 12.92 * x
        high = 1.055 * torch.pow(torch.clamp(x, min=self.eps), 1.0 / 2.4) - 0.055
        return torch.clamp(torch.where(x <= 0.0031308, low, high), 0.0, 1.0)

    def forward(self, x_srgb: torch.Tensor) -> torch.Tensor:
        return self.to_linear(x_srgb)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        hid = max(4, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hid, 1),
            nn.GELU(),
            nn.Conv2d(hid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class WaveletBottleneck(nn.Module):
    """Process bottleneck features via 2D Haar DWT:
    - LL branch: illumination/color-cast correction via residual Conv+SE.
    - HF branch (LH, HL, HH): differentiable noise-shrinkage + edge refinement.
    """

    def __init__(self, ch: int):
        super().__init__()
        # Depthwise-separable LL & HF subband heads (~5x faster on CPU, compact params)
        self.ll_net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            SEBlock(ch),
        )
        # High-frequency subbands (3*ch) -> depthwise spatial + pointwise bottleneck threshold & refine
        self.hf_thresh_net = nn.Sequential(
            nn.Conv2d(ch * 3, ch * 3, 3, padding=1, groups=ch * 3),
            nn.Conv2d(ch * 3, ch // 2, 1),
            nn.GELU(),
            nn.Conv2d(ch // 2, ch * 3, 1),
        )
        self.hf_refine = nn.Conv2d(ch * 3, ch * 3, 3, padding=1, groups=ch * 3)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh = haar_dwt2d(z)
        ll_out = ll + self.ll_net(ll)
        hf = torch.cat((lh, hl, hh), dim=1)
        # Smooth Wiener-Stein high-frequency shrinkage (no zero-gradient dead zone):
        # preserves strong structural edges (|hf| >> tau) while suppressing low-amplitude noise/haze.
        tau_sq = (0.1 * F.softplus(self.hf_thresh_net(hf))).pow(2) + 1e-6
        hf_sq = hf * hf
        hf_shrunk = hf * (hf_sq / (hf_sq + tau_sq))
        hf_out = hf_shrunk + 0.1 * self.hf_refine(hf_shrunk)
        lh_o, hl_o, hh_o = torch.chunk(hf_out, 3, dim=1)
        return haar_idwt2d(ll_out, lh_o, hl_o, hh_o)


class DarkChannelCrossAttention(nn.Module):
    """Lightweight dark-channel-guided spatial-channel cross-attention for locally adaptive veiling B_c(x)."""

    def __init__(self, feat_ch: int, dark_ch: int = 5, attn_dim: int = 24):
        super().__init__()
        # Downsample 4x before spatial attention so compute is O((HW/16)^2) -> negligible even at 256x256
        self.q_proj = nn.Conv2d(feat_ch, attn_dim, 1)
        self.k_proj = nn.Sequential(nn.Conv2d(dark_ch, attn_dim, 3, padding=1), nn.GELU())
        self.v_proj = nn.Sequential(nn.Conv2d(dark_ch, attn_dim, 3, padding=1), nn.GELU())
        self.out_proj = nn.Sequential(
            nn.Conv2d(feat_ch + attn_dim, feat_ch // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(feat_ch // 2, 3, 1),
        )
        # Initialize veiling radiance near ~0.10 so J_phys starts clean near raw radiance
        nn.init.constant_(self.out_proj[-1].bias, -2.2)
        self.scale = attn_dim ** -0.5

    def forward(self, d1: torch.Tensor, dark_cue: torch.Tensor) -> torch.Tensor:
        b, _, h, w = d1.shape
        # Pool to max 32x32 tokens for spatial cross-attention
        q_low = F.adaptive_avg_pool2d(self.q_proj(d1), (min(32, max(4, h // 4)), min(32, max(4, w // 4))))
        k_low = F.adaptive_avg_pool2d(self.k_proj(dark_cue), q_low.shape[-2:])
        v_low = F.adaptive_avg_pool2d(self.v_proj(dark_cue), q_low.shape[-2:])
        bh, bw = q_low.shape[-2:]
        n_tok = bh * bw
        q = q_low.flatten(2).transpose(1, 2)  # (B, N, D)
        k = k_low.flatten(2)                  # (B, D, N)
        v = v_low.flatten(2).transpose(1, 2)  # (B, N, D)
        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        ctx = torch.bmm(attn, v).transpose(1, 2).reshape(b, -1, bh, bw)
        ctx_up = F.interpolate(ctx, size=(h, w), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.out_proj(torch.cat((d1, ctx_up), dim=1)))


def compute_dark_channel_cues(x: torch.Tensor) -> torch.Tensor:
    """Compute 5-channel optical cue tensor: [local_min_7x7, RGB_local_min, max_minus_min]."""
    min_c, _ = torch.min(x, dim=1, keepdim=True)
    max_c, _ = torch.max(x, dim=1, keepdim=True)
    dark_7 = -F.max_pool2d(-min_c, kernel_size=7, stride=1, padding=3)
    rgb_min_7 = -F.max_pool2d(-x, kernel_size=7, stride=1, padding=3)
    veil_span = max_c - min_c
    return torch.cat((dark_7, rgb_min_7, veil_span), dim=1)


class PI_ColorUNetV2(nn.Module):
    """Physics-Informed Wavelet & Task-Gated Underwater Enhancement Network."""

    def __init__(
        self,
        width: int = 24,
        use_spectral_physics: bool = True,
        use_wavelet: bool = True,
        use_residual_gate: bool = True,
    ):
        super().__init__()
        self.use_spectral_physics = use_spectral_physics
        self.use_wavelet = use_wavelet
        self.use_residual_gate = use_residual_gate

        self.enc1 = nn.Sequential(ConvBlock(3, width), SEBlock(width))
        self.enc2 = nn.Sequential(ConvBlock(width, width * 2), SEBlock(width * 2))
        self.pool = nn.MaxPool2d(2)
        self.bot_pre = nn.Sequential(ConvBlock(width * 2, width * 4), SEBlock(width * 4))
        self.wavelet_bot = WaveletBottleneck(width * 4) if use_wavelet else nn.Identity()

        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = nn.Sequential(ConvBlock(width * 4, width * 2), SEBlock(width * 2))
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = nn.Sequential(ConvBlock(width * 2, width), SEBlock(width))

        if use_spectral_physics:
            # Locally adaptive dark-channel cross-attention for B_c(x) in [0, 1]^3
            self.backscatter_attn = DarkChannelCrossAttention(width, dark_ch=5, attn_dim=width)
            # Scalar green transmission map T_G(x) in [0.15, 1.0], initialized near ~0.88
            self.tg_head = nn.Conv2d(width, 1, 1)
            nn.init.constant_(self.tg_head.bias, 1.8)
            # Learnable spectral dispersion exponents:
            # gamma_R = 1.0 + softplus(theta_R) > 1.0 (init ~ 1.61)
            # gamma_B = 0.5 + softplus(theta_B) > 0.5 (init ~ 0.94)
            self.theta_r = nn.Parameter(torch.tensor(-0.18))
            self.theta_b = nn.Parameter(torch.tensor(-0.60))
        else:
            self.scalar_b_head = nn.Conv2d(width, 3, 1)
            self.scalar_t_head = nn.Conv2d(width, 3, 1)

        self.residual_head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        if use_residual_gate:
            # Dynamic confidence mask alpha(x) in [0.05, 1.0]: y = alpha * J_phys + (1 - alpha) * x
            self.alpha_head = nn.Sequential(
                nn.Conv2d(width + 3 + 3 + 5, width // 2, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(width // 2, 3, 1),
            )
            nn.init.constant_(self.alpha_head[-1].bias, 1.0)

    def get_dispersion_exponents(self) -> Tuple[float, float]:
        if not self.use_spectral_physics:
            return 1.0, 1.0
        gr = float((1.0 + F.softplus(self.theta_r)).item())
        gb = float((0.5 + F.softplus(self.theta_b)).item())
        return gr, gb

    def forward_with_aux(
        self,
        x: torch.Tensor,
        spectral_kappa: torch.Tensor | float | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x

        e1 = self.enc1(xp)
        e2 = self.enc2(self.pool(e1))
        b = self.wavelet_bot(self.bot_pre(self.pool(e2)))
        d2 = self.dec2(torch.cat((self.up2(b), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))

        dark_cue = compute_dark_channel_cues(xp)
        gate_r = None
        if self.use_spectral_physics:
            backscatter = self.backscatter_attn(d1, dark_cue)
            tg = 0.15 + 0.85 * torch.sigmoid(self.tg_head(d1))
            gamma_r = 1.0 + F.softplus(self.theta_r)
            gamma_b = 0.5 + F.softplus(self.theta_b)
            if spectral_kappa is not None:
                kv = torch.as_tensor(spectral_kappa, device=x.device, dtype=x.dtype)
                if kv.ndim == 0:
                    kv = kv.view(1, 1, 1, 1)
                elif kv.ndim == 1:
                    kv = kv.view(-1, 1, 1, 1)
                gate_r = torch.clamp(kv, min=0.25, max=1.0)
                gamma_r = 1.0 + gate_r * (gamma_r - 1.0)
            tr = torch.pow(tg, gamma_r)
            if gate_r is not None:
                min_tr = torch.where(gate_r < 1.0, 0.35 + 0.25 * (1.0 - gate_r), torch.full_like(gate_r, 0.12))
                tr = torch.maximum(tr, min_tr)
            tb = torch.pow(tg, gamma_b)
            transmission = torch.cat((tr, tg, tb), dim=1)
        else:
            backscatter = 0.5 * torch.sigmoid(self.scalar_b_head(d1))
            transmission = 0.2 + 0.8 * torch.sigmoid(self.scalar_t_head(d1))

        j_phys = torch.clamp((xp - backscatter) / torch.clamp(transmission, min=0.12) + 0.20 * torch.tanh(self.residual_head(d1)), 0.0, 1.0)
        if self.use_residual_gate:
            alpha = 0.05 + 0.95 * torch.sigmoid(self.alpha_head(torch.cat((d1, xp, j_phys, dark_cue), dim=1)))
            if gate_r is not None:
                alpha_r = torch.clamp(alpha[:, 0:1] * gate_r, min=0.05)
                alpha = torch.cat((alpha_r, alpha[:, 1:]), dim=1)
            out = torch.clamp(alpha * j_phys + (1.0 - alpha) * xp, 0.0, 1.0)
        else:
            alpha = torch.ones_like(j_phys)
            out = j_phys

        return out[..., :h, :w], {
            "backscatter": backscatter[..., :h, :w],
            "transmission": transmission[..., :h, :w],
            "alpha": alpha[..., :h, :w],
            "j_phys": j_phys[..., :h, :w],
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_aux(x)
        return out


class SegFormerTaskFeedbackLoss(nn.Module):
    """Frozen ImageNet-pretrained SegFormer-B0 multi-stage semantic feature consistency loss.

    Uses strictly ImageNet-only `nvidia/mit-b0` encoder weights (zero SUIM exposure)
    to prevent covariate shift and boundary distortion during restoration training.
    """

    def __init__(self, num_stages: int = 3, weights: Tuple[float, ...] = (0.5, 0.3, 0.2)):
        super().__init__()
        try:
            seg = SegformerModel.from_pretrained("nvidia/mit-b0", local_files_only=True)
        except OSError:
            seg = SegformerModel.from_pretrained("nvidia/mit-b0")
        # Keep only first num_stages hierarchical ViT blocks (0, 1, 2) for fast multi-scale feedback
        self.stages = nn.ModuleList(list(seg.stages[:num_stages]))
        self.stages.eval()
        for p in self.stages.parameters():
            p.requires_grad = False
        self.weights = weights[:num_stages]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract(self, x01: torch.Tensor) -> List[torch.Tensor]:
        cur = (x01 - self.mean) / self.std
        feats = []
        for st in self.stages:
            cur = st(cur)
            feats.append(cur)
        return feats

    def forward(self, pred01: torch.Tensor, ref01: torch.Tensor) -> torch.Tensor:
        feats_p = self._extract(pred01)
        with torch.no_grad():
            feats_r = self._extract(ref01)
        loss = pred01.new_tensor(0.0)
        for w, fp, fr in zip(self.weights, feats_p, feats_r):
            loss = loss + w * F.mse_loss(fp, fr)
        return loss
