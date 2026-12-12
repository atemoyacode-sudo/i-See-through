"""Guided refiner and the 12-channel tile wrapper used by the released ONNX model."""
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _grad_mag(img: torch.Tensor) -> torch.Tensor:
    """Finite-difference gradient magnitude for (B, C, H, W) -> (B, 1, H, W)."""
    gx = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().amax(dim=1, keepdim=True)
    gy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().amax(dim=1, keepdim=True)
    gx = F.pad(gx, (0, 1, 0, 0), mode="replicate")
    gy = F.pad(gy, (0, 0, 0, 1), mode="replicate")
    return torch.maximum(gx, gy)


def build_refiner_features(
    src_rgba: torch.Tensor,
    coarse_rgba_up: torch.Tensor,
    other_max_alpha: torch.Tensor,
    sum_alpha: torch.Tensor,
    scale_factor: float = 2.0,
) -> torch.Tensor:
    """Build 16-channel feature tensor for a batch of layers (B, C, H, W):
      0..3 : full-res source RGBA (4)
      4..5 : source RGB grad, source alpha grad (2)
      6..9 : coarse layer upsampled RGBA (4)
      10   : coarse alpha gradient (boundary indicator) (1)
      11   : max alpha of all other layers (layer competition) (1)
      12   : sum of all layers' alphas (occlusion depth clue) (1)
      13   : L1 colour mismatch |coarse_rgb - src_rgb| (visibility clue) (1)
      14..15: continuous subpixel phase (sin/cos or fractional offset to coarse grid) (2)
    """
    B, _, H, W = src_rgba.shape
    dev, dt = src_rgba.device, src_rgba.dtype
    src_rgb = src_rgba[:, :3]
    src_a = src_rgba[:, 3:4]
    c_rgb = coarse_rgba_up[:, :3]
    c_a = coarse_rgba_up[:, 3:4]

    g_rgb = _grad_mag(src_rgb)
    g_sa = _grad_mag(src_a)
    g_ca = _grad_mag(c_a)
    mismatch = (c_rgb - src_rgb).abs().mean(dim=1, keepdim=True)

    # Continuous relative offset to nearest coarse sample center in [-1, 1]
    ys = ((torch.arange(H, device=dev, dtype=dt) + 0.5) / scale_factor) % 1.0 * 2.0 - 1.0
    xs = ((torch.arange(W, device=dev, dtype=dt) + 0.5) / scale_factor) % 1.0 * 2.0 - 1.0
    phase_y = ys.view(1, 1, H, 1).expand(B, 1, H, W)
    phase_x = xs.view(1, 1, 1, W).expand(B, 1, H, W)

    return torch.cat([
        src_rgba, g_rgb, g_sa,
        coarse_rgba_up, g_ca,
        other_max_alpha, sum_alpha, mismatch,
        phase_y, phase_x,
    ], dim=1)


class _DSResBlock(nn.Module):
    """Lightweight depthwise-separable residual block (fast on CPU & iGPU)."""
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, groups=ch, bias=False)
        self.pw1 = nn.Conv2d(ch, ch * 2, 1)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(ch * 2, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.dw(x))))


class GuidedSpatialRefinerNet(nn.Module):
    """Multi-scale guided residual refiner (~0.25M params, ~0.5 MB in fp16).
    Outputs refined (RGB, Alpha) with an explicit learned visibility gate."""

    def __init__(self, in_ch: int = 16, base_ch: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.enc1 = _DSResBlock(base_ch, dilation=1)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(
            _DSResBlock(base_ch * 2, dilation=1),
            _DSResBlock(base_ch * 2, dilation=2),
        )
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=2, padding=1)
        self.mid = nn.Sequential(
            _DSResBlock(base_ch * 2, dilation=1),
            _DSResBlock(base_ch * 2, dilation=2),
        )
        self.up2 = nn.Conv2d(base_ch * 4, base_ch * 2, 1)
        self.dec2 = _DSResBlock(base_ch * 2, dilation=1)
        self.up1 = nn.Conv2d(base_ch * 3, base_ch, 1)
        self.dec1 = nn.Sequential(
            _DSResBlock(base_ch, dilation=1),
            _DSResBlock(base_ch, dilation=1),
        )
        # Heads: delta_alpha_logit (1), vis_gate_logit (1), delta_hidden_rgb (3)
        self.head = nn.Conv2d(base_ch, 5, 3, padding=1)
        # Initialize head near zero so training starts cleanly from the bilinear baseline
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        src_rgba: torch.Tensor,
        coarse_rgba_up: torch.Tensor,
        other_max_alpha: torch.Tensor,
        sum_alpha: torch.Tensor,
        scale_factor: float = 2.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = build_refiner_features(src_rgba, coarse_rgba_up, other_max_alpha, sum_alpha, scale_factor)
        s0 = self.enc1(self.stem(feat))
        s1 = self.enc2(F.silu(self.down1(s0)))
        s2 = self.mid(F.silu(self.down2(s1)))

        u1 = F.interpolate(s2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.dec2(F.silu(self.up2(torch.cat([u1, s1], dim=1))))
        u0 = F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = self.dec1(F.silu(self.up1(torch.cat([u0, s0], dim=1))))

        raw = self.head(u0)
        d_alpha = raw[:, 0:1]
        g_vis = torch.sigmoid(raw[:, 1:2]) * (src_rgba[:, 3:4] > 0.5).to(raw.dtype)
        d_rgb = torch.tanh(raw[:, 2:5]) * 0.5

        base_a = coarse_rgba_up[:, 3:4].clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.log(base_a / (1.0 - base_a))
        alpha = torch.sigmoid(base_logit + d_alpha)

        hidden_rgb = (coarse_rgba_up[:, :3] + d_rgb).clamp(0.0, 1.0)
        rgb = g_vis * src_rgba[:, :3] + (1.0 - g_vis) * hidden_rgb
        return torch.cat([rgb, alpha], dim=1), g_vis


class TiledRefinerExportModule(nn.Module):
    """Wraps a trained GuidedSpatialRefinerNet into a single-input, single-output static-shape
    ONNX graph:
      input:  tile_in  (1, 12, 256, 256) float32
              [src_rgba(4), coarse_rgba_up(4), other_max_a(1), sum_a(1), phase_y(1), phase_x(1)]
      output: rgba_out (1,  4, 256, 256) float32
    Computes gradients and colour mismatch inside the graph so callers only pack 12 channels.
    """

    def __init__(self, net: GuidedSpatialRefinerNet):
        super().__init__()
        self.net = net

    def forward(self, tile_in: torch.Tensor) -> torch.Tensor:
        src_rgba = tile_in[:, 0:4]
        coarse_up = tile_in[:, 4:8]
        other_max = tile_in[:, 8:9]
        sum_alpha = tile_in[:, 9:10]
        phase_yx = tile_in[:, 10:12]

        src_rgb = src_rgba[:, 0:3]
        src_a = src_rgba[:, 3:4]
        c_rgb = coarse_up[:, 0:3]
        c_a = coarse_up[:, 3:4]

        g_rgb = _grad_mag(src_rgb)
        g_sa = _grad_mag(src_a)
        g_ca = _grad_mag(c_a)
        mismatch = (c_rgb - src_rgb).abs().mean(dim=1, keepdim=True)

        feat = torch.cat([
            src_rgba, g_rgb, g_sa,
            coarse_up, g_ca,
            other_max, sum_alpha, mismatch,
            phase_yx,
        ], dim=1)

        s0 = self.net.enc1(self.net.stem(feat))
        s1 = self.net.enc2(F.silu(self.net.down1(s0)))
        s2 = self.net.mid(F.silu(self.net.down2(s1)))

        u1 = F.interpolate(s2, size=(128, 128), mode="bilinear", align_corners=False)
        u1 = self.net.dec2(F.silu(self.net.up2(torch.cat([u1, s1], dim=1))))
        u0 = F.interpolate(u1, size=(256, 256), mode="bilinear", align_corners=False)
        u0 = self.net.dec1(F.silu(self.net.up1(torch.cat([u0, s0], dim=1))))

        raw = self.net.head(u0)
        d_alpha = raw[:, 0:1]
        g_vis = torch.sigmoid(raw[:, 1:2]) * (src_a > 0.5).to(raw.dtype)
        d_rgb = torch.tanh(raw[:, 2:5]) * 0.5

        base_a = c_a.clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.log(base_a / (1.0 - base_a))
        alpha = torch.sigmoid(base_logit + d_alpha)
        hidden_rgb = (c_rgb + d_rgb).clamp(0.0, 1.0)
        rgb = g_vis * src_rgb + (1.0 - g_vis) * hidden_rgb
        return torch.cat([rgb, alpha], dim=1)


def load(path=None):
    net = GuidedSpatialRefinerNet(in_ch=16, base_ch=48)
    if path:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(ck.get("state_dict", ck))
    return TiledRefinerExportModule(net)


def export(mod, path):
    mod = mod.eval().cpu()
    torch.onnx.export(mod, (torch.rand(1, 12, 256, 256),), path, input_names=["tile_in"], output_names=["rgba_out"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
