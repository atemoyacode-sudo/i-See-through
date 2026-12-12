"""Two fixed-resolution RGBA students and their shared loss."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BODY_TAGS = [
    "front hair", "back hair", "head", "neck", "neckwear", "topwear", "handwear",
    "bottomwear", "legwear", "footwear", "tail", "wings", "objects",
]
HEAD_TAGS = [
    "headwear", "face", "irides", "eyebrow", "eyewhite", "eyelash",
    "eyewear", "ears", "earwear", "nose", "mouth",
]
SMALL_FACE_IDXS = [HEAD_TAGS.index(t) for t in ("irides", "eyebrow", "eyewhite", "eyelash", "nose", "mouth")]
EAR_FACE_IDXS = [HEAD_TAGS.index(t) for t in ("ears", "earwear")]
FACE_IDX = HEAD_TAGS.index("face")


class _ConvBlock(nn.Module):
    """iGPU-friendly Conv-BN-SiLU + residual depthwise-separable ConvNeXt-style block."""
    def __init__(self, ch: int, expand: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel_size=5, padding=2, groups=ch, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.pw1 = nn.Conv2d(ch, ch * expand, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(ch * expand, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.bn(self.dw(x)))))


class _EagerMHA(nn.Module):
    """Plain MatMul Multi-Head Attention (no fused SDPA op -> exports cleanly to DirectML & CoreML)."""
    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, Nq, C = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q_proj(q_in).reshape(B, Nq, self.heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(kv_in).reshape(B, Nk, self.heads, self.head_dim).permute(0, 2, 3, 1)
        v = self.v_proj(kv_in).reshape(B, Nk, self.heads, self.head_dim).permute(0, 2, 1, 3)
        attn = torch.softmax(torch.matmul(q, k) * self.scale, dim=-1)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(B, Nq, C)
        return self.out_proj(out)


class _TransformerEncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = _EagerMHA(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.ff = nn.Sequential(nn.Linear(dim, hid), nn.SiLU(inplace=True), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.attn(h, h)
        x = x + self.ff(self.n2(x))
        return x


class _CrossPartDecoderBlock(nn.Module):
    """Part queries attend to each other (competition/exclusivity) and cross-attend to image tokens."""
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0):
        super().__init__()
        self.n_self = nn.LayerNorm(dim)
        self.self_attn = _EagerMHA(dim, heads)
        self.n_cross = nn.LayerNorm(dim)
        self.cross_attn = _EagerMHA(dim, heads)
        self.n_ff = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.ff = nn.Sequential(nn.Linear(dim, hid), nn.SiLU(inplace=True), nn.Linear(hid, dim))

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        qh = self.n_self(queries)
        queries = queries + self.self_attn(qh, qh)
        queries = queries + self.cross_attn(self.n_cross(queries), memory)
        queries = queries + self.ff(self.n_ff(queries))
        return queries


class _BottleneckFlowRefiner(nn.Module):
    """Optional ultra-light 4-step Rectified Flow operating strictly on the coarse bottleneck
    (24x12 = 288 tokens for Body, 12x12 = 144 tokens for Head) to sharpen occluded structures."""
    def __init__(self, dim: int, heads: int = 8, n_steps: int = 4):
        super().__init__()
        self.n_steps = n_steps
        self.t_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU(inplace=True), nn.Linear(dim, dim))
        self.cond_fuse = nn.Linear(dim * 2, dim)
        self.block1 = _TransformerEncoderBlock(dim, heads, mlp_ratio=2.5)
        self.block2 = _TransformerEncoderBlock(dim, heads, mlp_ratio=2.5)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, cond_tok: torch.Tensor) -> torch.Tensor:
        # Deterministic Euler flow from initial cond_tok over n_steps (unrolled statically for ONNX!)
        z = cond_tok
        dt = 1.0 / float(self.n_steps)
        for step in range(self.n_steps):
            t_val = torch.full((cond_tok.shape[0], 1, 1), (step + 0.5) * dt,
                               device=cond_tok.device, dtype=cond_tok.dtype)
            te = self.t_embed(t_val)
            h = self.cond_fuse(torch.cat([z, cond_tok], dim=-1)) + te
            h = self.block2(self.block1(h))
            v = self.out_proj(h)
            z = z + dt * v
        return z


class CoarsePartDecomposer(nn.Module):
    """Unified 2-scale Coarse Layer Decomposer for Body (384x192, 13 parts) and Head (192x192, 11 parts).

    Output shape: (B, n_parts, 4, H, W) in [0, 1] (RGBA per part).
    """

    def __init__(
        self,
        n_parts: int,
        in_hw: Tuple[int, int],
        dims: Tuple[int, int, int, int] = (64, 128, 256, 384),
        n_enc_tx: int = 4,
        n_part_tx: int = 3,
        heads: int = 8,
        flow_steps: int = 0,
    ):
        super().__init__()
        self.n_parts = n_parts
        self.in_hw = in_hw
        self.flow_steps = flow_steps
        d0, d1, d2, d3 = dims
        bh, bw = in_hw[0] // 16, in_hw[1] // 16

        # Multi-scale Encoder (replaces SDXL VAE+UNet; designed to accept distilled or WD-SwinV2 features)
        self.stem = nn.Sequential(
            nn.Conv2d(4, d0, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d0),
            nn.SiLU(inplace=True),
            _ConvBlock(d0),
        )  # H/2
        self.e1 = nn.Sequential(
            nn.Conv2d(d0, d1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d1),
            nn.SiLU(inplace=True),
            _ConvBlock(d1),
            _ConvBlock(d1),
        )  # H/4
        self.e2 = nn.Sequential(
            nn.Conv2d(d1, d2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d2),
            nn.SiLU(inplace=True),
            _ConvBlock(d2),
            _ConvBlock(d2),
            _ConvBlock(d2),
        )  # H/8
        self.e3 = nn.Sequential(
            nn.Conv2d(d2, d3, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d3),
            nn.SiLU(inplace=True),
            _ConvBlock(d3),
            _ConvBlock(d3),
        )  # H/16

        # Fixed learned 2D positional embedding for static-shape bottleneck (bh * bw tokens)
        self.pos_emb = nn.Parameter(torch.randn(1, bh * bw, d3) * 0.02)
        self.global_tx = nn.ModuleList([_TransformerEncoderBlock(d3, heads=heads) for _ in range(n_enc_tx)])
        self.flow = _BottleneckFlowRefiner(d3, heads=heads, n_steps=flow_steps) if flow_steps > 0 else None

        # Cross-part competition transformer (parts negotiate visibility & occlusion!)
        self.part_queries = nn.Parameter(torch.randn(1, n_parts, d3) * 0.02)
        self.part_dec = nn.ModuleList([_CrossPartDecoderBlock(d3, heads=heads) for _ in range(n_part_tx)])

        # Shared multi-scale U-Net decoder
        self.up3 = nn.Sequential(nn.Conv2d(d3 + d2, d2, 3, padding=1, bias=False), nn.BatchNorm2d(d2), nn.SiLU(inplace=True), _ConvBlock(d2))
        self.up2 = nn.Sequential(nn.Conv2d(d2 + d1, d1, 3, padding=1, bias=False), nn.BatchNorm2d(d1), nn.SiLU(inplace=True), _ConvBlock(d1))
        self.up1 = nn.Sequential(nn.Conv2d(d1 + d0, d0, 3, padding=1, bias=False), nn.BatchNorm2d(d0), nn.SiLU(inplace=True), _ConvBlock(d0))
        self.up0 = nn.Sequential(nn.Conv2d(d0 + 4, d0, 3, padding=1, bias=False), nn.BatchNorm2d(d0), nn.SiLU(inplace=True), _ConvBlock(d0))

        # Per-part dynamic kernel + mask/colour head (Mask2Former-style part-conditioned projection!)
        # Each part k gets its own learned spatial weight vector from part_emb[k] plus shared fine features
        self.part_alpha_proj = nn.Linear(d3, d0)
        self.part_rgb_proj = nn.Linear(d3, d0 * 3)
        self.shared_part_head = nn.Conv2d(d0, n_parts * 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        s0 = self.stem(x)   # H/2
        s1 = self.e1(s0)    # H/4
        s2 = self.e2(s1)    # H/8
        s3 = self.e3(s2)    # H/16

        bh, bw = s3.shape[2], s3.shape[3]
        tok = s3.flatten(2).transpose(1, 2) + self.pos_emb  # (B, bh*bw, d3)
        for blk in self.global_tx:
            tok = blk(tok)
        if self.flow is not None:
            tok = self.flow(tok)

        pq = self.part_queries.expand(B, -1, -1)
        for blk in self.part_dec:
            pq = blk(pq, tok)  # (B, n_parts, d3)

        feat3 = tok.transpose(1, 2).reshape(B, -1, bh, bw)
        u3 = self.up3(torch.cat([F.interpolate(feat3, size=(H // 8, W // 8), mode="bilinear", align_corners=False), s2], dim=1))
        u2 = self.up2(torch.cat([F.interpolate(u3, size=(H // 4, W // 4), mode="bilinear", align_corners=False), s1], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=(H // 2, W // 2), mode="bilinear", align_corners=False), s0], dim=1))
        u0 = self.up0(torch.cat([F.interpolate(u1, size=(H, W), mode="bilinear", align_corners=False), x], dim=1))  # (B, d0, H, W)

        # Combine dense shared part logits with dynamic part-query spatial inner products
        base_logits = self.shared_part_head(u0).reshape(B, self.n_parts, 4, H, W)
        # Dynamic per-part alpha & RGB modulation via standard MatMul (ONNX/DirectML/CoreML friendly!)
        d0 = u0.shape[1]
        u0_flat = u0.reshape(B, d0, H * W)  # (B, d0, HW)
        dyn_a = torch.matmul(self.part_alpha_proj(pq), u0_flat).reshape(B, self.n_parts, 1, H, W) * (d0 ** -0.5)
        dyn_rgb = torch.matmul(
            self.part_rgb_proj(pq).reshape(B, self.n_parts * 3, d0), u0_flat
        ).reshape(B, self.n_parts, 3, H, W) * (d0 ** -0.5)

        rgb = torch.sigmoid(base_logits[:, :, 0:3] + dyn_rgb)
        alpha = torch.sigmoid(base_logits[:, :, 3:4] + dyn_a)
        return torch.cat([rgb, alpha], dim=2)


def make_body_student(flow_steps: int = 0) -> CoarsePartDecomposer:
    """Body 384x192 student."""
    return CoarsePartDecomposer(
        n_parts=len(BODY_TAGS), in_hw=(384, 192),
        dims=(64, 128, 256, 384), n_enc_tx=4, n_part_tx=3, heads=8, flow_steps=flow_steps,
    )


def make_head_student(flow_steps: int = 0) -> CoarsePartDecomposer:
    """Head 192x192 student."""
    return CoarsePartDecomposer(
        n_parts=len(HEAD_TAGS), in_hw=(192, 192),
        dims=(48, 96, 192, 320), n_enc_tx=3, n_part_tx=3, heads=8, flow_steps=flow_steps,
    )


class RigSafetyLoss(nn.Module):
    """3D-rig safety loss for Stage 1 distillation:
      1. Weighted Alpha L1 + edge-gradient L1
      2. Occluded-region emphasized RGB L1 (x2.5 on hidden pixels where layer != source)
      3. Coverage guard: union of predicted layers must cover all opaque source pixels
         (prevents missing shoes / missing skirt hems!)
      4. Face-part spread guard (for head pass): caps small face parts' area relative to `face`
         (prevents spread nose/mouth/eyebrow failures!)
    """

    def __init__(self, is_head: bool = False):
        super().__init__()
        self.is_head = is_head

    def forward(self, pred: torch.Tensor, gt: torch.Tensor, src: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        # pred, gt: (B, K, 4, H, W); src: (B, 4, H, W)
        pr_rgb, pr_a = pred[:, :, :3], pred[:, :, 3:4]
        gt_rgb, gt_a = gt[:, :, :3], gt[:, :, 3:4]
        src_rgb = src[:, None, :3]
        src_a = src[:, None, 3:4]

        # 1. Alpha + edge L1
        loss_a = (pr_a - gt_a).abs().mean()
        gx_p = pr_a[..., :, 1:] - pr_a[..., :, :-1]
        gx_g = gt_a[..., :, 1:] - gt_a[..., :, :-1]
        gy_p = pr_a[..., 1:, :] - pr_a[..., :-1, :]
        gy_g = gt_a[..., 1:, :] - gt_a[..., :-1, :]
        loss_edge = (gx_p - gx_g).abs().mean() + (gy_p - gy_g).abs().mean()

        # 2. Occluded-emphasized RGB L1 inside active GT alpha
        active = (gt_a > 0.08).float()
        is_hidden = ((gt_rgb - src_rgb).abs().amax(dim=2, keepdim=True) > 0.08).float() * active
        w_rgb = active * (1.0 + 1.5 * is_hidden)
        loss_rgb = (w_rgb * (pr_rgb - gt_rgb).abs()).sum() / (w_rgb.sum() * 3.0 + 1e-5)

        # 3. Coverage guard: source foreground must be covered by max_k alpha_k
        union_a = pr_a.amax(dim=1, keepdim=True)  # (B, 1, 1, H, W)
        gt_union = gt_a.amax(dim=1, keepdim=True)
        # Only require coverage where GT itself covers the source (e.g., head pass excludes body)
        req_cov = torch.minimum(src_a, (gt_union > 0.5).float())
        loss_cov = F.relu(req_cov - union_a).mean()

        # 4. Face-part spread guard (head pass only)
        loss_spread = pred.new_zeros(())
        if self.is_head and pred.shape[1] == len(HEAD_TAGS):
            face_area = pr_a[:, FACE_IDX].sum(dim=(-3, -2, -1)).clamp_min(10.0)  # (B,)
            pen = pred.new_zeros(())
            for idx in SMALL_FACE_IDXS:
                ratio = pr_a[:, idx].sum(dim=(-3, -2, -1)) / face_area
                pen = pen + F.relu(ratio - 0.11).mean()
            for idx in EAR_FACE_IDXS:
                ratio = pr_a[:, idx].sum(dim=(-3, -2, -1)) / face_area
                pen = pen + F.relu(ratio - 0.28).mean()
            loss_spread = pen

        total = 2.0 * loss_a + 1.0 * loss_edge + 1.5 * loss_rgb + 1.5 * loss_cov + 0.5 * loss_spread
        return total, {
            "total": round(float(total.item()), 4),
            "alpha": round(float(loss_a.item()), 4),
            "rgb": round(float(loss_rgb.item()), 4),
            "cov": round(float(loss_cov.item()), 4),
            "spread": round(float(loss_spread.item()), 4),
        }
