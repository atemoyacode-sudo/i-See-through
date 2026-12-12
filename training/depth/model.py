"""体の生徒の骨組みで、部位ごとの深度を出す（入力 = 元の絵 4 ch + 24 部位の alpha、出力 = 23 部位の深度 0..1）。

始まりは「生徒の特徴 + 部位ごとの定数（基準 (a) の中央値）」: 増えた入力と深度の出口は 0 で初期化するので、
学習の最初の出力は (a) と同じになる。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..coarse.student_model import make_body_student, BODY_TAGS, HEAD_TAGS

TAGS = BODY_TAGS + HEAD_TAGS
DEPTH_TAGS = [t for t in TAGS if t != "head"]
N_IN = 4 + len(TAGS)


def _widen_conv(conv: nn.Conv2d, extra: int) -> nn.Conv2d:
    new = nn.Conv2d(conv.in_channels + extra, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    bias=conv.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :conv.in_channels] = conv.weight
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class PartDepthNet(nn.Module):
    def __init__(self, init_logit=None, student_path=None):
        super().__init__()
        st = make_body_student()
        if student_path:
            sd = torch.load(student_path, map_location="cpu", weights_only=True)
            sd = sd.get("model", sd)
            st.load_state_dict(sd)
        self.stem, self.e1, self.e2, self.e3 = st.stem, st.e1, st.e2, st.e3
        self.stem[0] = _widen_conv(st.stem[0], len(TAGS))
        self.pos_emb, self.global_tx, self.part_dec = st.pos_emb, st.global_tx, st.part_dec
        self.up3, self.up2, self.up1, self.up0 = st.up3, st.up2, st.up1, st.up0
        self.up0[0] = _widen_conv(st.up0[0], len(TAGS))
        # 部位の問い合わせ: 体の 12 部位は生徒のもの、頭の 11 部位は生徒の 'head' に小さな揺らぎを足したもの
        q = st.part_queries.detach()
        rows = []
        for t in DEPTH_TAGS:
            if t in BODY_TAGS:
                rows.append(q[0, BODY_TAGS.index(t)])
            else:
                hq = q[0, BODY_TAGS.index("head")]
                rows.append(hq + torch.randn_like(hq) * hq.std() * 0.1)
        self.part_queries = nn.Parameter(torch.stack(rows)[None].clone())
        d0, d3 = st.up0[0].out_channels, q.shape[-1]
        self.depth_proj = nn.Linear(d3, d0)
        nn.init.zeros_(self.depth_proj.weight); nn.init.zeros_(self.depth_proj.bias)
        self.depth_head = nn.Conv2d(d0, len(DEPTH_TAGS), 1)
        nn.init.zeros_(self.depth_head.weight)
        with torch.no_grad():
            self.depth_head.bias.copy_(torch.as_tensor(init_logit, dtype=torch.float32) if init_logit is not None
                                       else torch.zeros(len(DEPTH_TAGS)))

    def forward(self, x):
        """x (B, 28, 384, 192) 0..1 → 深度 (B, 23, 384, 192) 0..1（0 = 手前）。"""
        B, _, H, W = x.shape
        s0 = self.stem(x); s1 = self.e1(s0); s2 = self.e2(s1); s3 = self.e3(s2)
        bh, bw = s3.shape[2], s3.shape[3]
        tok = s3.flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.global_tx:
            tok = blk(tok)
        pq = self.part_queries.expand(B, -1, -1)
        for blk in self.part_dec:
            pq = blk(pq, tok)
        feat3 = tok.transpose(1, 2).reshape(B, -1, bh, bw)
        u3 = self.up3(torch.cat([F.interpolate(feat3, size=(H // 8, W // 8), mode="bilinear", align_corners=False), s2], 1))
        u2 = self.up2(torch.cat([F.interpolate(u3, size=(H // 4, W // 4), mode="bilinear", align_corners=False), s1], 1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=(H // 2, W // 2), mode="bilinear", align_corners=False), s0], 1))
        u0 = self.up0(torch.cat([F.interpolate(u1, size=(H, W), mode="bilinear", align_corners=False), x], 1))
        d0 = u0.shape[1]
        dyn = torch.matmul(self.depth_proj(pq), u0.reshape(B, d0, H * W)).reshape(B, len(DEPTH_TAGS), H, W) * (d0 ** -0.5)
        return torch.sigmoid(self.depth_head(u0) + dyn)
