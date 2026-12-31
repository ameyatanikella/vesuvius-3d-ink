"""Torch reader for the publicly released hybrid 3D / 2D checkpoints.

Compatible with ScrollPrize/villa's LocalDepthFusionStem and BasicBlockD.
The public model and the reference implementation are MIT licensed.
"""

import torch
import torch.nn.functional as F
from torch import nn


class Unit(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, active=True, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(cout, affine=True)
        self.active = active

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.leaky_relu_(x, 0.01) if self.active else x


class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = Unit(cin, cout, stride=stride)
        self.conv2 = Unit(cout, cout, active=False)
        branch = []
        if stride > 1:
            branch.append(nn.AvgPool2d(stride, stride))
        if cin != cout:
            branch.append(Unit(cin, cout, k=1, active=False, bias=False))
        self.skip = nn.Sequential(*branch)

    def forward(self, x):
        return F.leaky_relu_(self.conv2(self.conv1(x)) + self.skip(x), 0.01)


def nest(**kwargs):
    mod = nn.Module()
    for k, v in kwargs.items():
        mod.add_module(k, v)
    return mod


class Reader(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        ch = cfg.get("features_per_stage", [32, 64, 128, 256, 320, 320])
        n = cfg.get("n_blocks_per_stage", [1, 3, 4, 6, 6, 6])
        w = cfg.get("stem_channels", 16)
        self.depth_fusion = nest(
            features=nn.Sequential(
                nn.Conv3d(1, w, 3, padding=1, bias=False),
                nn.InstanceNorm3d(w, affine=True),
                nn.LeakyReLU(0.01),
                nn.Conv3d(w, w, 3, padding=1, bias=False),
                nn.InstanceNorm3d(w, affine=True),
                nn.LeakyReLU(0.01),
            ),
            attention_logits=nn.Conv3d(w, 1, 1),
        )
        start = nest(convs=nn.Sequential(Unit(w * 2, ch[0])))
        stages = []
        for i, (c, rep) in enumerate(zip(ch, n)):
            layers = [Residual(ch[i - 1] if i else ch[0], c, 2 if i else 1)]
            layers += [Residual(c, c, 1) for _ in range(rep - 1)]
            stages.append(nest(blocks=nn.Sequential(*layers)))
        up = []
        merges = []
        for a, b in zip(ch[::-1], ch[-2::-1]):
            up.append(nn.ConvTranspose2d(a, b, 2, stride=2))
            merges.append(nest(convs=nn.Sequential(Unit(b * 2, b))))
        self.network = nest(
            shared_encoder=nest(stem=start, stages=nn.ModuleList(stages)),
            shared_decoder=nest(transpconvs=nn.ModuleList(up), stages=nn.ModuleList(merges)),
            task_heads=nest(ink=nn.Conv2d(ch[0], 1, 1)),
        )

    def forward(self, x):
        f = self.depth_fusion.features(x)
        a = self.depth_fusion.attention_logits(f).float().softmax(2).to(f.dtype)
        x = torch.cat(((a * f).sum(2), f.amax(2)), 1)
        return self.body(x)

    def body(self, x):
        enc = self.network.shared_encoder
        x = enc.stem.convs(x)
        skips = []
        for level in enc.stages:
            x = level.blocks(x)
            skips.append(x)
        dec = self.network.shared_decoder
        for u, block, skip in zip(dec.transpconvs, dec.stages, skips[-2::-1]):
            x = block.convs(torch.cat([u(x), skip], 1))
        return self.network.task_heads.ink(x)[:, 0]
