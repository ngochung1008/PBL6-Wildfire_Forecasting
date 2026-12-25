"""Grid 0.1° E9 — the two network families of the E9 ensemble, outside Modal (CPU inference / checks).

Layers copied verbatim from 33_g010_arch_zoo_modal.py (train_run), so the saved state_dicts load unchanged:
    unet      = u1 (3 heads: 24/48/72h)                     opts.tol -> 6 heads (3 main + 3 on the 3x3 max-pooled target)
    m1s       = M1 with SPPF context: ResSE blocks (GroupNorm, season-aware land-masked SE), SPPF at 1/4 resolution,
                dilated refine (1, 2, 4); w = 48
Only the 3 main heads (outputs [:3]) are used for the forecast.

    net = build(arch, cin, nout, land2d)     # land2d: torch [1, 1, H, W] float, 1 on land pixels of the padded raster
    logits = net(img, season)                # img [B, cin, H, W], season [B, 2] = (sin, cos) of day-of-year of t0+1
"""
from __future__ import annotations


def build(arch: str, cin: int, nout: int, land2d):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    def dc_block(i, o_):  # u1's double conv (BatchNorm)
        return nn.Sequential(nn.Conv2d(i, o_, 3, padding=1), nn.BatchNorm2d(o_), nn.GELU(), nn.Conv2d(o_, o_, 3, padding=1), nn.BatchNorm2d(o_), nn.GELU())

    def masked_mean(x, msk):  # x [B,C,h,w], msk [1,1,h,w]
        return (x * msk).sum((2, 3)) / msk.sum((2, 3)).clamp_min(1)

    def land_at(h, w):
        return (Fn.adaptive_max_pool2d(land2d, (h, w)) > 0).float()

    class SE(nn.Module):
        def __init__(self, c, r=8):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(c + 2, max(c // r, 8)), nn.GELU(), nn.Linear(max(c // r, 8), c), nn.Sigmoid())

        def forward(self, x, season):
            msk = land_at(x.shape[2], x.shape[3])
            z = torch.cat([masked_mean(x, msk), season], 1)
            return x * self.fc(z)[:, :, None, None]

    class ResSE(nn.Module):
        def __init__(self, i, o_, dil=1, p_drop=0.05):
            super().__init__()
            self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o_, 3, padding=dil, dilation=dil)
            self.n2, self.c2 = nn.GroupNorm(8, o_), nn.Conv2d(o_, o_, 3, padding=dil, dilation=dil)
            self.se = SE(o_)
            self.sa = None
            self.skip = nn.Conv2d(i, o_, 1) if i != o_ else nn.Identity()
            self.drop = nn.Dropout2d(p_drop)

        def forward(self, x, season):
            h = self.c1(Fn.gelu(self.n1(x)))
            h = self.c2(self.drop(Fn.gelu(self.n2(h))))
            h = self.se(h, season)
            return self.skip(x) + h

    class SPPF(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.cv1 = nn.Conv2d(c, c // 2, 1)
            self.cv2 = nn.Sequential(nn.Conv2d(c * 2, c, 1), nn.GroupNorm(8, c), nn.GELU())

        def forward(self, x):
            msk = land_at(x.shape[2], x.shape[3])
            y = [self.cv1(x)]
            for _ in range(3):
                z = y[-1] * msk - 1e4 * (1 - msk)
                y.append(Fn.max_pool2d(z, 5, stride=1, padding=2) * msk)
            return x + self.cv2(torch.cat(y, 1))

    class UNet(nn.Module):  # == u1
        def __init__(self, cin, nout, w=64):
            super().__init__()
            self.e1, self.e2, self.e3 = dc_block(cin, w), dc_block(w, 2 * w), dc_block(2 * w, 4 * w)
            self.drop = nn.Dropout2d(0.1)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), dc_block(4 * w, 2 * w)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), dc_block(2 * w, w)
            self.head = nn.Conv2d(w, nout, 1)

        def forward(self, x, season=None):
            a = self.e1(x)
            b = self.e2(Fn.max_pool2d(a, 2))
            c = self.drop(self.e3(Fn.max_pool2d(b, 2)))
            b = self.d2(torch.cat([self.u2(c), b], 1))
            a = self.d1(torch.cat([self.u1(b), a], 1))
            return self.head(a)

    class M1(nn.Module):  # ctx = SPPF (arch 'm1s'), no CBAM
        def __init__(self, cin, nout, w=48):
            super().__init__()
            self.stem = nn.Conv2d(cin, w, 3, padding=1)
            self.e1 = nn.ModuleList([ResSE(w, w), ResSE(w, w)])
            self.e2 = nn.ModuleList([ResSE(w, 2 * w), ResSE(2 * w, 2 * w)])
            self.e3 = nn.ModuleList([ResSE(2 * w, 4 * w), ResSE(4 * w, 4 * w)])
            self.ctx = SPPF(4 * w)
            self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), ResSE(4 * w, 2 * w)
            self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), ResSE(2 * w, w)
            self.refine = nn.ModuleList([ResSE(w, w, dil=r) for r in (1, 2, 4)])
            self.head = nn.Sequential(nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, nout, 1))

        def forward(self, x, season):
            a = self.stem(x)
            for blk in self.e1:
                a = blk(a, season)
            b = Fn.max_pool2d(a, 2)
            for blk in self.e2:
                b = blk(b, season)
            c = Fn.max_pool2d(b, 2)
            for blk in self.e3:
                c = blk(c, season)
            c = self.ctx(c)
            b = self.d2(torch.cat([self.u2(c), b], 1), season)
            a = self.d1(torch.cat([self.u1(b), a], 1), season)
            for blk in self.refine:
                a = blk(a, season)
            return self.head(a)

    if arch == "unet":
        return UNet(cin, nout)
    if arch == "m1s":
        return M1(cin, nout)
    raise ValueError(f"E9 has no arch '{arch}'")
