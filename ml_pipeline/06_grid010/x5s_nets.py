"""Grid 0.1° X5s (v8) — the GNN family (X2 'gnn') outside Modal (CPU inference / checks).

Layers copied verbatim from 48_g010_v8_zoo_modal.py (train_run: grid_edges, GINE, GNN), so the saved state_dicts load
unchanged. The graph (edges, static edge features, 4x4 coarse mesh) is stored as buffers in every state_dict;
graph_buffers() rebuilds it from the raster and the static table exactly as the training code did (packaging check).

    net = build_gnn(state, cin, nout, pix, H, W)   # state: the saved state_dict; pix: cell -> padded-raster pixel index
    logits = net(img, season, wind)                # img [B, cin, H, W] (the E9 input raster), season [B, 2],
                                                   # wind [B, 2, cells] = raw 13:00 u, v wind (m/s) at t0
Only the 3 main heads (outputs [:3]) exist (nout = 3).
"""
from __future__ import annotations

GRAPH_KEYS = ("src", "dst", "de", "dn", "deg", "ef_st", "cidx", "ccount", "csrc", "cdst", "cde", "cdn", "cdeg", "cef_st")


def grid_edges(ii, jj, n, hh, ww):
    """directed 8-neighbour edges src -> dst on a grid of n nodes at (ii, jj); displacement src -> dst (east, north)"""
    import torch

    dev = ii.device
    lut = torch.full((hh + 2, ww + 2), -1, dtype=torch.long, device=dev)
    lut[ii + 1, jj + 1] = torch.arange(n, device=dev)
    src, dst, de, dn = [], [], [], []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb = lut[ii + 1 + di, jj + 1 + dj]
            m = nb >= 0
            src.append(nb[m])
            dst.append(torch.arange(n, device=dev)[m])
            de.append(torch.full((int(m.sum()),), float(-dj), device=dev))
            dn.append(torch.full((int(m.sum()),), float(di), device=dev))
    src, dst, de, dn = torch.cat(src), torch.cat(dst), torch.cat(de), torch.cat(dn)
    ln = torch.sqrt(de ** 2 + dn ** 2)
    deg = torch.bincount(dst, minlength=n).float().clamp_min(1)
    return src, dst, de / ln, dn / ln, ln, deg


def graph_buffers(i, j, H0: int, W0: int, static, static_names: list[str]) -> dict:
    """the graph buffers of GNN.__init__ in 48_g010_v8_zoo_modal.py; static [S, cells] = X_static (training-time table)"""
    import torch

    ST = torch.as_tensor(static).float()
    st_z = (ST - ST.mean(1, keepdim=True)) / ST.std(1, keepdim=True).clamp_min(1e-3)
    ii, jj = torch.as_tensor(i).long(), torch.as_tensor(j).long()
    N = len(ii)
    s_, d_, de_, dn_, ln_, deg = grid_edges(ii, jj, N, H0, W0)
    el, tc, fr = st_z[static_names.index("px_elev_mean")], st_z[static_names.index("px_treecover2000")], st_z[static_names.index("forest_ratio")]
    coast = (torch.bincount(d_, minlength=N) < 8).float()
    out = {"src": s_, "dst": d_, "de": de_, "dn": dn_, "deg": deg,
           "ef_st": torch.stack([de_, dn_, ln_ - 1, el[d_] - el[s_], (tc[d_] - tc[s_]).abs(), fr[s_], coast[d_]], -1)}
    ci, cj = ii // 4, jj // 4
    wc = (W0 + 3) // 4
    uk, cidx = torch.unique(ci * wc + cj, return_inverse=True)
    nc = len(uk)
    cs, cd, cde, cdn, cln, cdeg = grid_edges(uk // wc, uk % wc, nc, (H0 + 3) // 4, wc)
    out.update({"cidx": cidx, "ccount": torch.bincount(cidx, minlength=nc).float(), "csrc": cs, "cdst": cd, "cde": cde, "cdn": cdn,
                "cdeg": cdeg, "cef_st": torch.stack([cde, cdn, cln - 1], -1)})
    return out


def build_gnn(state: dict, cin: int, nout: int, pix, H: int, W: int, d: int = 96):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    pix_t = torch.as_tensor(pix).long()

    def to_img(feats):  # [B, c, N] -> [B, c, H, W]
        B = feats.shape[0]
        img = torch.zeros(B, feats.shape[1], H * W, dtype=feats.dtype)
        img[:, :, pix_t] = feats
        return img.view(B, -1, H, W)

    class GINE(nn.Module):
        def __init__(self, d, de_):
            super().__init__()
            self.e = nn.Linear(de_, d)
            self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.norm = nn.LayerNorm(d)
            self.eps = nn.Parameter(torch.zeros(1))

        def forward(self, h, src, dst, ef, deg):  # h [B, n, d], ef [B, E, de]
            msg = Fn.gelu(h[:, src] + self.e(ef))
            agg = torch.zeros_like(h).index_add_(1, dst, msg) / deg[None, :, None]
            return h + self.mlp(self.norm((1 + self.eps) * h + agg))

    class GNN(nn.Module):
        def __init__(self):
            super().__init__()
            for k_ in GRAPH_KEYS:
                self.register_buffer(k_, state[k_].clone())
            self.nc, self.d = int(len(state["ccount"])), d
            self.enc = nn.Sequential(nn.Linear(cin, d), nn.GELU(), nn.Linear(d, d))
            self.season = nn.Linear(2, d)
            self.fine1 = nn.ModuleList([GINE(d, 9) for _ in range(2)])
            self.coarse = nn.ModuleList([GINE(d, 5) for _ in range(2)])
            self.up = nn.Linear(d, d)
            self.fine2 = nn.ModuleList([GINE(d, 9) for _ in range(2)])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, nout))

        def forward(self, x, season, aux):
            B = x.shape[0]
            h = self.enc(x.float().view(B, x.shape[1], H * W)[:, :, pix_t].transpose(1, 2)) + self.season(season.float())[:, None]
            u, v = aux[:, 0].float(), aux[:, 1].float()
            wp = (u[:, self.src] * self.de + v[:, self.src] * self.dn) / 5.0  # wind at the source along the edge
            ef = torch.cat([self.ef_st[None].expand(B, -1, -1), wp[..., None], wp.abs()[..., None]], -1)
            for lyr in self.fine1:
                h = lyr(h, self.src, self.dst, ef, self.deg)
            cnt = self.ccount[None, :, None]
            hc = torch.zeros(B, self.nc, self.d).index_add_(1, self.cidx, h) / cnt
            uc = torch.zeros(B, self.nc).index_add_(1, self.cidx, u) / cnt[..., 0]
            vc = torch.zeros(B, self.nc).index_add_(1, self.cidx, v) / cnt[..., 0]
            wc_ = (uc[:, self.csrc] * self.cde + vc[:, self.csrc] * self.cdn) / 5.0
            efc = torch.cat([self.cef_st[None].expand(B, -1, -1), wc_[..., None], wc_.abs()[..., None]], -1)
            for lyr in self.coarse:
                hc = lyr(hc, self.csrc, self.cdst, efc, self.cdeg)
            h = h + self.up(hc[:, self.cidx])
            for lyr in self.fine2:
                h = lyr(h, self.src, self.dst, ef, self.deg)
            return to_img(self.head(h).transpose(1, 2))  # [B, nout, H, W]

    net = GNN()
    net.load_state_dict(state)  # strict: same layers and buffers as the training code
    return net.eval()
