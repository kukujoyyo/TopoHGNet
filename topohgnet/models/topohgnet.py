import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        act: str = "gelu",
    ):
        super().__init__()
        pad = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        if act == "gelu":
            self.act = nn.GELU()
        elif act == "prelu":
            self.act = nn.PReLU(out_ch)
        elif act == "relu":
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        pad = ((kernel_size - 1) // 2) * dilation
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        return self.act(self.bn2(self.pw(x)))


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    b, c, h, w = x.shape
    if c % groups != 0:
        return x
    x = x.view(b, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.view(b, c, h, w)


class ConditionalPositionalEncoding(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dw(x)


class BidirectionalDiagonalGraphConv(nn.Module):
    """
    Bidirectional diagonal graph construction (BDGC) operating in O(HW) time and memory.
    Queries aspect-ratio-adaptive row and column anchors along both principal (NW-SE)
    and anti-diagonal (NE-SW) manifolds with learnable sigmoid affinity gates.
    """

    def __init__(
        self,
        channels: int,
        init_tau: float = 0.90,
        init_beta: float = 5.0,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.cpe = ConditionalPositionalEncoding(channels, kernel_size=7)
        self.in_proj = ConvBNAct(channels, channels, kernel_size=1, act="gelu")

        self.tau_main = nn.Parameter(torch.tensor(init_tau, dtype=torch.float32))
        self.raw_beta_main = nn.Parameter(
            torch.tensor(math.log(math.exp(init_beta - 1.0) - 1.0), dtype=torch.float32)
        )
        if bidirectional:
            self.tau_anti = nn.Parameter(torch.tensor(init_tau, dtype=torch.float32))
            self.raw_beta_anti = nn.Parameter(
                torch.tensor(math.log(math.exp(init_beta - 1.0) - 1.0), dtype=torch.float32)
            )

        self.aniso_h = nn.Conv2d(
            channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels, bias=False
        )
        self.aniso_v = nn.Conv2d(
            channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False
        )

        in_mult = 3 if bidirectional else 2
        self.msg_fuse = ConvBNAct(channels * in_mult, channels, kernel_size=1, act="gelu")
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.last_attn: Optional[Dict[str, torch.Tensor]] = None

    @staticmethod
    def _sample_diagonal_anchors(x: torch.Tensor, x_norm: torch.Tensor, anti: bool = False):
        _, _, h, w = x.shape
        device = x.device
        rows = torch.arange(h, device=device)
        cols = torch.arange(w, device=device)
        if w > 1 and h > 1:
            col_for_row = torch.div(rows * (w - 1), (h - 1), rounding_mode="floor")
            row_for_col = torch.div(cols * (h - 1), (w - 1), rounding_mode="floor")
        else:
            col_for_row = torch.zeros_like(rows)
            row_for_col = torch.zeros_like(cols)

        if anti:
            col_for_row = (w - 1) - col_for_row
            row_for_col = (h - 1) - row_for_col

        d_row = x[:, :, rows, col_for_row].unsqueeze(-1)
        d_col = x[:, :, row_for_col, cols].unsqueeze(-2)
        dn_row = x_norm[:, :, rows, col_for_row].unsqueeze(-1)
        dn_col = x_norm[:, :, row_for_col, cols].unsqueeze(-2)
        return d_row, d_col, dn_row, dn_col

    def _directional_agg(
        self,
        x: torch.Tensor,
        x_norm: torch.Tensor,
        tau: torch.Tensor,
        raw_beta: torch.Tensor,
        anti: bool,
    ):
        d_row, d_col, dn_row, dn_col = self._sample_diagonal_anchors(x, x_norm, anti=anti)
        dist_row = torch.norm((x_norm - dn_row).float(), p=2, dim=1, keepdim=True).to(x.dtype)
        dist_col = torch.norm((x_norm - dn_col).float(), p=2, dim=1, keepdim=True).to(x.dtype)

        beta = (F.softplus(raw_beta) + 1.0).to(x.dtype)
        tau_c = tau.to(x.dtype)
        gate_row = torch.sigmoid(beta * (tau_c - dist_row))
        gate_col = torch.sigmoid(beta * (tau_c - dist_col))

        agg_nbr = 0.5 * (gate_row * d_row + gate_col * d_col)
        gate_max = torch.maximum(gate_row, gate_col)
        msg = 0.5 * (x * gate_max + agg_nbr)
        return msg, gate_max

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        identity = x
        h = self.in_proj(self.cpe(x))
        h_norm = F.normalize(h.float(), p=2, dim=1, eps=1e-6).to(h.dtype)

        msg_main, gate_main = self._directional_agg(
            h, h_norm, self.tau_main, self.raw_beta_main, anti=False
        )
        h_aniso = h + 0.5 * (self.aniso_h(h) + self.aniso_v(h))

        if self.bidirectional:
            msg_anti, gate_anti = self._directional_agg(
                h, h_norm, self.tau_anti, self.raw_beta_anti, anti=True
            )
            if save_attn:
                self.last_attn = {
                    "gate_main": gate_main.detach(),
                    "gate_anti": gate_anti.detach(),
                }
            fused = self.msg_fuse(torch.cat([h_aniso, msg_main, msg_anti], dim=1))
        else:
            if save_attn:
                self.last_attn = {"gate_main": gate_main.detach()}
            fused = self.msg_fuse(torch.cat([h_aniso, msg_main], dim=1))
        return F.gelu(self.out_proj(fused) + identity)


class UnidirectionalHardDiagConv(nn.Module):
    """Unidirectional hard-L1 diagonal thresholding variant used in Stage-2 ablations."""

    def __init__(self, channels: int):
        super().__init__()
        self.cpe = ConditionalPositionalEncoding(channels, kernel_size=7)
        self.fc1 = ConvBNAct(channels, channels, kernel_size=1, act="none")
        self.threshold = nn.Parameter(torch.tensor(0.5))
        self.nn = ConvBNAct(channels * 2, channels, kernel_size=1, act="gelu")
        self.fc2 = ConvBNAct(channels, channels, kernel_size=1, act="none")

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        identity = x
        h = self.fc1(self.cpe(x))
        _, _, height, width = h.shape
        rows = torch.arange(height, device=h.device)
        cols = torch.arange(width, device=h.device)
        c_idx = torch.div(rows * max(width - 1, 1), max(height - 1, 1), rounding_mode="floor")
        r_idx = torch.div(cols * max(height - 1, 1), max(width - 1, 1), rounding_mode="floor")
        d_row = h[:, :, rows, c_idx].unsqueeze(-1)
        d_col = h[:, :, r_idx, cols].unsqueeze(-2)
        t1 = h - d_row
        t2 = h - d_col
        m1 = (torch.norm(t1, p=1, dim=1, keepdim=True) < self.threshold).float() * (-t1)
        m2 = (torch.norm(t2, p=1, dim=1, keepdim=True) < self.threshold).float() * (-t2)
        m = torch.maximum(m1, m2)
        out = self.fc2(self.nn(torch.cat([h, h * m], dim=1)))
        return F.gelu(out + identity)


class SVGAAxialGraphConv(nn.Module):
    """Static sparse axial graph aggregation (MobileViG-style SVGA)."""

    def __init__(self, channels: int, stride_k: int = 4):
        super().__init__()
        self.stride_k = stride_k
        self.cpe = ConditionalPositionalEncoding(channels, kernel_size=7)
        self.in_proj = ConvBNAct(channels, channels, kernel_size=1, act="gelu")
        self.mr_conv = ConvBNAct(channels * 2, channels, kernel_size=1, act="gelu")
        self.out_proj = ConvBNAct(channels, channels, kernel_size=1, act="none")

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        identity = x
        h = self.in_proj(self.cpe(x))
        _, _, height, width = h.shape
        max_rel = torch.zeros_like(h)
        k = self.stride_k
        for shift in range(k, min(max(height, width), 4 * k) + 1, k):
            if shift < height:
                max_rel = torch.maximum(max_rel, torch.roll(h, shifts=shift, dims=2) - h)
            if shift < width:
                max_rel = torch.maximum(max_rel, torch.roll(h, shifts=shift, dims=3) - h)
        out = self.out_proj(self.mr_conv(torch.cat([h, max_rel], dim=1)))
        return F.gelu(out + identity)


class DAGCAxialGraphConv(nn.Module):
    """Dynamic axial graph construction (GreedyViG-style DAGC)."""

    def __init__(self, channels: int, stride_k: int = 4):
        super().__init__()
        self.stride_k = stride_k
        self.cpe = ConditionalPositionalEncoding(channels, kernel_size=7)
        self.in_proj = ConvBNAct(channels, channels, kernel_size=1, act="gelu")
        self.mr_conv = ConvBNAct(channels * 2, channels, kernel_size=1, act="gelu")
        self.out_proj = ConvBNAct(channels, channels, kernel_size=1, act="none")

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        identity = x
        h = self.in_proj(self.cpe(x))
        h_n = F.normalize(h.float(), p=2, dim=1, eps=1e-6).to(h.dtype)
        _, _, height, width = h.shape
        dists, rels = [], []
        k = self.stride_k
        for shift in range(k, min(max(height, width), 6 * k) + 1, k):
            if shift < height:
                hr = torch.roll(h, shifts=shift, dims=2)
                hnr = torch.roll(h_n, shifts=shift, dims=2)
                dists.append(torch.norm((h_n - hnr).float(), p=2, dim=1, keepdim=True).to(h.dtype))
                rels.append(hr - h)
            if shift < width:
                hc = torch.roll(h, shifts=shift, dims=3)
                hnc = torch.roll(h_n, shifts=shift, dims=3)
                dists.append(torch.norm((h_n - hnc).float(), p=2, dim=1, keepdim=True).to(h.dtype))
                rels.append(hc - h)
        if len(dists) > 0:
            d_stack = torch.stack(dists, dim=0)
            mu = d_stack.mean(dim=0, keepdim=True)
            std = d_stack.std(dim=0, keepdim=True) + 1e-6
            mask = (d_stack < (mu - 0.25 * std)).to(h.dtype)
            r_stack = torch.stack(rels, dim=0) * mask
            max_rel = r_stack.max(dim=0)[0]
        else:
            max_rel = torch.zeros_like(h)
        out = self.out_proj(self.mr_conv(torch.cat([h, max_rel], dim=1)))
        return F.gelu(out + identity)


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward_gate(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        return torch.sigmoid(self.bn(self.conv(torch.cat([avg_out, max_out], dim=1))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.forward_gate(x)


class PrototypeHypergraphBlock(nn.Module):
    """
    Single-pass Prototype Hypergraph Block (PHB).
    Synthesizes soft vertex-hyperedge incidence weights via learnable prototypes
    and performs associative O(NEK) degree-normalized spectral propagation.
    """

    def __init__(self, in_channels: int, bottleneck_k: int = 24, num_hyperedges: int = 24):
        super().__init__()
        self.in_channels = in_channels
        self.k = bottleneck_k
        self.num_hyperedges = num_hyperedges

        self.spatial_gate = SpatialGate()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, max(in_channels // 8, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(in_channels // 8, 8), in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.reduce = ConvBNAct(in_channels, bottleneck_k, kernel_size=1, act="gelu")

        self.prototypes = nn.Parameter(
            torch.randn(num_hyperedges, bottleneck_k) * (1.0 / math.sqrt(bottleneck_k))
        )
        self.raw_temp = nn.Parameter(torch.tensor(-1.5))
        self.affinity_bias = nn.Parameter(torch.zeros(1, 1, num_hyperedges))

        self.hyperedge_weight = nn.Parameter(torch.ones(1, num_hyperedges, 1))
        self.edge_mlp = nn.Sequential(
            nn.Linear(bottleneck_k, bottleneck_k),
            nn.GELU(),
            nn.Linear(bottleneck_k, bottleneck_k),
        )
        self.node_theta = nn.Linear(bottleneck_k, bottleneck_k, bias=False)
        self.gamma = nn.Parameter(torch.full((1, bottleneck_k, 1, 1), 0.25))
        self.out_proj = ConvBNAct(bottleneck_k, bottleneck_k, kernel_size=3, act="gelu")

        self.last_incidence: Optional[torch.Tensor] = None

    def orthogonality_loss(self) -> torch.Tensor:
        p_norm = F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-6)
        gram = torch.matmul(p_norm, p_norm.t())
        eye = torch.eye(self.num_hyperedges, device=gram.device, dtype=gram.dtype)
        return F.mse_loss(gram, eye)

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        orig_dtype = x.dtype
        b, _, h, w = x.shape

        s_gate = self.spatial_gate.forward_gate(x)
        x_att = (x * s_gate) * self.se(x)
        z = self.reduce(x_att)  # (B, K, H, W)

        # Keep degree normalization in FP32 under mixed precision
        v = z.float().flatten(2).transpose(1, 2).contiguous()  # (B, N, K)
        v_norm = F.normalize(v, p=2, dim=-1, eps=1e-6)
        p_norm = F.normalize(self.prototypes.float(), p=2, dim=-1, eps=1e-6)

        temp = F.softplus(self.raw_temp.float()) + 0.08
        sim = torch.matmul(v_norm, p_norm.t())  # (B, N, E)
        inc = (
            F.softmax(sim / temp, dim=-1) * torch.sigmoid(4.0 * sim + self.affinity_bias.float())
            + 1e-6
        )

        if save_attn:
            self.last_incidence = inc.detach().transpose(1, 2).reshape(b, self.num_hyperedges, h, w)

        dv_inv_sqrt = (inc.sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
        de_inv = (inc.sum(dim=1, keepdim=True) + 1e-6).reciprocal()

        v_scaled = v * dv_inv_sqrt
        u = torch.bmm(inc.transpose(1, 2), v_scaled) * de_inv.transpose(1, 2)  # (B, E, K)

        w_e = F.softplus(self.hyperedge_weight.float())
        u_refined = (u + self.edge_mlp(u.to(orig_dtype)).float()) * w_e
        u_proj = self.node_theta(u_refined.to(orig_dtype)).float()

        v_out = (torch.bmm(inc, u_proj) * dv_inv_sqrt).to(orig_dtype)
        out_map = v_out.transpose(1, 2).reshape(b, self.k, h, w).contiguous()

        fused = z + self.gamma.to(orig_dtype) * (out_map * (0.5 + 0.5 * s_gate))
        return self.out_proj(fused)


class ProxyTokenAttentionBlock(nn.Module):
    """Matched-budget learnable proxy-token cross-attention baseline (ISAB style)."""

    def __init__(self, in_channels: int, bottleneck_k: int = 24, num_proxies: int = 24):
        super().__init__()
        self.k = bottleneck_k
        self.num_proxies = num_proxies
        self.scale = 1.0 / math.sqrt(bottleneck_k)

        self.reduce = ConvBNAct(in_channels, bottleneck_k, kernel_size=1, act="gelu")
        self.proxies = nn.Parameter(torch.randn(1, num_proxies, bottleneck_k) * self.scale)

        self.k_agg = nn.Linear(bottleneck_k, bottleneck_k, bias=False)
        self.v_agg = nn.Linear(bottleneck_k, bottleneck_k, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(bottleneck_k, bottleneck_k),
            nn.GELU(),
            nn.Linear(bottleneck_k, bottleneck_k),
        )
        self.q_brd = nn.Linear(bottleneck_k, bottleneck_k, bias=False)
        self.k_brd = nn.Linear(bottleneck_k, bottleneck_k, bias=False)
        self.v_brd = nn.Linear(bottleneck_k, bottleneck_k, bias=False)

        self.gamma = nn.Parameter(torch.full((1, bottleneck_k, 1, 1), 0.25))
        self.out_proj = ConvBNAct(bottleneck_k, bottleneck_k, kernel_size=3, act="gelu")

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        orig_dtype = x.dtype
        b, _, h, w = x.shape
        z = self.reduce(x)
        v = z.flatten(2).transpose(1, 2).contiguous()

        q_p = self.proxies.expand(b, -1, -1).to(v.dtype)
        attn_agg = F.softmax(
            torch.bmm(q_p.float(), self.k_agg(v).float().transpose(1, 2)) * self.scale, dim=-1
        )
        u = torch.bmm(attn_agg, self.v_agg(v).float())
        u_ref = (u + self.edge_mlp(u.to(orig_dtype)).float()).to(orig_dtype)

        attn_brd = F.softmax(
            torch.bmm(self.q_brd(v).float(), self.k_brd(u_ref).float().transpose(1, 2))
            * self.scale,
            dim=-1,
        )
        v_out = torch.bmm(attn_brd, self.v_brd(u_ref).float()).to(orig_dtype)
        out_map = v_out.transpose(1, 2).reshape(b, self.k, h, w).contiguous()
        return self.out_proj(z + self.gamma.to(orig_dtype) * out_map)


class IterativeFCMHypergraphBlock(nn.Module):
    """Iterative fuzzy c-means hypergraph block used for Stage-3 runtime/mechanism comparison."""

    def __init__(
        self,
        in_channels: int,
        bottleneck_k: int = 16,
        num_clusters: int = 24,
        max_iter: int = 15,
    ):
        super().__init__()
        self.k = bottleneck_k
        self.num_clusters = num_clusters
        self.max_iter = max_iter
        self.spatial_gate = SpatialGate()
        self.reduce = ConvBNAct(in_channels, bottleneck_k, kernel_size=1, act="gelu")
        self.theta = nn.Linear(bottleneck_k, bottleneck_k, bias=False)
        self.out_proj = ConvBNAct(bottleneck_k, bottleneck_k, kernel_size=3, act="prelu")

    @torch.no_grad()
    def _fcm_incidence(self, v: torch.Tensor) -> torch.Tensor:
        _, n, _ = v.shape
        idx = torch.linspace(0, n - 1, steps=self.num_clusters, device=v.device).long()
        centers = v[:, idx, :].clone()
        for _ in range(self.max_iter):
            dist = torch.cdist(v, centers, p=2).clamp_min(1e-5)
            inv_d2 = 1.0 / (dist * dist)
            mem = inv_d2 / (inv_d2.sum(dim=-1, keepdim=True) + 1e-6)
            w = mem * mem
            centers = torch.bmm(w.transpose(1, 2), v) / (w.sum(dim=1).unsqueeze(-1) + 1e-6)
        return (mem > (1.5 / self.num_clusters)).float() + 1e-5

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        b, _, h, w = x.shape
        z = self.reduce(self.spatial_gate(x))
        v = z.flatten(2).transpose(1, 2).contiguous()
        inc = self._fcm_incidence(v.detach().float()).to(v.dtype)
        dv_inv_sqrt = (inc.sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
        de_inv = (inc.sum(dim=1, keepdim=True) + 1e-6).reciprocal()
        u = torch.bmm(inc.transpose(1, 2), v * dv_inv_sqrt) * de_inv.transpose(1, 2)
        v_out = torch.bmm(inc, self.theta(u)) * dv_inv_sqrt
        out_map = v_out.transpose(1, 2).reshape(b, self.k, h, w).contiguous()
        return self.out_proj(out_map + z)


class HybridStage2Block(nn.Module):
    def __init__(self, channels: int, k_size: int = 3, dilation: int = 2, graph_mode: str = "bdgc"):
        super().__init__()
        self.graph_mode = graph_mode
        self.pre = ConvBNAct(channels, channels, kernel_size=1, act="gelu")
        self.dw_local = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dw_dilated = nn.Conv2d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, groups=channels, bias=False
        )

        if graph_mode == "bdgc":
            self.graph = BidirectionalDiagonalGraphConv(channels, bidirectional=True)
            fuse_in, self.groups = channels * 3, 3
        elif graph_mode == "bdgc_unidir":
            self.graph = BidirectionalDiagonalGraphConv(channels, bidirectional=False)
            fuse_in, self.groups = channels * 3, 3
        elif graph_mode in ("unidir_hard", "dgc_orig"):
            self.graph = UnidirectionalHardDiagConv(channels)
            fuse_in, self.groups = channels * 3, 3
        elif graph_mode == "svga":
            self.graph = SVGAAxialGraphConv(channels)
            fuse_in, self.groups = channels * 3, 3
        elif graph_mode == "dagc":
            self.graph = DAGCAxialGraphConv(channels)
            fuse_in, self.groups = channels * 3, 3
        elif graph_mode == "none":
            self.graph = None
            fuse_in, self.groups = channels * 2, 2
        else:
            raise ValueError(f"Unsupported graph_mode: {graph_mode}")

        self.pw_fuse = ConvBNAct(fuse_in, channels, kernel_size=1, act="gelu")
        self.spatial_reencode = ConvBNAct(channels, channels, kernel_size=k_size, act="gelu")

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        h = self.pre(x)
        f1 = self.dw_local(h)
        f2 = self.dw_dilated(h)
        if self.graph is not None:
            fg = self.graph(h, save_attn=save_attn)
            cat = channel_shuffle(torch.cat([f1, f2, fg], dim=1), self.groups)
        else:
            cat = channel_shuffle(torch.cat([f1, f2], dim=1), self.groups)
        out = self.spatial_reencode(self.pw_fuse(cat))
        return out + x


class HybridStage3Block(nn.Module):
    def __init__(
        self,
        channels: int,
        k_size: int = 3,
        dilation: int = 4,
        hypergraph_mode: str = "phb",
        bottleneck_k: int = 24,
        num_hyperedges: int = 24,
    ):
        super().__init__()
        self.hypergraph_mode = hypergraph_mode
        self.pre = ConvBNAct(channels, channels, kernel_size=1, act="gelu")
        self.dw_local = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dw_dilated = nn.Conv2d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, groups=channels, bias=False
        )

        if hypergraph_mode == "phb":
            self.hgnn = PrototypeHypergraphBlock(
                channels, bottleneck_k=bottleneck_k, num_hyperedges=num_hyperedges
            )
            fuse_in = channels * 2 + bottleneck_k
        elif hypergraph_mode == "proxy_attn":
            self.hgnn = ProxyTokenAttentionBlock(
                channels, bottleneck_k=bottleneck_k, num_proxies=num_hyperedges
            )
            fuse_in = channels * 2 + bottleneck_k
        elif hypergraph_mode in ("fcm", "fcm_orig"):
            self.hgnn = IterativeFCMHypergraphBlock(
                channels, bottleneck_k=16, num_clusters=num_hyperedges
            )
            fuse_in = channels * 2 + 16
        elif hypergraph_mode == "none":
            self.hgnn = None
            fuse_in = channels * 2
        else:
            raise ValueError(f"Unsupported hypergraph_mode: {hypergraph_mode}")

        self.pw_fuse = ConvBNAct(fuse_in, channels, kernel_size=1, act="gelu")
        self.spatial_reencode = ConvBNAct(channels, channels, kernel_size=k_size, act="gelu")

    def forward(self, x: torch.Tensor, save_attn: bool = False) -> torch.Tensor:
        h = self.pre(x)
        f1 = self.dw_local(h)
        f2 = self.dw_dilated(h)
        if self.hgnn is not None:
            fh = self.hgnn(h, save_attn=save_attn)
            cat = torch.cat([f1, f2, fh], dim=1)
        else:
            cat = torch.cat([f1, f2], dim=1)
        out = self.spatial_reencode(self.pw_fuse(cat))
        return out + x


class DirectionalStripRefinement(nn.Module):
    def __init__(self, channels: int, strip_len: int = 11):
        super().__init__()
        pad = strip_len // 2
        self.strip_h = nn.Conv2d(
            channels, channels, kernel_size=(1, strip_len), padding=(0, pad), groups=channels, bias=False
        )
        self.strip_v = nn.Conv2d(
            channels, channels, kernel_size=(strip_len, 1), padding=(pad, 0), groups=channels, bias=False
        )
        self.diag_dil = nn.Conv2d(
            channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False
        )
        self.bn = nn.BatchNorm2d(channels)
        self.pw = ConvBNAct(channels, channels, kernel_size=1, act="gelu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.bn(self.strip_h(x) + self.strip_v(x) + self.diag_dil(x))
        return x + self.pw(F.gelu(s))


class Plain1x8Decoder(nn.Module):
    def __init__(self, c3: int = 256, dec_ch: int = 64):
        super().__init__()
        self.proj = ConvBNAct(c3, dec_ch, kernel_size=1, act="gelu")
        self.dw = DepthwiseSeparableConv(dec_ch, dec_ch, kernel_size=3, stride=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
        return self.dw(self.proj(x3))


class AnisotropicDirectionalDecoder(nn.Module):
    """Multi-stage 1/8 -> 1/4 -> 1/2 decoder with anisotropic strip refinement (ADSD)."""

    def __init__(
        self,
        c1: int = 32,
        c2: int = 128,
        c3: int = 256,
        dec_ch: int = 64,
        use_strip: bool = True,
    ):
        super().__init__()
        self.use_strip = use_strip
        self.proj3 = ConvBNAct(c3, dec_ch, kernel_size=1, act="gelu")
        self.proj2 = DepthwiseSeparableConv(c2, dec_ch, kernel_size=3, stride=1)
        self.fuse23 = DepthwiseSeparableConv(dec_ch * 2, dec_ch, kernel_size=3, stride=1)

        self.proj1 = DepthwiseSeparableConv(c1, dec_ch // 2, kernel_size=3, stride=1)
        self.fuse123 = DepthwiseSeparableConv(dec_ch + dec_ch // 2, dec_ch, kernel_size=3, stride=1)

        if use_strip:
            self.strip2 = DirectionalStripRefinement(dec_ch, strip_len=9)
            self.strip1 = DirectionalStripRefinement(dec_ch, strip_len=13)

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dec_ch, max(dec_ch // 4, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(dec_ch // 4, 8), dec_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.sa = SpatialGate()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
        f3 = F.interpolate(self.proj3(x3), size=x2.shape[2:], mode="bilinear", align_corners=False)
        f2 = self.proj2(x2)
        f23 = self.fuse23(torch.cat([f2, f3], dim=1))
        if self.use_strip:
            f23 = self.strip2(f23)

        f23_up = F.interpolate(f23, size=x1.shape[2:], mode="bilinear", align_corners=False)
        f1 = self.proj1(x1)
        f = self.fuse123(torch.cat([f23_up, f1], dim=1))
        if self.use_strip:
            f = self.strip1(f)

        f_ca = f * (1.0 + self.ca(f))
        f_sa = self.sa(f)
        return F.gelu(0.5 * (f_ca + f_sa + f))


class TopoHGNet(nn.Module):
    """
    Topology-aware Hybrid Graph and Prototype Hypergraph Network (TopoHGNet).
    Maintains a 1/8 maximum encoder stride across Stage 1 (H/2 stem), Stage 2 (H/4 BDGC),
    Stage 3 (H/8 PHB), and Stage 4 (ADSD decoder + gradient-attenuated skeleton head).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        stem_ch: int = 32,
        stage2_ch: int = 64,
        stage3_ch: int = 128,
        m_blocks: int = 3,
        n_blocks: int = 9,
        bottleneck_k: int = 24,
        num_hyperedges: int = 24,
        graph_mode: str = "bdgc",
        hypergraph_mode: str = "phb",
        decoder_mode: str = "adsd",
    ):
        super().__init__()
        self.graph_mode = graph_mode
        self.hypergraph_mode = hypergraph_mode
        self.decoder_mode = decoder_mode

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, stem_ch, kernel_size=3, stride=2, act="gelu"),
            ConvBNAct(stem_ch, stem_ch, kernel_size=3, stride=1, act="gelu"),
            ConvBNAct(stem_ch, stem_ch, kernel_size=3, stride=1, act="gelu"),
        )
        self.stem_strip = (
            DirectionalStripRefinement(stem_ch, strip_len=7)
            if decoder_mode == "adsd"
            else nn.Identity()
        )

        self.down1 = ConvBNAct(stem_ch, stage2_ch, kernel_size=3, stride=2, act="gelu")
        s2_ksizes = [5] + [3] * max(m_blocks - 1, 0)
        s2_dils = [2, 3, 4][:m_blocks] + [2] * max(0, m_blocks - 3)
        self.stage2 = nn.ModuleList(
            [
                HybridStage2Block(
                    stage2_ch, k_size=s2_ksizes[i], dilation=s2_dils[i], graph_mode=graph_mode
                )
                for i in range(m_blocks)
            ]
        )
        self.stage2_norm = nn.Sequential(nn.BatchNorm2d(stage2_ch * 2), nn.GELU())

        self.down2 = ConvBNAct(stage2_ch * 2, stage3_ch, kernel_size=3, stride=2, act="gelu")
        s3_dils = [2 if i < 2 else (4 if i < 5 else (6 if i < 7 else 8)) for i in range(n_blocks)]
        s3_ksizes = [3 if i < (n_blocks * 2) // 3 else 1 for i in range(n_blocks)]
        self.stage3 = nn.ModuleList(
            [
                HybridStage3Block(
                    stage3_ch,
                    k_size=s3_ksizes[i],
                    dilation=s3_dils[i],
                    hypergraph_mode=hypergraph_mode,
                    bottleneck_k=bottleneck_k,
                    num_hyperedges=num_hyperedges,
                )
                for i in range(n_blocks)
            ]
        )
        self.stage3_norm = nn.Sequential(nn.BatchNorm2d(stage3_ch * 2), nn.GELU())

        use_strip = decoder_mode == "adsd"
        dec_ch = stage2_ch + 16 if use_strip else stage2_ch
        if decoder_mode == "plain":
            self.decoder = Plain1x8Decoder(c3=stage3_ch * 2, dec_ch=dec_ch)
        else:
            self.decoder = AnisotropicDirectionalDecoder(
                c1=stem_ch,
                c2=stage2_ch * 2,
                c3=stage3_ch * 2,
                dec_ch=dec_ch,
                use_strip=use_strip,
            )

        self.seg_head = nn.Sequential(
            ConvBNAct(dec_ch, dec_ch // 2, kernel_size=3, act="gelu"),
            nn.Conv2d(dec_ch // 2, num_classes, kernel_size=1),
        )
        self.skel_head = nn.Sequential(
            ConvBNAct(dec_ch, dec_ch // 2, kernel_size=3, act="gelu"),
            nn.Conv2d(dec_ch // 2, 1, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_orthogonality_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=next(self.parameters()).device)
        count = 0
        for blk in self.stage3:
            if hasattr(blk, "hgnn") and isinstance(blk.hgnn, PrototypeHypergraphBlock):
                loss = loss + blk.hgnn.orthogonality_loss()
                count += 1
        return loss / max(count, 1)

    def forward(self, x: torch.Tensor, return_aux: bool = False, save_attn: bool = False):
        in_size = x.shape[2:]

        x1 = self.stem_strip(self.stem(x))

        x2_0 = self.down1(x1)
        x2 = x2_0
        for blk in self.stage2:
            x2 = blk(x2, save_attn=save_attn)
        x2_cat = self.stage2_norm(torch.cat([x2, x2_0], dim=1))

        x3_0 = self.down2(x2_cat)
        x3 = x3_0
        for blk in self.stage3:
            x3 = blk(x3, save_attn=save_attn)
        x3_cat = self.stage3_norm(torch.cat([x3_0, x3], dim=1))

        dec = self.decoder(x1, x2_cat, x3_cat)
        logits = F.interpolate(self.seg_head(dec), size=in_size, mode="bilinear", align_corners=False)

        if return_aux:
            dec_skel = 0.25 * dec + 0.75 * dec.detach()
            skel_logits = F.interpolate(
                self.skel_head(dec_skel), size=in_size, mode="bilinear", align_corners=False
            )
            return {
                "logits": logits,
                "skel_logits": skel_logits,
                "orth_loss": self.get_orthogonality_loss(),
            }
        return logits


def build_topohgnet(variant: str = "base", **kwargs) -> TopoHGNet:
    if variant == "tiny":
        cfg = dict(
            stem_ch=24,
            stage2_ch=48,
            stage3_ch=96,
            m_blocks=2,
            n_blocks=6,
            bottleneck_k=16,
            num_hyperedges=16,
        )
    elif variant == "base":
        cfg = dict(
            stem_ch=32,
            stage2_ch=64,
            stage3_ch=128,
            m_blocks=3,
            n_blocks=9,
            bottleneck_k=24,
            num_hyperedges=24,
        )
    else:
        raise ValueError(f"Unknown TopoHGNet variant: {variant}")
    cfg.update(kwargs)
    return TopoHGNet(**cfg)
