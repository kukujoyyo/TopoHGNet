from typing import Callable, Dict

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .topohgnet import (
    ConvBNAct,
    DepthwiseSeparableConv,
    SVGAAxialGraphConv,
    TopoHGNet,
    build_topohgnet,
)


class DBlock(nn.Module):
    """Cascaded dilated convolution center module of D-LinkNet."""

    def __init__(self, channels: int):
        super().__init__()
        self.dilate1 = ConvBNAct(channels, channels, kernel_size=3, dilation=1, act="relu")
        self.dilate2 = ConvBNAct(channels, channels, kernel_size=3, dilation=2, act="relu")
        self.dilate3 = ConvBNAct(channels, channels, kernel_size=3, dilation=4, act="relu")
        self.dilate4 = ConvBNAct(channels, channels, kernel_size=3, dilation=8, act="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.dilate1(x)
        d2 = self.dilate2(d1)
        d3 = self.dilate3(d2)
        d4 = self.dilate4(d3)
        return x + 0.25 * (d1 + d2 + d3 + d4)


class LinkDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = max(in_ch // 4, 16)
        self.conv1 = ConvBNAct(in_ch, mid, kernel_size=1, act="relu")
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(
                mid, mid, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False
            ),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.conv2 = ConvBNAct(mid, out_ch, kernel_size=1, act="relu")

    def forward(self, x: torch.Tensor, target_size=None) -> torch.Tensor:
        x = self.conv1(x)
        x = self.deconv(x)
        if target_size is not None and x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self.conv2(x)


class DLinkNet34(nn.Module):
    """D-LinkNet34 (Zhou et al., CVPRW 2018)."""

    def __init__(self, num_classes: int = 1):
        super().__init__()
        resnet = tv_models.resnet34(weights=None)
        self.first = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.maxpool = resnet.maxpool
        self.enc1 = resnet.layer1
        self.enc2 = resnet.layer2
        self.enc3 = resnet.layer3
        self.enc4 = resnet.layer4

        self.dblock = DBlock(512)

        self.dec4 = LinkDecoderBlock(512, 256)
        self.dec3 = LinkDecoderBlock(256, 128)
        self.dec2 = LinkDecoderBlock(128, 64)
        self.dec1 = LinkDecoderBlock(64, 64)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ConvBNAct(32, 32, kernel_size=3, act="relu"),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[2:]
        e0 = self.first(x)
        e1 = self.enc1(self.maxpool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.dblock(self.enc4(e3))

        d4 = self.dec4(e4, e3.shape[2:]) + e3
        d3 = self.dec3(d4, e2.shape[2:]) + e2
        d2 = self.dec2(d3, e1.shape[2:]) + e1
        d1 = self.dec1(d2, e0.shape[2:])
        out = self.final(d1)
        if out.shape[2:] != in_size:
            out = F.interpolate(out, size=in_size, mode="bilinear", align_corners=False)
        return out


class SobelGraphReasoning(nn.Module):
    def __init__(self, channels: int, num_nodes: int = 32):
        super().__init__()
        mid = channels // 2
        self.num_nodes = num_nodes
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        self.reduce = ConvBNAct(channels, mid, kernel_size=1, act="relu")
        self.proj_b = nn.Conv2d(mid, num_nodes, kernel_size=1)
        self.gcn_node = nn.Conv1d(num_nodes, num_nodes, kernel_size=1)
        self.gcn_ch = nn.Conv1d(mid, mid, kernel_size=1)
        self.expand = ConvBNAct(mid, channels, kernel_size=1, act="relu")

        self.split_dw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        b, _, h, w = x_f.shape
        mean_x = x_f.mean(dim=1, keepdim=True)
        gx = F.conv2d(mean_x, self.sobel_x.float(), padding=1)
        gy = F.conv2d(mean_x, self.sobel_y.float(), padding=1)
        edge_gate = torch.sigmoid(torch.sqrt(gx * gx + gy * gy + 1e-4)).to(orig_dtype)

        z = self.reduce(x * (1.0 + edge_gate))
        proj = F.softmax(self.proj_b(z).float().flatten(2), dim=-1)
        v = torch.bmm(proj, z.float().flatten(2).transpose(1, 2)).to(orig_dtype)
        v = F.relu(v + self.gcn_node(v), inplace=True)
        v = F.relu(self.gcn_ch(v.transpose(1, 2)).transpose(1, 2), inplace=True)
        z_out = (
            torch.bmm(proj.transpose(1, 2), v.float())
            .to(orig_dtype)
            .transpose(1, 2)
            .reshape(b, -1, h, w)
        )
        return x + 0.5 * self.expand(z_out) + 0.5 * self.split_dw(x)


class SGCNNet(nn.Module):
    """Split depth-wise separable graph-convolution network (Zhou et al., TGRS 2021)."""

    def __init__(self, num_classes: int = 1):
        super().__init__()
        resnet = tv_models.resnet50(weights=None)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.sgr = SobelGraphReasoning(2048, num_nodes=32)
        self.up4 = ConvBNAct(2048, 512, 1, act="relu")
        self.fuse3 = ConvBNAct(512 + 1024, 256, 3, act="relu")
        self.fuse2 = ConvBNAct(256 + 512, 128, 3, act="relu")
        self.fuse1 = ConvBNAct(128 + 256, 64, 3, act="relu")
        self.head = nn.Sequential(
            ConvBNAct(64, 32, 3, act="relu"),
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[2:]
        s0 = self.stem(x)
        s1 = self.layer1(self.maxpool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.sgr(self.layer4(s3))

        d3 = self.fuse3(
            torch.cat(
                [F.interpolate(self.up4(s4), size=s3.shape[2:], mode="bilinear", align_corners=False), s3],
                dim=1,
            )
        )
        d2 = self.fuse2(
            torch.cat(
                [F.interpolate(d3, size=s2.shape[2:], mode="bilinear", align_corners=False), s2],
                dim=1,
            )
        )
        d1 = self.fuse1(
            torch.cat(
                [F.interpolate(d2, size=s1.shape[2:], mode="bilinear", align_corners=False), s1],
                dim=1,
            )
        )
        return self.head(F.interpolate(d1, size=in_size, mode="bilinear", align_corners=False))


class StripContextBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        mid = channels // 2
        self.reduce = ConvBNAct(channels, mid, 1, act="relu")
        self.conv3 = ConvBNAct(mid, mid, 3, act="relu")
        self.strip_h = nn.Conv2d(mid, mid, kernel_size=(1, 9), padding=(0, 4), bias=False)
        self.strip_v = nn.Conv2d(mid, mid, kernel_size=(9, 1), padding=(4, 0), bias=False)
        self.bn = nn.BatchNorm2d(mid)
        self.out = ConvBNAct(mid * 2, channels, 1, act="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x)
        c1 = self.conv3(z)
        c2 = F.relu(self.bn(self.strip_h(z) + self.strip_v(z)), inplace=True)
        return x + self.out(torch.cat([c1, c2], dim=1))


class FRCFNet(nn.Module):
    """Feature reassembly and strip context fusion network (Wang et al., GRSL 2024)."""

    def __init__(self, num_classes: int = 1, base_ch: int = 48):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6
        self.enc1 = nn.Sequential(ConvBNAct(3, c1, 3, stride=2, act="relu"), StripContextBlock(c1))
        self.enc2 = nn.Sequential(
            ConvBNAct(c1, c2, 3, stride=2, act="relu"), StripContextBlock(c2), StripContextBlock(c2)
        )
        self.enc3 = nn.Sequential(
            ConvBNAct(c2, c3, 3, stride=2, act="relu"), StripContextBlock(c3), StripContextBlock(c3)
        )
        self.enc4 = nn.Sequential(
            ConvBNAct(c3, c4, 3, stride=2, act="relu"), StripContextBlock(c4), StripContextBlock(c4)
        )

        self.dec3 = nn.Sequential(ConvBNAct(c4 + c3, c3, 3, act="relu"), StripContextBlock(c3))
        self.dec2 = nn.Sequential(ConvBNAct(c3 + c2, c2, 3, act="relu"), StripContextBlock(c2))
        self.dec1 = nn.Sequential(ConvBNAct(c2 + c1, c1, 3, act="relu"), StripContextBlock(c1))
        self.head = nn.Conv2d(c1, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[2:]
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d3 = self.dec3(
            torch.cat([F.interpolate(e4, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1)
        )
        d2 = self.dec2(
            torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1)
        )
        d1 = self.dec1(
            torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1)
        )
        return F.interpolate(self.head(d1), size=in_size, mode="bilinear", align_corners=False)


class MBConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand: int = 4):
        super().__init__()
        mid = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            ConvBNAct(in_ch, mid, 1, act="gelu"),
            ConvBNAct(mid, mid, 3, stride=stride, groups=mid, act="gelu"),
            nn.Conv2d(mid, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return out + x if self.use_res else out


class MobileViGSeg(nn.Module):
    """MobileViG backbone with FPN segmentation head (Munir et al., CVPRW 2023)."""

    def __init__(self, num_classes: int = 1):
        super().__init__()
        self.stem = ConvBNAct(3, 24, 3, stride=2, act="gelu")
        self.s1 = nn.Sequential(MBConvBlock(24, 32, stride=2), MBConvBlock(32, 32, stride=1))
        self.s2 = nn.Sequential(
            MBConvBlock(32, 64, stride=2), SVGAAxialGraphConv(64, 4), SVGAAxialGraphConv(64, 4)
        )
        self.s3 = nn.Sequential(
            MBConvBlock(64, 128, stride=2), SVGAAxialGraphConv(128, 2), SVGAAxialGraphConv(128, 2)
        )

        self.lat1 = ConvBNAct(32, 64, 1, act="gelu")
        self.lat2 = ConvBNAct(64, 64, 1, act="gelu")
        self.lat3 = ConvBNAct(128, 64, 1, act="gelu")
        self.head = nn.Sequential(
            DepthwiseSeparableConv(64, 64, 3),
            nn.Conv2d(64, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[2:]
        c1 = self.s1(self.stem(x))
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        p3 = self.lat3(c3)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[2:], mode="bilinear", align_corners=False)
        return F.interpolate(self.head(p1), size=in_size, mode="bilinear", align_corners=False)


class HybridAxialWindowBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.local_conv = DepthwiseSeparableConv(channels, channels, kernel_size=3)
        self.attn_h = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.attn_w = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.fuse = ConvBNAct(channels * 2, channels, kernel_size=1, act="gelu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.norm1(x)
        loc = self.local_conv(x_n)

        qh = x_n.mean(dim=3).transpose(1, 2)
        ah, _ = self.attn_h(qh, qh, qh, need_weights=False)
        ah = ah.transpose(1, 2).unsqueeze(3)

        qw = x_n.mean(dim=2).transpose(1, 2)
        aw, _ = self.attn_w(qw, qw, qw, need_weights=False)
        aw = aw.transpose(1, 2).unsqueeze(2)

        glob = x_n + ah + aw
        return x + self.fuse(torch.cat([loc, glob], dim=1))


class DirectionalPriorDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = ConvBNAct(in_ch, out_ch, 3, act="gelu")
        self.d_h = nn.Conv2d(out_ch, out_ch, kernel_size=(1, 11), padding=(0, 5), groups=out_ch, bias=False)
        self.d_v = nn.Conv2d(out_ch, out_ch, kernel_size=(11, 1), padding=(5, 0), groups=out_ch, bias=False)
        self.d_md = nn.Conv2d(out_ch, out_ch, kernel_size=5, padding=2, groups=out_ch, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pw = ConvBNAct(out_ch, out_ch, 1, act="gelu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        dp = F.gelu(self.bn(self.d_h(h) + self.d_v(h) + self.d_md(h)))
        return h + self.pw(dp)


class HDRoad(nn.Module):
    """Hybrid attention and directional prior road network (He et al., ISPRS JPRS 2025)."""

    def __init__(self, num_classes: int = 1):
        super().__init__()
        self.s1 = nn.Sequential(ConvBNAct(3, 32, 3, stride=2, act="gelu"), HybridAxialWindowBlock(32, 4))
        self.s2 = nn.Sequential(
            ConvBNAct(32, 64, 3, stride=2, act="gelu"),
            HybridAxialWindowBlock(64, 4),
            HybridAxialWindowBlock(64, 4),
        )
        self.s3 = nn.Sequential(
            ConvBNAct(64, 128, 3, stride=2, act="gelu"),
            HybridAxialWindowBlock(128, 4),
            HybridAxialWindowBlock(128, 4),
        )
        self.s4 = nn.Sequential(
            ConvBNAct(128, 256, 3, stride=2, act="gelu"),
            HybridAxialWindowBlock(256, 8),
            HybridAxialWindowBlock(256, 8),
        )

        self.d3 = DirectionalPriorDecoderBlock(256 + 128, 128)
        self.d2 = DirectionalPriorDecoderBlock(128 + 64, 64)
        self.d1 = DirectionalPriorDecoderBlock(64 + 32, 32)
        self.head = nn.Sequential(ConvBNAct(32, 32, 3, act="gelu"), nn.Conv2d(32, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_size = x.shape[2:]
        e1 = self.s1(x)
        e2 = self.s2(e1)
        e3 = self.s3(e2)
        e4 = self.s4(e3)

        u3 = self.d3(
            torch.cat([F.interpolate(e4, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1)
        )
        u2 = self.d2(
            torch.cat([F.interpolate(u3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1)
        )
        u1 = self.d1(
            torch.cat([F.interpolate(u2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1)
        )
        return F.interpolate(self.head(u1), size=in_size, mode="bilinear", align_corners=False)


class PaddedSMPWrapper(nn.Module):
    def __init__(self, smp_model: nn.Module, divisor: int = 32):
        super().__init__()
        self.model = smp_model
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        pad_h = (self.divisor - h % self.divisor) % self.divisor
        pad_w = (self.divisor - w % self.divisor) % self.divisor
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        out = self.model(x)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out


MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "deeplabv3p": lambda: PaddedSMPWrapper(
        smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1),
        divisor=16,
    ),
    "dlinknet34": lambda: DLinkNet34(num_classes=1),
    "sgcn": lambda: SGCNNet(num_classes=1),
    "segformer_b0": lambda: PaddedSMPWrapper(
        smp.Segformer(encoder_name="mit_b0", encoder_weights=None, in_channels=3, classes=1),
        divisor=32,
    ),
    "mobilevig": lambda: MobileViGSeg(num_classes=1),
    "frcfnet": lambda: FRCFNet(num_classes=1, base_ch=48),
    "hdroad": lambda: HDRoad(num_classes=1),
    "topohgnet_tiny": lambda: build_topohgnet("tiny"),
    "topohgnet": lambda: build_topohgnet("base"),
}


def build_model(name: str, **kwargs) -> nn.Module:
    key = name.lower()
    if key in MODEL_REGISTRY and len(kwargs) == 0:
        return MODEL_REGISTRY[key]()
    if key in ("topohgnet", "topohgnet_base"):
        return build_topohgnet("base", **kwargs)
    if key == "topohgnet_tiny":
        return build_topohgnet("tiny", **kwargs)
    raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
